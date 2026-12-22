"""CAGNN - Context-Adaptive Graph Neural Networks for Next POI Recommendation (cài đặt lại theo paper).

Lei, Shen, Sun, He, Ong. arXiv:2506.10329 (2025).   >>> KHÔNG phải code chính thức <<<

Ba khối:
  (1) Graph extractor: GAT trên đồ thị chuyển tiếp POI->POI, attention được điều chỉnh bởi 3 ngữ cảnh
      trên từng cạnh (category / spatial / temporal)           -- Eq.(1)-(12)
  (2) Sequential extractor: Transformer trên chuỗi [user || POI || time-slot]   -- Eq.(13)-(15)
  (3) Graph-Sequential Mutual Enhancement: KL hai chiều giữa embedding POI của (1) và (2) -- Eq.(16)-(19)
Dự đoán chỉ dùng embedding POI cuối từ nhánh tuần tự (Eq.20); nhánh đồ thị tác động qua KL + bảng embedding
POI dùng chung. Loss = CE + beta * KL + lambda * ||theta||^2 (Eq.22).

ĐỐI CHIẾU VỚI PAPER (đọc lại bản arXiv 2506.10329):
  KHỚP : Eq.(20) dự đoán = Softmax(W_s h~_last + b_s), W_s in R^{3dim x |V|}; chỉ dùng embedding vị trí cuối
         của nhánh tuần tự, nhánh đồ thị KHÔNG đi vào lớp output.
         Eq.(21) CE trung bình theo chuỗi; Eq.(22) J = J_l + beta*J_m + lambda*||theta||^2.
         Eq.(19) J_m = KL[P_s||P_g] + KL[P_g||P_s] (hai chiều, gradient chạy cả hai phía, không stop-grad);
         Eq.(18) KL CỘNG THEO VỊ TRÍ t trong chuỗi, sau đó TRUNG BÌNH THEO CHUỖI.
         Eq.(10)-(12) beta_c+beta_d+beta_t=1 (paper không nói cách ép -> softmax), h^g = trung bình các tầng.
  PAPER KHÔNG NÓI RÕ (là lựa chọn của ta, không phải của paper):
         - phân phối P trong Eq.(16): softmax theo trục nào, và cách đưa ma trận k x d về phân phối;
         - h^g có dim chiều nhưng h~ có 3*dim chiều: không nói cách hoà giải;
         - hướng láng giềng N(i), có positional encoding / FFN / LayerNorm hay không, số head.

Những chỗ paper mơ hồ và lựa chọn ở đây (đánh dấu [ASSUMPTION]):
  A1. Mutual KL (Eq.16-19). Hai việc phải tự quyết:
      (i) cùng số chiều (align_mode): 'slice' (mặc định) lấy đoạn POI (chiều dim..2dim) của đầu ra
          Transformer, không tham số học thêm; 'proj' = Linear(3dim->dim) học được. CẢNH BÁO: thử trên dữ liệu
          giả cho thấy 'proj' làm KL về ~0 rất nhanh (phép chiếu tự do làm KL tầm thường), beta không học.
      (ii) trục softmax (kl_axis): 'position' (mặc định) = đọc ĐÚNG Eq.(18): với mỗi kênh đặc trưng, softmax
          theo các VỊ TRÍ trong chuỗi, KL cộng theo vị trí, rồi trung bình theo kênh và theo chuỗi.
          'feature' = softmax theo kênh đặc trưng ở từng vị trí, KL cộng theo vị trí, trung bình theo chuỗi.
  A2. AdaAtt (Eq.3-4): chuỗi MLP L tầng; đầu ra tầng l (lấy mean theo chiều đặc trưng) dùng cho GAT tầng l.
      Tầng đầu nhận [x_center || x_neighbor] (cài bằng 2 Linear cộng lại, tương đương Linear trên concat).
  A3. Hướng thông điệp: cạnh src->dst là chuyển tiếp "src được ghé trước dst". Thông điệp đi src->dst,
      node trung tâm = dst, hàng xóm = src. Đặc trưng spatial: hàng xóm dùng d_out (chuyển tiếp rời đi),
      trung tâm dùng d_in (chuyển tiếp đi đến). Có self-loop.
  A4. h^g = trung bình đầu ra các tầng GAT 1..L (Eq.12). GAT một đầu (single-head).
  A5. Không dùng positional encoding (paper không nhắc); bật --use_pos để thêm.
  A6. L2 cài bằng weight_decay của Adam. Đạo hàm của lambda*||theta||^2 là 2*lambda*theta nên train.py dùng
      weight_decay = 2*lambda (áp lên mọi tham số, kể cả embedding).
  A9. Category nhiều nhãn: embedding POI = trung bình embedding các nhãn (EmbeddingBag mean, padding bị bỏ qua).
  A7. Bảng embedding time-slot T dùng chung cho t_hat (Eq.8) và cho chuỗi (Eq.13).
  A8. Eq.(11) nhân alpha_tilde với context-weight TRƯỚC LeakyReLU đúng như paper (nếu alpha_tilde < 0 thì
      nhân hệ số nhỏ lại làm nó lớn hơn; giữ nguyên để trung thành với paper).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_softmax(x: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """softmax của x theo nhóm index (mỗi node đích một nhóm)."""
    mx = torch.full((n,), float("-inf"), device=x.device, dtype=x.dtype)
    mx = mx.scatter_reduce(0, index, x, reduce="amax", include_self=True)
    ex = (x - mx[index]).exp()
    den = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, index, ex)
    return ex / (den[index] + 1e-16)


class AdaAttChain(nn.Module):
    """Chuỗi MLP cho một loại ngữ cảnh. Trả về list L tensor (E,) = mean(m^(l)) của từng tầng. [A2]"""

    def __init__(self, dim: int, n_layers: int):
        super().__init__()
        self.first_c = nn.Linear(dim, dim, bias=True)   # phần của node trung tâm (dst)
        self.first_n = nn.Linear(dim, dim, bias=False)  # phần của node hàng xóm (src)
        self.rest = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers - 1)])

    def forward(self, x_center, x_neigh, src, dst):
        # Linear([a||b]) = W_a a + W_b b + bias  -> tính theo node rồi gather: bộ nhớ E*dim thay vì E*2dim
        m = F.relu(self.first_c(x_center)[dst] + self.first_n(x_neigh)[src])
        outs = [m.mean(-1)]
        for lin in self.rest:
            m = F.relu(lin(m))
            outs.append(m.mean(-1))
        return outs


class CtxGATLayer(nn.Module):
    """GAT một đầu, attention nhân thêm context-weight (Eq.1, 2, 11)."""

    def __init__(self, dim: int, dropout: float, ctx_mode: str = "paper"):
        super().__init__()
        self.ctx_mode = ctx_mode
        self.W = nn.Linear(dim, dim, bias=False)
        self.a_c = nn.Parameter(torch.empty(dim))  # a^T [W h_i || W h_j] = a_c . W h_i + a_n . W h_j
        self.a_n = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.a_c, std=0.1)
        nn.init.normal_(self.a_n, std=0.1)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, src, dst, ctx_w):
        N = h.size(0)
        wh = self.W(h)
        e = (wh @ self.a_c)[dst] + (wh @ self.a_n)[src]          # alpha_tilde_ij
        if self.ctx_mode == "paper":
            e = F.leaky_relu(e * ctx_w, 0.2)                      # Eq.(11) nguyên văn: alpha_tilde * alpha_hat
        else:   # "additive": cộng log(ctx_w) = -sum(beta*alpha_hat) -> luôn GIẢM điểm của cạnh có ngữ cảnh lớn
            e = F.leaky_relu(e + torch.log(ctx_w.clamp_min(1e-30)), 0.2)
        a = self.drop(segment_softmax(e, dst, N))
        out = torch.zeros_like(wh).index_add_(0, dst, a.unsqueeze(-1) * wh[src])
        return F.relu(out), a


class CAGNN(nn.Module):
    def __init__(self, n_users, n_pois, n_cats, graph: dict, dim=64, gat_layers=2, tf_layers=2, n_heads=1,
                 dropout=0.1, max_len=50, use_pos=False, use_context=(True, True, True), align_mode="slice",
                 kl_axis="position", ctx_mode="paper"):
        super().__init__()
        if ctx_mode not in ("paper", "additive"):
            raise ValueError("ctx_mode phải là 'paper' hoặc 'additive'")
        self.ctx_mode = ctx_mode
        self.dim, self.L, self.n_pois, self.n_cats = dim, gat_layers, n_pois, n_cats
        self.use_context = use_context
        if align_mode not in ("slice", "proj"):
            raise ValueError("align_mode phải là 'slice' hoặc 'proj'")
        if kl_axis not in ("position", "feature"):
            raise ValueError("kl_axis phải là 'position' hoặc 'feature'")
        self.align_mode, self.kl_axis = align_mode, kl_axis
        n_bins = graph["n_dist_bins"]

        # embedding
        self.U = nn.Embedding(n_users, dim)
        self.V = nn.Embedding(n_pois, dim)
        self.C = nn.EmbeddingBag(n_cats + 1, dim, mode="mean", padding_idx=n_cats)  # nhiều nhãn: trung bình [A9]
        self.T = nn.Embedding(24, dim)        # bảng time-slot dùng chung [A7]
        self.D = nn.Embedding(n_bins, dim)    # bảng distance-interval
        for emb in (self.U, self.V, self.C, self.T, self.D):
            nn.init.normal_(emb.weight, std=0.1)
        with torch.no_grad():
            self.C.weight[n_cats].zero_()     # hàng padding luôn bằng 0

        # buffers của đồ thị
        for k in ("edge_src", "edge_dst", "cat_ids"):
            self.register_buffer(k, torch.as_tensor(graph[k], dtype=torch.long))
        for k in ("d_out", "d_in", "t_freq"):
            self.register_buffer(k, torch.as_tensor(graph[k], dtype=torch.float32))

        # khối 1: GAT + context-adaptive attention
        self.gat = nn.ModuleList([CtxGATLayer(dim, dropout, ctx_mode) for _ in range(gat_layers)])
        self.ada_cat = AdaAttChain(dim, gat_layers)
        self.ada_dist = AdaAttChain(dim, gat_layers)
        self.ada_time = AdaAttChain(dim, gat_layers)
        self.beta_logits = nn.Parameter(torch.zeros(3))  # softmax -> beta_c + beta_d + beta_t = 1

        # khối 2: Transformer
        d_model = 3 * dim
        if d_model % n_heads:
            raise ValueError("3*dim phải chia hết cho n_heads")
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, tf_layers, enable_nested_tensor=False)
        self.pos = nn.Embedding(max_len, d_model) if use_pos else None
        self.out = nn.Linear(d_model, n_pois)             # Eq.(20)

        # khối 3: đưa đầu ra Transformer về dim chiều cho KL [A1]
        self.align = nn.Linear(d_model, dim) if align_mode == "proj" else None

    # ---------------------------------------------------------------- khối 1
    @property
    def betas(self):
        return F.softmax(self.beta_logits, 0)

    def encode_graph(self):
        """Trả về H^g (n_pois, dim) và danh sách attention của từng tầng (để phân tích)."""
        src, dst = self.edge_src, self.edge_dst
        c = self.C(self.cat_ids)                 # [P, dim]: trung bình các nhãn category của POI
        d_nb = self.d_out @ self.D.weight        # hàng xóm: chuyển tiếp rời đi [A3]
        d_ct = self.d_in @ self.D.weight         # trung tâm: chuyển tiếp đi đến
        t_hat = self.t_freq @ self.T.weight      # Eq.(8)
        a_cat = self.ada_cat(c, c, src, dst)
        a_dist = self.ada_dist(d_ct, d_nb, src, dst)
        a_time = self.ada_time(t_hat, t_hat, src, dst)
        b = self.betas
        h, hs, atts = self.V.weight, [], []
        for l, gat in enumerate(self.gat):
            ctx = torch.zeros_like(a_cat[l])
            if self.use_context[0]:
                ctx = ctx + b[0] * a_cat[l]
            if self.use_context[1]:
                ctx = ctx + b[1] * a_dist[l]
            if self.use_context[2]:
                ctx = ctx + b[2] * a_time[l]
            ctx_w = torch.exp(-ctx)              # Eq.(10): prod_k exp(-beta_k * alpha_hat_k)
            h, att = gat(h, src, dst, ctx_w)
            hs.append(h)
            atts.append(att)
        return torch.stack(hs).mean(0), atts      # Eq.(12) [A4]

    # ---------------------------------------------------------------- khối 2
    def encode_seq(self, batch):
        poi, hour, length, user = batch["poi"], batch["hour"], batch["length"], batch["user"]
        B, Lm = poi.shape
        e = torch.cat([self.U(user).unsqueeze(1).expand(B, Lm, -1), self.V(poi), self.T(hour)], -1)  # Eq.(13)
        if self.pos is not None:
            e = e + self.pos(torch.arange(Lm, device=poi.device)).unsqueeze(0)
        pad = torch.arange(Lm, device=poi.device).unsqueeze(0) >= length.unsqueeze(1)
        h = self.encoder(e, src_key_padding_mask=pad)                                                # Eq.(14)
        last = h[torch.arange(B, device=poi.device), (length - 1).clamp(min=0)]
        return h, last, pad

    # ---------------------------------------------------------------- khối 3 + loss
    def mutual_kl(self, hg, h_seq, poi, pad):
        """Eq.(16)-(19): J_m = KL[P_s||P_g] + KL[P_g||P_s], cộng theo vị trí (Eq.18), trung bình theo chuỗi. [A1]
        hg: [n_pois, dim]; h_seq: [B, T, 3dim]; poi, pad: [B, T] (pad=True ở vị trí đệm)."""
        valid = ~pad                                                       # [B, T]
        h_al = self.align(h_seq) if self.align is not None else h_seq[..., self.dim:2 * self.dim]  # [B, T, d]
        g = hg[poi]                                                        # [B, T, d]
        if self.kl_axis == "position":
            # với mỗi kênh: softmax theo các VỊ TRÍ hợp lệ của chuỗi; KL cộng theo vị trí (Eq.18)
            m = valid.unsqueeze(-1)
            neg = torch.finfo(h_al.dtype).min
            ls = F.log_softmax(h_al.masked_fill(~m, neg), dim=1)
            lg = F.log_softmax(g.masked_fill(~m, neg), dim=1)
            d = torch.where(m, ls - lg, torch.zeros_like(ls))
            kl_sg = (ls.exp() * d).sum(1)                                  # KL[P_s || P_g]  [B, d]
            kl_gs = (lg.exp() * (-d)).sum(1)                               # KL[P_g || P_s]  [B, d]
            per_seq = (kl_sg + kl_gs).mean(-1)                             # trung bình theo kênh (paper không nói)
        else:
            ls, lg = F.log_softmax(h_al, -1), F.log_softmax(g, -1)
            kl_sg = (ls.exp() * (ls - lg)).sum(-1)                         # [B, T]
            kl_gs = (lg.exp() * (lg - ls)).sum(-1)
            per_seq = ((kl_sg + kl_gs) * valid).sum(1)                     # cộng theo vị trí
        return per_seq.mean()                                              # (1/|S|) sum_S

    def forward(self, batch, beta_kl: float = 0.0, with_graph: bool = True):
        h, last, pad = self.encode_seq(batch)
        logits = self.out(last)                                                                  # Eq.(20)
        res = dict(logits=logits)
        if "target" in batch:
            res["ce"] = F.cross_entropy(logits, batch["target"])                                 # Eq.(21)
        if with_graph and beta_kl > 0:
            hg, _ = self.encode_graph()
            res["kl"] = self.mutual_kl(hg, h, batch["poi"], pad)
            if "ce" in res:
                res["loss"] = res["ce"] + beta_kl * res["kl"]                                    # Eq.(22)
        elif "ce" in res:
            res["loss"] = res["ce"]
        return res
