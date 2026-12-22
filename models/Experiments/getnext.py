"""GETNext (SIGIR 2022): dùng nguyên các mô-đun trong GETNext-master/model.py.

Đầu vào: quỹ đạo hiện tại + đồ thị chuyển POI toàn cục (số lần chuyển i -> j trong các quỹ đạo train).
    Đặc trưng nút X = [số check-in, one-hot category, lat, lon]; đồ thị A = (D + I)^-1 (A + I).

Lỗi của code gốc đã sửa (chỉ ở chỗ gọi, không sửa file gốc):
    - TransformerEncoder nhận tensor (batch, thời gian, đặc trưng) trong khi nó coi trục đầu là thời gian, nên attention và
      positional encoding chạy GIỮA CÁC QUỸ ĐẠO trong batch. Ở đây chuyển đúng trục, attention nhân quả trong từng quỹ đạo.
    - poi_id2idx dùng thứ tự set() khác thứ tự hàng của X và A, nên embedding POI lấy nhầm nút. Ở đây dùng cùng một thứ tự.
    - Bỏ POI chưa có trong train khỏi quỹ đạo, tức đổi cả đích cần đoán. Ở đây giữ nguyên, như mọi model khác.
    - Ma trận attention P x P chỉ tính cho các hàng POI đầu vào (cùng kết quả, không cần 1,3 GB).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import protocol
from dataset import dense_rows


class Net(nn.Module):
    """Gom các mô-đun mà train.py của tác giả tạo rời"""

    def __init__(self, code, n_user, n_poi, n_cat, hp):
        super().__init__()
        self.gcn = code.GCN(1 + n_cat + 2, list(hp.gcn_nhid), hp.poi_embed_dim, hp.gcn_dropout)
        self.node_attn = code.NodeAttnMap(1 + n_cat + 2, hp.node_attn_nhid)
        self.user = code.UserEmbeddings(n_user, hp.user_embed_dim)
        self.time = code.Time2Vec('sin', hp.time_embed_dim)
        self.cat = code.CategoryEmbeddings(n_cat, hp.cat_embed_dim)
        self.fuse1 = code.FuseEmbeddings(hp.user_embed_dim, hp.poi_embed_dim)
        self.fuse2 = code.FuseEmbeddings(hp.time_embed_dim, hp.cat_embed_dim)
        d = hp.poi_embed_dim + hp.user_embed_dim + hp.time_embed_dim + hp.cat_embed_dim
        self.seq = code.TransformerModel(n_poi, n_cat, d, hp.transformer_nhead, hp.transformer_nhid, hp.transformer_nlayers, hp.transformer_dropout)

    @staticmethod
    def fuse(layer, a, b):      # FuseEmbeddings.forward nối theo trục 0 nên chỉ dùng được cho từng vector một
        return layer.leaky_relu(layer.fuse_embed(torch.cat((a, b), -1)))

    def attn_rows(self, X, A, rows):
        """NodeAttnMap(X, A)[rows]: điểm chuyển từ các POI `rows` tới mọi POI"""
        m = self.node_attn
        Wh = X @ m.W
        e = m.leakyrelu(Wh[rows] @ m.a[:m.out_features] + (Wh @ m.a[m.out_features:]).T)
        return e * (dense_rows(A, rows) + 1)

    def forward(self, X, A, user, poi, time, cat, real):
        """user (B,), poi/time/cat (B, L), real (B, L): ô thật. Chỉ số bắt đầu từ 0. Trả về đầu ra ở các ô thật"""
        B, L = poi.shape
        u = self.user(user)[:, None].expand(-1, L, -1)
        up = self.fuse(self.fuse1, u, self.gcn(X, A)[poi])
        tc = self.fuse(self.fuse2, self.time(time.reshape(-1, 1)).view(B, L, -1), self.cat(cat))
        src = torch.cat((up, tc), -1).transpose(0, 1)                                       # (L, B, d)
        mask = self.seq.generate_square_subsequent_mask(L).to(src.device)
        out_poi, out_time, out_cat = (o.transpose(0, 1)[real] for o in self.seq(src, mask))
        return out_poi + self.attn_rows(X, A, poi[real]), out_time[:, 0], out_cat


class GETNext(protocol.Trainer):
    replays_lr = True       # learning rate giảm theo loss val, nên giai đoạn 2 dùng lại lịch của giai đoạn 1

    @staticmethod
    def hyper(data):        # param_parser.py
        return dict(poi_embed_dim=128, user_embed_dim=128, time_embed_dim=32, cat_embed_dim=32, gcn_nhid=(32, 64), gcn_dropout=0.3, node_attn_nhid=128,
                    transformer_nhead=2, transformer_nhid=1024, transformer_nlayers=2, transformer_dropout=0.3, time_loss_weight=10,
                    lr=1e-3, weight_decay=5e-4, lr_factor=0.1, lr_patience=10, batch_size=20, epochs=100, patience=10)

    def build(self):
        d, hp = self.data, self.hp
        code = protocol.load_code('GETNext-master/model.py')
        self.model = Net(code, d.n_user, d.n_poi, d.n_cat, hp).to(d.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', factor=hp.lr_factor, patience=hp.lr_patience)
        # Đồ thị chỉ từ train; POI chưa có trong train vẫn là nút với số check-in 0
        count = torch.bincount(d.poi[d.is_train], minlength=d.n_poi + 1)[1:]
        self.X = torch.cat([count[:, None], F.one_hot(d.poi_cat[1:] - 1, d.n_cat), d.lat[1:, None], d.lon[1:, None]], 1).float()
        first, last = d.first[d.train_seqs], d.last[d.train_seqs]
        rows, real = d.rows(first, last)                                    # mọi bước đi trong quỹ đạo train
        a, b = d.poi[rows[real]] - 1, d.poi[rows[real] + 1] - 1
        diag = torch.arange(d.n_poi, device=d.device)
        index = torch.cat([torch.stack([a, b]), diag.expand(2, -1)], 1)
        A = torch.sparse_coo_tensor(index, torch.ones(index.shape[1], device=d.device), (d.n_poi, d.n_poi)).coalesce()      # A + I
        degree = torch.zeros(d.n_poi, device=d.device).index_add_(0, A.indices()[0], A.values())
        self.A = torch.sparse_coo_tensor(A.indices(), A.values() / degree[A.indices()[0]], A.shape).coalesce().to_sparse_csr()

    def inputs(self, seqs):
        d = self.data
        rows, real = d.rows(d.first[seqs], d.last[seqs])
        slot = lambda r: (d.hour[r] * 2 + (d.time[r] % 3600 >= 1800)).float() / 48          # nửa giờ trong ngày, như norm_in_day_time
        nxt = rows[real] + 1
        x = (d.user[rows[:, 0]] - 1, d.poi[rows] - 1, slot(rows), d.cat[rows] - 1, real)
        return x, (d.poi[nxt] - 1, slot(nxt), d.cat[nxt] - 1), real.sum(1)

    def total_loss(self, out, y):
        (poi, time, cat), (y_poi, y_time, y_cat) = out, y
        return F.cross_entropy(poi, y_poi) + F.mse_loss(time, y_time) * self.hp.time_loss_weight + F.cross_entropy(cat, y_cat)

    def batches(self):
        return self.data.split(self.data.train_seqs, self.hp.batch_size, self.generator)

    def loss(self, seqs):
        x, y, _ = self.inputs(seqs)
        return self.total_loss(self.model(self.X, self.A, *x), y)

    def eval_batches(self):
        self.val_losses = []
        for seqs in self.data.split(self.data.eval_seqs, self.hp.batch_size):
            x, y, n = self.inputs(seqs)
            out = self.model(self.X, self.A, *x)
            self.val_losses.append(self.total_loss(out, y))
            last = n.cumsum(0) - 1                                          # đầu ra xếp phẳng theo quỹ đạo: ô cuối của từng quỹ đạo
            yield F.pad(out[0][last], (1, 0)), y[0][last] + 1

    def end_epoch(self, val):
        if val is not None:
            self.scheduler.step(torch.stack(self.val_losses).mean().item())
