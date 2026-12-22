"""HGARN (KDD 2024, bản hgat_newloss): dùng nguyên lớp Model trong HGARN-master/Mymodel/hgat_newloss.py.

Đầu vào: MỌI check-in trước đó của user (các quỹ đạo cũ + quỹ đạo hiện tại trừ check-in cuối), mỗi quỹ đạo train là một mẫu.
    Đồ thị: POI cách nhau 1-100 m; POI - category; category đi cùng nhau trong cùng khung 2 giờ của một user (từ train).
Loss = 0,2 x log xác suất trung bình trên POI đã tới trước đó (khác đích) + 0,8 x log xác suất của đích, cho cả POI và category.

Lỗi của code gốc đã sửa (không sửa file gốc, thay lớp khi nạp):
    - GAT.attentions là list Python nên trọng số của các đầu attention không nằm trong model.parameters(): không bao giờ được học,
      và dropout của chúng vẫn bật khi đánh giá. Ở đây dùng ModuleList.
    - Attention dày đặc (P + C) x (P + C) không vừa bộ nhớ với Yelp: ở đây chỉ tính trên các cạnh có thật, cùng công thức.
      Nút không có láng giềng nhận trung bình của mọi nút, đúng như softmax trên hàng toàn -9e15 của bản gốc.
    - Mỗi epoch duyệt đủ mọi mẫu một lần (bản gốc bốc batch ngẫu nhiên có lặp).
"""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax

import protocol
from dataset import haversine


def sparse_attention(self, h, adj):
    """Thay GraphAttentionLayer.forward. adj = (cạnh (2, m): nút i nhận từ nút j, số nút)"""
    (i, j), n = adj
    Wh = h @ self.W
    e = self.leakyrelu((Wh @ self.a[:self.out_features])[i] + (Wh @ self.a[self.out_features:])[j])[:, 0]
    att = F.dropout(softmax(e, i, num_nodes=n), self.dropout, self.training)
    out = torch.zeros_like(Wh).index_add(0, i, att[:, None] * Wh[j])
    alone = torch.ones(n, dtype=torch.bool, device=h.device).index_fill_(0, i, False)
    out = torch.where(alone[:, None], Wh.mean(0, keepdim=True), out)
    return F.elu(out) if self.concat else out


def build_model(params):
    code = protocol.load_code('HGARN-master/Mymodel/hgat_newloss.py')
    code.GraphAttentionLayer.forward = sparse_attention
    model = code.Model(params)
    for gat in (model.l_gat, model.c_hidden_gat, model.c_gat):
        gat.attentions = nn.ModuleList(gat.attentions)
    return model


def graphs(d, dist):
    """(cạnh, số nút) của l_adj, c_h_adj, cc_adj"""
    P, C, dev = d.n_poi, d.n_cat, d.device
    lat, lon = d.lat[1:], d.lon[1:]
    near = []
    for part in torch.arange(P, device=dev).split(500):
        km = haversine(lat[part][:, None], lon[part][:, None], lat[None], lon[None])
        i, j = ((km < dist) & (km > 0.001)).nonzero(as_tuple=True)
        near.append(torch.stack([part[i], j]))
    l_adj = torch.cat(near, 1)
    p, c = torch.arange(P, device=dev), d.poi_cat[1:] - 1
    c_h_adj = torch.stack([torch.cat([p, P + c]), torch.cat([P + c, p])])
    # category cùng xuất hiện trong khung giờ th của một user
    train = d.is_train
    slot = d.user[train] * 12 + d.hour[train] // 2
    seen = torch.stack([slot, d.cat[train] - 1]).unique(dim=1)
    S = torch.sparse_coo_tensor(seen, torch.ones(seen.shape[1], device=dev), (int(slot.max()) + 1, C)).coalesce()
    count = torch.sparse.mm(S.t(), S.to_dense())
    count.fill_diagonal_(0)
    i, j = (count >= count.mean()).nonzero(as_tuple=True)
    eye = torch.arange(C, device=dev)
    cc_adj = torch.stack([torch.cat([i, eye, C + eye]), torch.cat([j, C + eye, eye])])
    return (l_adj, P), (c_h_adj, P + C), (cc_adj, 2 * C)


class HGARN(protocol.Trainer):
    @staticmethod
    def hyper(data):        # train.py
        return dict(u_dim=20, l_dim=200, th_dim=20, tw_dim=10, c_dim=200, nhid=16, num_heads=2, gat_outdim=50, alpha=0.2, rnn_dim=600, rnn_layer=1,
                    dropout=0.1, res_factor=0.1, dist=0.1, gt_w=0.8, lam_l=1, lam_c=1, lr=2e-4, weight_decay=1e-4, step_size=1, gamma=0.8,
                    batch_size=64, epochs=80, patience=10, history=0)

    def build(self):
        d, hp = self.data, self.hp
        params = SimpleNamespace(**vars(hp), uid_size=d.n_user, pid_size=d.n_poi, cid_size=d.n_cat, gpu=d.device.index or 0, setting=0, sum_loss=False)
        self.model = build_model(params).to(d.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, hp.step_size, hp.gamma)
        self.graphs = graphs(d, hp.dist)
        self.start = d.user_first[d.user[d.first]]                      # mọi check-in của user từ đầu
        if hp.history:                                                  # > 0: chỉ lấy bấy nhiêu check-in gần nhất
            self.start = torch.maximum(self.start, d.last - hp.history)

    def groups(self, seqs, generator=None):
        """Chia batch. Các mẫu trong một batch có độ dài gần nhau để khỏi tính nhiều trên ô đệm (kết quả không đổi)"""
        size = self.hp.batch_size
        if generator is None:
            parts = self.data.split(seqs, size)
        else:
            chunks = self.data.split(seqs, size * 50, generator)
            parts = [c[(self.data.last - self.start)[c].argsort()].split(size) for c in chunks]
            parts = [p for c in parts for p in c]
        parts = list(parts)
        if len(parts) > 1 and len(parts[-1]) == 1:                      # code gốc squeeze() hỏng khi batch có 1 mẫu
            parts[-2:] = [torch.cat(parts[-2:])]
        if generator is not None:                                       # xáo SAU khi gộp mẫu lẻ, nếu không mẫu lẻ nằm ở giữa và không được gộp
            parts = [parts[i] for i in torch.randperm(len(parts), generator=generator).tolist()]
        return parts

    def inputs(self, seqs):
        d = self.data
        rows, real = d.rows(self.start[seqs], d.last[seqs])
        x = [a * real for a in (d.poi[rows], d.week[rows] + 1, d.hour[rows] // 2 + 1, d.cat[rows])]
        last = d.last[seqs]
        return (d.user[last][:, None], *x), real.sum(1), d.poi[last], d.cat[last]

    def forward(self, x, n):
        return self.model(x, (None, n.cpu()), *self.graphs)

    def weighted(self, score, seen, target):
        """calculate_loss của tác giả, tính cho cả batch một lần. seen: id đã tới (0 = đệm)"""
        logp = F.log_softmax(score, 1)
        other = (seen > 0) & (seen != target[:, None])
        count = other.sum(1)
        past = (logp.gather(1, (seen - 1).clamp(min=0)) * other).sum(1) / count.clamp(min=1)        # tần suất = trung bình trên các lần tới
        now = logp.gather(1, target[:, None] - 1)[:, 0]
        return -(((1 - self.hp.gt_w) * past + self.hp.gt_w * now) * (count > 0)).sum() / len(target)

    def batches(self):
        return self.groups(self.data.train_seqs, self.generator)

    def loss(self, seqs):
        x, n, poi, cat = self.inputs(seqs)
        l_pred, c_pred = self.forward(x, n)
        return self.hp.lam_l * self.weighted(l_pred, x[1], poi) + self.hp.lam_c * self.weighted(c_pred, x[4], cat)

    def eval_batches(self):
        for seqs in self.groups(self.data.eval_seqs):
            x, n, poi, _ = self.inputs(seqs)
            yield F.pad(self.forward(x, n)[0], (1, 0)), poi
