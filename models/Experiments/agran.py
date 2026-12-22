"""AGRAN (SIGIR 2023): dùng nguyên model_ag.py và AGCN.py của tác giả.

Đầu vào: 50 check-in gần nhất của user (không chia theo quỹ đạo), ma trận chênh lệch thời gian và khoảng cách giữa chúng.
    Mỗi user là MỘT mẫu train (như code gốc). Ở val/test, đầu vào là mọi check-in trước check-in cần đoán.
Ít POI (NYC): bản đầy đủ, đồ thị tương đồng P x P. Nhiều POI (Yelp): bản anchor của tác giả, vì P x P của 18.000 POI không vừa 8 GB.

Khác code gốc:
    - Ma trận prior (sin_transaction_kl_notest.npz) dựng lại từ dữ liệu này theo đúng công thức đã giải mã từ file gốc:
      số lần chuyển i -> j chia cho giá trị lớn nhất của hàng, cộng đường chéo 1.
      File gốc có 5 hàng NaN (POI không chuyển đi đâu) làm loss thành NaN; ở đây các hàng đó là hàng đơn vị.
    - Chọn epoch theo MRR trên val thay vì lấy kết quả test tốt nhất trong các epoch.
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import protocol
from dataset import dense_rows, haversine


class AGRAN(protocol.Trainer):
    @staticmethod
    def hyper(data):
        shared = dict(maxlen=50, hidden_units=64, time_span=256, dis_span=256, kl_reg=1.0, lr=1e-3, betas=(0.9, 0.98), patience=10)
        if data.n_poi <= 8000:      # main.py
            return dict(shared, anchor_num=0, num_blocks=3, num_heads=2, dropout_rate=0.3, l2_emb=1e-4, batch_size=128, epochs=100)
        # anchor-version/main_anchor.py
        return dict(shared, anchor_num=500, layer_num=3, num_blocks=2, num_heads=1, dropout_rate=0.2, l2_emb=1e-3, batch_size=64, epochs=100)

    def build(self):
        d, hp = self.data, self.hp
        folder = 'AGRAN-master/anchor-version/' if hp.anchor_num else 'AGRAN-master/'
        # AGCN.py của bản anchor import sparse_dropout từ utils_ag (cần scipy) nhưng không dùng tới
        agcn = protocol.load_code(folder + 'AGCN.py', utils_ag=SimpleNamespace(sparse_dropout=None))
        code = protocol.load_code(folder + 'model_ag.py', AGCN=agcn)
        args = SimpleNamespace(**vars(hp), device=d.device)
        self.model = (code.AGRAN_anchor if hp.anchor_num else code.AGRAN)(d.n_user, d.n_poi, d.n_poi, args).to(d.device)
        for p in self.model.parameters():
            if p.dim() > 1:
                torch.nn.init.xavier_uniform_(p)
        if hp.anchor_num:       # predict() cần lại các anchor của epoch vừa train
            self.model.register_buffer('anchor_idx', torch.zeros(hp.anchor_num, dtype=torch.long, device=d.device))
        decay = [p for n, p in self.model.named_parameters() if not n.endswith('bias') and 'bn' not in n]
        no_decay = [p for n, p in self.model.named_parameters() if n.endswith('bias') or 'bn' in n]
        self.optimizer = torch.optim.Adam([dict(params=decay), dict(params=no_decay, weight_decay=0.0)], lr=hp.lr, betas=tuple(hp.betas), weight_decay=hp.l2_emb)

        # Số thứ tự thời gian theo user: (t - t đầu) / khoảng cách nhỏ nhất giữa 2 check-in train liên tiếp
        user_first, train_end = d.user_first[1:-1], d.train_end[1:]
        self.users = (train_end - user_first >= 2).nonzero()[:, 0] + 1      # cần ít nhất một lần di chuyển
        self.train_end = d.train_end
        gap = torch.full((d.n_user + 1,), 2 ** 60, device=d.device)
        same = (d.user[1:] == d.user[:-1]) & d.is_train[1:]
        step = (d.time[1:] - d.time[:-1])[same]
        gap.scatter_reduce_(0, d.user[1:][same][step > 0], step[step > 0], 'amin')
        gap[gap == 2 ** 60] = 1
        self.time_id = torch.round((d.time - d.time[d.user_first[d.user]]).double() / gap[d.user].double()).long() + 1

        # prior: số lần chuyển i -> j giữa hai check-in train liên tiếp của cùng user
        a, b = d.poi[:-1][same], d.poi[1:][same]
        count = torch.sparse_coo_tensor(torch.stack([a - 1, b - 1]), torch.ones(len(a), device=d.device), (d.n_poi, d.n_poi)).coalesce()
        i, v = count.indices(), count.values()
        top = torch.zeros(d.n_poi, device=d.device).scatter_reduce_(0, i[0], v, 'amax')
        diag = torch.arange(d.n_poi, device=d.device)
        self.prior = torch.sparse_coo_tensor(torch.cat([i, diag.expand(2, -1)], 1), torch.cat([v / top[i[0]], torch.ones(d.n_poi, device=d.device)]),
                                             (d.n_poi, d.n_poi)).coalesce().to_sparse_csr()
        if not hp.anchor_num:
            self.prior_full = self.prior.to_dense()

    def inputs(self, users, end):
        """Các check-in [end - 50, end) của user, đệm trái. Trả về seq, ma trận thời gian, ma trận khoảng cách và vị trí thật"""
        d, hp = self.data, self.hp
        rows, real = d.rows(torch.maximum(d.user_first[users], end - hp.maxlen), end, 'right')
        n = hp.maxlen - rows.shape[1]
        if n:
            rows, real = F.pad(rows, (n, 0)), F.pad(real, (n, 0))
        t = self.time_id[rows] * real                                       # ô đệm có thời gian 0 (như code gốc)
        dt = (t[:, :, None] - t[:, None, :]).abs().clamp(max=hp.time_span)
        lat, lon = d.lat[d.poi[rows]], d.lon[d.poi[rows]]
        km = haversine(lat[:, :, None], lon[:, :, None], lat[:, None, :], lon[:, None, :]).long().clamp(max=hp.dis_span)
        km[~(real[:, :, None] & real[:, None, :])] = hp.dis_span
        cpu = lambda a: a.cpu().numpy()                                     # model của tác giả tự chuyển sang GPU
        return cpu(d.poi[rows] * real), cpu(dt), cpu(km), rows, real

    def train_epoch(self):
        if self.hp.anchor_num:      # mỗi epoch chọn lại anchor
            idx = torch.randperm(self.data.n_poi, generator=self.generator)[:self.hp.anchor_num].to(self.data.device)
            self.model.anchor_idx = idx + 1
            self.prior_anchor = dense_rows(self.prior, idx)
        return super().train_epoch()

    def steps_per_epoch(self):
        return -(-len(self.users) // self.hp.batch_size)

    def batches(self):
        return self.data.split(self.users, self.hp.batch_size, self.generator)

    @staticmethod
    def soft(x):
        """softmax trên các cạnh dương; cạnh <= 0 bị loại"""
        return torch.where(x > 0, x, torch.full_like(x, -1e16)).softmax(-1)

    def loss(self, users):
        d, hp = self.data, self.hp
        seq, dt, km, rows, real = self.inputs(users, d.train_end[users] - 1)
        y = d.poi[rows + 1] * real
        if hp.anchor_num:
            _, _, logits, support = self.model(users, seq, dt, km, seq, seq, self.model.anchor_idx)
            support, prior = support.T, self.prior_anchor
        else:
            _, _, logits, _, support = self.model(users, seq, dt, km, seq, seq)
            prior = self.prior_full
        keep = y.flatten() > 0
        ce = F.cross_entropy(logits[keep], y.flatten()[keep])
        kl = F.kl_div((self.soft(support) + 1e-9).log(), self.soft(prior), reduction='batchmean')
        return ce + hp.kl_reg * kl

    def eval_batches(self):
        d = self.data
        for seqs in d.split(d.eval_seqs, self.hp.batch_size):
            last = d.last[seqs]
            seq, dt, km, _, _ = self.inputs(d.user[last], last)
            yield self.model.predict(None, seq, dt, km, None)[0], d.poi[last]
