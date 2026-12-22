"""SNPM (AAAI 2023): dùng nguyên GMSRModel (GMSR.py) và KGEModel (RotatE/KGEModel.py); viết lại phần phụ thuộc faiss, scipy, sklearn bằng PyTorch.

Đầu vào: cửa sổ 20 check-in liên tiếp của user (không chia theo quỹ đạo); khi đánh giá là 20 check-in ngay trước check-in cần đoán.
Các bước chuẩn bị (graph(), chỉ dùng check-in train, chung cho mọi seed vì đây là bước dựng đồ thị):
    1. RotatE học quan hệ "đi trước / đi sau" giữa các POI, 2.000 bước -> 100 POI gần nhất của mỗi POI.
    2. Phân cụm phổ: 20 vector riêng của Laplacian, k-means 200 cụm -> vector ban đầu và cụm của mỗi POI.
    3. Đồ thị láng giềng động (DyGraph) học trước 30 epoch.
Model chính: láng giềng động -> GMSR (nhìn lại 6 trạng thái) -> trung bình có trọng số theo thời gian và khoảng cách -> điểm từng POI.

Khác code gốc:
    - Giữ mọi user; bản gốc bỏ user có dưới 101 check-in (bỏ gần hết user của Yelp). Cửa sổ cuối ngắn hơn 20 vẫn được dùng.
    - Mốc thời gian giữ nguyên độ chính xác tới giây; bản gốc ép sang float32 nên sai tới 128 giây.
    - train.py nạp dyn_network_60.pth trong khi train_copy.py chỉ lưu dyn_network_30.pth: ở đây dùng bản 30 epoch như Readme.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import protocol
from dataset import dense_rows


class NeighborNet(nn.Module):
    """DyGraph của tác giả (network_dgraph.py), tính cho cả batch một lần thay vì lặp từng cụm"""

    def __init__(self, vecs, cluster):
        super().__init__()
        self.register_buffer('vecs', vecs)              # vector ban đầu của POI (chỉ số từ 0); lưu cùng model để nạp lại được
        self.register_buffer('cluster', cluster)
        size = cluster.bincount()
        real = torch.arange(int(size.max()), device=cluster.device)[None] < size[:, None]
        members = torch.zeros_like(real, dtype=torch.long)
        members[real] = cluster.argsort(stable=True)                    # hàng c = các POI của cụm c, đệm bên phải
        self.register_buffer('size', size, persistent=False)
        self.register_buffer('real', real, persistent=False)
        self.register_buffer('members', members, persistent=False)
        self.seq_embedding_layer1, self.seq_embedding_layer2 = nn.Linear(100, 20), nn.Linear(20, 10)
        self.vec_embedding_layer1, self.vec_embedding_layer2 = nn.Linear(20, 20), nn.Linear(20, 10)

    def poi_vectors(self):
        return self.vec_embedding_layer2(F.relu(self.vec_embedding_layer1(self.vecs)))

    def queries(self, x):
        """x (L, B). Vector truy vấn từ check-in hiện tại và 4 check-in trước; thiếu thì lặp lại chính nó như bản gốc"""
        e = self.vecs[x]
        back = [torch.cat((e[:k], e[:len(e) - k])) if len(e) > k else e for k in (4, 3, 2, 1)]
        return self.seq_embedding_layer2(F.relu(self.seq_embedding_layer1(torch.cat((*back, e), -1)))).flatten(0, 1)

    def forward(self, x, table):
        """Embedding của mỗi check-in = trung bình có trọng số của chính nó và 10 láng giềng gần nhất trong cùng cụm"""
        poi = x.flatten()
        mates, real = self.members[self.cluster[poi]], self.real[self.cluster[poi]]        # (số check-in, cỡ cụm lớn nhất)
        d = ((self.poi_vectors()[mates] - self.queries(x)[:, None]) ** 2).sum(-1).clamp(min=1e-12).sqrt()      # chặn dưới: đạo hàm của sqrt(0) là vô cùng
        near, at = d.masked_fill(~real, float('inf')).topk(min(10, d.shape[1]), largest=False)
        idx = mates.gather(1, at)
        value = torch.where(near.isinf(), near.new_tensor(float('-inf')), torch.exp(-0.02 * near.masked_fill(near.isinf(), 0)))
        weight = torch.cat((value, torch.ones_like(value[:, :1])), 1).softmax(1)
        return (torch.cat((table[idx], table[poi][:, None]), 1) * weight[..., None]).sum(1).view(*x.shape, -1)

    def pretrain_loss(self, x, y, real):
        """POI kế tiếp phải gần truy vấn hơn POI ngẫu nhiên khác cụm. x, y (L, B)"""
        q, vec = self.queries(x)[real.flatten()], self.poi_vectors()
        c, y = self.cluster[x[real]], y[real]
        k = self.size[c].clamp(max=10)
        neg = torch.randint(len(vec), (len(q), 10), device=q.device)
        for _ in range(20):
            bad = self.cluster[neg] == c[:, None]
            if not bad.any():
                break
            neg = torch.where(bad, torch.randint_like(neg, len(vec)), neg)
        norm = lambda a: (a ** 2).sum(-1).clamp(min=1e-12).sqrt()
        gap = norm(vec[neg] - q[:, None]) - norm(vec[y] - q)[:, None]
        used = torch.arange(10, device=q.device)[None] < k[:, None]
        return -F.logsigmoid(gap)[used].mean()


# ---------------------------------------------------------------- dựng đồ thị
def rotate(pairs, n_poi, steps, batch=4096, n_neg=64):
    """RotatE với một quan hệ duy nhất. pairs (2, m): các cặp POI đi liền nhau, đủ hai chiều và cả (i, i)"""
    dev = pairs.device
    model = protocol.load_code('SNPM-main/RotatE/KGEModel.py').KGEModel(n_poi, 1, 200, 6, True, False).to(dev)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    known = (pairs[0] * n_poi + pairs[1]).sort().values
    order, at = torch.randperm(pairs.shape[1], device=dev), 0
    for _ in range(steps):
        if at >= len(order):
            order, at = torch.randperm(len(order), device=dev), 0
        head, tail = pairs[:, order[at:at + batch]]
        at += batch
        neg = torch.randint(n_poi, (len(head), n_neg), device=dev)
        for _ in range(5):          # thay các mẫu âm trùng cặp có thật
            key = head[:, None] * n_poi + neg
            hit = known[torch.searchsorted(known, key).clamp(max=len(known) - 1)] == key
            neg = torch.where(hit, torch.randint_like(neg, n_poi), neg)
        pos = torch.stack([head, torch.zeros_like(head), tail], 1)
        loss = -(F.logsigmoid(model(pos)).mean() + F.logsigmoid(-model((pos, neg), 'tail-batch')).mean()) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@torch.no_grad()
def nearest(model, n_poi, k=100):
    """Với mỗi POI: k POI có xác suất đi kế tiếp cao nhất theo RotatE, và xác suất đó"""
    h_re, h_im = model.entity_embedding.chunk(2, 1)
    phase = model.relation_embedding[0] / (model.embedding_range.item() / 3.14159265358979323846)
    r_re, r_im = h_re * phase.cos() - h_im * phase.sin(), h_re * phase.sin() + h_im * phase.cos()
    out = []
    for i in torch.arange(n_poi, device=h_re.device).split(64):
        d = torch.zeros(len(i), n_poi, device=h_re.device)
        for t in torch.arange(n_poi, device=h_re.device).split(4096):
            d[:, t] = ((r_re[i][:, None] - h_re[t][None]) ** 2 + (r_im[i][:, None] - h_im[t][None]) ** 2).sqrt().sum(-1)
        out.append(torch.sigmoid(model.gamma.item() - d).topk(min(k, n_poi), 1))
    return torch.cat([o.indices for o in out]), torch.cat([o.values for o in out])


@torch.no_grad()
def spectral(index, value, n_poi, dim=20, k=100, iters=300):
    """20 vector riêng ứng với các trị riêng nhỏ nhất (khác 0) của Laplacian D^-1 (D - W), W = tương đồng cosine giữa các hàng"""
    dev = index.device
    row = torch.arange(n_poi, device=dev).repeat_interleave(index.shape[1])
    diag = torch.arange(n_poi, device=dev)
    G = torch.sparse_coo_tensor(torch.cat([torch.stack([row, index.flatten()]), diag.expand(2, -1)], 1),
                                torch.cat([value.flatten(), torch.full((n_poi,), 0.01, device=dev)]), (n_poi, n_poi)).coalesce()
    norm = torch.zeros(n_poi, device=dev).index_add_(0, G.indices()[0], G.values() ** 2).sqrt()
    G = torch.sparse_coo_tensor(G.indices(), G.values() / norm[G.indices()[0]], G.shape).coalesce()
    G, near = G.to_sparse_csr(), []
    for i in diag.split(1000):
        near.append((G @ dense_rows(G, i).T).T.topk(min(k, n_poi), 1))
    j, v = torch.cat([o.indices for o in near]), torch.cat([o.values for o in near])
    # Đối xứng hóa, giữ giá trị lớn hơn của hai chiều
    row = diag.repeat_interleave(j.shape[1])
    key = torch.cat([row * n_poi + j.flatten(), j.flatten() * n_poi + row])
    key, at = key.unique(return_inverse=True)
    w = torch.zeros(len(key), device=dev).scatter_reduce_(0, at, v.flatten().repeat(2), 'amax')
    i, j = key // n_poi, key % n_poi
    scale = torch.zeros(n_poi, device=dev).index_add_(0, i, w).double().rsqrt()
    S = torch.sparse_coo_tensor(torch.stack([i, j]), w.double() * scale[i] * scale[j], (n_poi, n_poi)).coalesce().to_sparse_csr()
    # Trị riêng nhỏ nhất của Laplacian = lớn nhất của S = D^-1/2 W D^-1/2. Lặp không gian con trên (S + I) / 2 (mọi trị riêng >= 0)
    n_vec = min(n_poi, 160)
    Q = torch.linalg.qr(torch.randn(n_poi, n_vec, device=dev, dtype=torch.double))[0]
    for _ in range(iters):
        Q = torch.linalg.qr((S @ Q + Q) / 2)[0]
    lam, U = torch.linalg.eigh(Q.T @ (S @ Q))
    lam, U = lam.flip(0), (Q @ U).flip(1)
    first = int((1 - lam < 1e-5).sum())             # bỏ các vector hằng trên từng thành phần liên thông
    if first + dim > n_vec:
        first = n_vec - dim
    vec = U[:, first:first + dim] * scale[:, None]
    return (vec / vec.norm(dim=0)).float()


@torch.no_grad()
def kmeans(x, k=200, iters=250):
    k = min(k, len(x))
    center = x[torch.randperm(len(x), device=x.device)[:k]].clone()
    label = None
    for _ in range(iters):
        new = torch.cdist(x, center).argmin(1)
        if label is not None and (new == label).all():
            break
        label = new
        count = label.bincount(minlength=k)
        center = torch.zeros_like(center).index_add_(0, label, x) / count.clamp(min=1)[:, None]
        empty = (count == 0).nonzero()[:, 0]
        if len(empty):              # cụm rỗng: lấy điểm bất kỳ của cụm đông nhất (faiss cũng tách cụm đông)
            big = (label == count.argmax()).nonzero()[:, 0]
            center[empty] = x[big[torch.randint(len(big), (len(empty),), device=x.device)]]
    return torch.cdist(x, center).argmin(1)


class SNPM(protocol.Trainer):
    @staticmethod
    def hyper(data):        # setting.py, train.py, Graph_Trainer.py, spectral_clustering.py, train_copy.py
        return dict(hidden=20, k=6, window=20, lambda_t=0.1, lambda_s=1000, l2=1.5e-6, lr=0.01, milestones=(20, 30, 40, 50), gamma=0.2,
                    batch_size=200, epochs=100, patience=10, kge_steps=2000, clusters=200, graph_epochs=30, graph_lr=2e-3, graph_seed=42)

    def build(self):
        d, hp = self.data, self.hp
        # Mọi cửa sổ 20 check-in của phần train: đầu vào [bắt đầu, kết thúc), đích là dòng kế tiếp
        start = d.user_first[1:-1]
        n = (d.train_end[1:] - 1 - start).clamp(min=0)
        count = -(-n // hp.window)
        user = torch.arange(d.n_user, device=d.device).repeat_interleave(count)
        nth = torch.arange(len(user), device=d.device) - (count.cumsum(0) - count)[user]
        self.win_start = start[user] + nth * hp.window
        self.win_end = torch.minimum(self.win_start + hp.window, d.train_end[1:][user] - 1)

        saved = self.options.get('saved')
        if saved:                   # nạp lại model đã lưu: dùng đúng đồ thị của nó
            pre = NeighborNet(saved['pre_model.vecs'].to(d.device), saved['pre_model.cluster'].to(d.device))
        else:
            key = (hp.graph_seed, hp.kge_steps, hp.clusters, hp.graph_epochs, self.max_steps)
            cache = d.__dict__.setdefault('snpm_graph', {})
            if key not in cache:    # đồ thị dùng chung cho mọi seed; không làm lệch bộ sinh số của lần chạy này
                with torch.random.fork_rng():
                    torch.manual_seed(hp.graph_seed)
                    cache[key] = self.graph()
            vecs, cluster, weights = cache[key]
            pre = NeighborNet(vecs, cluster)
            pre.load_state_dict(weights)
        gmsr = protocol.load_code('SNPM-main/GMSR.py').GMSRModel(k=hp.k, h=hp.hidden, input_size=hp.hidden)
        self.model = nn.ModuleDict(dict(GMSR=gmsr, pre_model=pre, user_encoder=nn.Embedding(d.n_user, hp.hidden),
                                        poiembedding=nn.Embedding(d.n_poi, hp.hidden), fc=nn.Linear(2 * hp.hidden, d.n_poi))).to(d.device)
        self.model.register_buffer('h0', torch.randn(hp.hidden, device=d.device) / hp.hidden)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=hp.lr)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, list(hp.milestones), hp.gamma)

    def graph(self):
        d, hp = self.data, self.hp
        same = (d.user[1:] == d.user[:-1]) & d.is_train[1:]
        a, b, diag = d.poi[:-1][same] - 1, d.poi[1:][same] - 1, torch.arange(d.n_poi, device=d.device)
        pairs = torch.stack([torch.cat([a, b, diag]), torch.cat([b, a, diag])]).unique(dim=1)
        short = bool(self.max_steps)        # chạy thử: chỉ kiểm tra chạy được, không cần học đủ
        model = rotate(pairs, d.n_poi, 50 if short else hp.kge_steps)
        vecs = spectral(*nearest(model, d.n_poi), d.n_poi, iters=30 if short else 300)
        cluster = kmeans(vecs, hp.clusters)
        net = NeighborNet(vecs, cluster).to(d.device)
        optimizer = torch.optim.Adam(net.parameters(), lr=hp.graph_lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [20, 40], 0.5)
        for _ in range(1 if short else hp.graph_epochs):
            for w in torch.randperm(len(self.win_start), device=d.device).split(hp.batch_size):
                rows, real = d.rows(self.win_start[w], self.win_end[w])
                loss = net.pretrain_loss((d.poi[rows].T - 1).clamp(min=0), (d.poi[rows + 1].T - 1).clamp(min=0), real.T)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()
        return vecs, cluster, {k: v.detach().clone() for k, v in net.state_dict().items()}

    def forward(self, start, end):
        """Điểm từng POI ở mọi bước thật của các cửa sổ [start, end). Trả về (điểm, dòng của từng bước, số bước mỗi cửa sổ)"""
        d, hp, m = self.data, self.hp, self.model
        rows, real = d.rows(start, end)
        short = hp.k - rows.shape[1]
        if short > 0:           # GMSR nhìn lại k bước nên hỏng khi cả batch đều ngắn hơn k: đệm thêm, `real` loại các ô đệm
            rows, real = F.pad(rows, (0, short)), F.pad(real, (0, short))
        rows, L, B = rows.T.contiguous(), rows.shape[1], rows.shape[0]      # (L, B) như bản gốc
        x = m['pre_model'](d.poi[rows] - 1, m['poiembedding'].weight)
        out, _ = m['GMSR'](x, m.h0.expand(hp.k, B, -1))                     # (L, B, hidden)
        # w_ij = f_t(t_i - t_j) f_s(s_i - s_j), j <= i
        t = d.time[rows]
        dt = (t[:, None] - t[None]).clamp(min=0)                            # (i, j, B), giây; j > i bị che bên dưới, không để tràn số
        phase = (dt % 86400).float() * (2 * math.pi / 86400)
        f_t = (phase.cos() + 1) / 2 * torch.exp(-(dt / 86400).float() * hp.lambda_t)
        place = torch.stack([d.lat[d.poi[rows]], d.lon[d.poi[rows]]], -1)
        f_s = torch.exp(-(place[:, None] - place[None]).norm(dim=-1).float() * hp.lambda_s)
        w = (f_t * f_s + 1e-10) * torch.ones(L, L, device=x.device).tril()[..., None]
        mean = torch.einsum('ijb,jbh->ibh', w, out) / w.sum(1)[..., None]
        user = m['user_encoder'](d.user[rows[0]] - 1)
        h = torch.cat((mean, user.expand(L, -1, -1)), -1).transpose(0, 1)[real]
        return h, rows.T[real], real.sum(1)

    def steps_per_epoch(self):
        return -(-len(self.win_start) // self.hp.batch_size)

    def batches(self):
        return self.data.split(torch.arange(len(self.win_start), device=self.data.device), self.hp.batch_size, self.generator)

    def loss(self, w):
        h, rows, _ = self.forward(self.win_start[w], self.win_end[w])
        ce = F.cross_entropy(self.model['fc'](h), self.data.poi[rows + 1] - 1)
        l2 = sum((p ** 2).sum() for n, p in self.model.named_parameters() if 'bias' not in n and 'pre_model' not in n)
        return ce + self.hp.l2 * l2

    def eval_batches(self):
        d = self.data
        for seqs in d.split(d.eval_seqs, self.hp.batch_size):
            last = d.last[seqs]
            start = torch.maximum(d.user_first[d.user[last]], last - self.hp.window)
            h, _, n = self.forward(start, last)
            yield F.pad(self.model['fc'](h[n.cumsum(0) - 1]), (1, 0)), d.poi[last]
