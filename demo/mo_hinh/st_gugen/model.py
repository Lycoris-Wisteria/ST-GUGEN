"""Một model dùng chung cho GUGEN, GUGEN+S và ST-GUGEN(alpha). Biến thể chỉ khác nhau ở đồ thị trong `g` (xem data.py).

    Trajectory Learning   : 2 GRU song song (POI, category)                              -> Y_s
    Geographical Learning : F = w_g F_g + w_d F_d + w_u F_u + w_n F_n -> Transformer     -> Y_e
    Đầu ra                : Y = Y_s + Y_e, điểm cho từng POI (cột 0 là đệm, không được xếp hạng)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from layers import GCNConv, ResidualUnit


class GraphEncoder(nn.Module):
    """GCNConv vào -> k khối residual -> GCNConv về 1 chiều -> trải phẳng theo nút -> 2 lớp Linear"""

    def __init__(self, d_in, n_layers, n_nodes, hp):
        super().__init__()
        self.n_nodes = n_nodes
        self.conv_in = GCNConv(d_in, hp['channel'])
        self.units = nn.ModuleList(ResidualUnit(hp['channel']) for _ in range(n_layers))
        self.conv_out = GCNConv(hp['channel'], 1)
        self.fc = nn.Sequential(nn.Linear(n_nodes, 128), nn.LeakyReLU(), nn.Linear(128, hp['d_model']))

    def forward(self, h, adj, batch=None, position=None, n_graphs=1):
        """h: đặc trưng nút đã nhân trọng số của conv_in. Trả về (n_graphs, d_model)"""
        h = F.leaky_relu(self.conv_in.propagate(h, adj))
        for unit in self.units:
            h = unit(h, adj, batch, n_graphs)
        h = F.leaky_relu(self.conv_out(h, adj))[:, 0]
        if batch is None:
            return self.fc(h[None])
        dense = torch.zeros(n_graphs, self.n_nodes, device=h.device).index_put((batch, position), h)
        return self.fc(dense)


class AttributeGraphNet(nn.Module):
    """G_g hoặc G_u: nút có (POI, category, lat, lon, freq)"""

    def __init__(self, sizes, n_layers, n_nodes, hp):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n, d) for n, d in (
            (sizes['poi'] + 1, hp['d_poi']), (sizes['cat'] + 1, hp['d_cat']), (sizes['lat'], hp['d_lat']), (sizes['lon'], hp['d_lon'])))
        d_in = hp['d_poi'] + hp['d_cat'] + hp['d_lat'] + hp['d_lon'] + 1
        self.encoder = GraphEncoder(d_in, n_layers, n_nodes, hp)

    def forward(self, attributes, freq, adj, **kw):
        x = torch.cat([emb(attributes[:, i]) for i, emb in enumerate(self.emb)] + [freq[:, None]], dim=1)
        return self.encoder(self.encoder.conv_in.lin(x), adj, **kw)


class DistanceGraphNet(nn.Module):
    """G_d hoặc G_st: nút là danh sách k cặp (POI kề, khoảng cách)"""

    def __init__(self, sizes, n_layers, hp):
        super().__init__()
        self.d_poi, self.k = hp['d_poi'], hp['neighbors']
        self.emb = nn.Embedding(sizes['poi'] + 1, hp['d_poi'])
        self.encoder = GraphEncoder(self.k * (hp['d_poi'] + 1), n_layers, sizes['poi'], hp)

    def forward(self, ids, dis, adj):
        # Bằng Linear([Emb_1, dis_1, ..., Emb_k, dis_k]) nhưng nhân trước, tra sau: không phải tạo ma trận (số POI x 2020)
        weight = self.encoder.conv_in.lin.weight.view(-1, self.k, self.d_poi + 1)
        table = self.emb.weight @ weight[:, :, :-1].permute(2, 1, 0).reshape(self.d_poi, -1)       # (POI + 1, k * kênh)
        at = ids * self.k + torch.arange(self.k, device=ids.device)
        h = F.embedding_bag(at, table.view(-1, weight.shape[0]), mode='sum') + dis @ weight[:, :, -1].T
        return self.encoder(h, adj)


class TrajectoryNet(nn.Module):
    """Sở thích ngắn hạn: GRU trên [user, POI, giờ, thứ] và GRU trên [user, category, giờ, thứ], công thức (4)-(11)"""

    def __init__(self, sizes, hp):
        super().__init__()
        self.user, self.poi, self.cat = (nn.Embedding(sizes[n] + 1, hp['d_' + n]) for n in ('user', 'poi', 'cat'))
        self.hour, self.week = nn.Embedding(24, hp['d_hour']), nn.Embedding(7, hp['d_week'])
        rest = hp['d_user'] + hp['d_hour'] + hp['d_week']

        def gru(d):
            return nn.GRU(d + rest, hp['gru_hidden'], hp['gru_layers'], batch_first=True, dropout=hp['dropout'] if hp['gru_layers'] > 1 else 0)
        self.gru_poi, self.gru_cat = gru(hp['d_poi']), gru(hp['d_cat'])
        self.out_poi, self.out_cat = nn.Linear(hp['gru_hidden'], sizes['poi'] + 1), nn.Linear(hp['gru_hidden'], sizes['poi'] + 1)

    def hidden(self, x, select):
        user, poi, cat, hour, week = x.unbind(-1)
        user, time = self.user(user), torch.cat([self.hour(hour), self.week(week)], -1)
        h_poi = self.gru_poi(torch.cat([user, self.poi(poi), time], -1))[0]
        h_cat = self.gru_cat(torch.cat([user, self.cat(cat), time], -1))[0]
        return torch.cat([h_poi[select], h_cat[select]], -1)

    def score(self, h):
        h_poi, h_cat = h.chunk(2, -1)
        return self.out_poi(h_poi) + self.out_cat(h_cat)


class PositionalEncoding(nn.Module):
    def __init__(self, d, dropout, max_len=1000):
        super().__init__()
        position = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * div), torch.cos(position * div)
        self.register_buffer('pe', pe[:, None], persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):       # (L, B, d)
        return self.dropout(x + self.pe[:len(x)])


class STGUGEN(nn.Module):
    def __init__(self, sizes, hp):
        super().__init__()
        d = hp['d_model']
        self.scale = math.sqrt(d)
        self.net_g = AttributeGraphNet(sizes, hp['layers_g'], sizes['poi'], hp)
        self.net_d = DistanceGraphNet(sizes, hp['layers_d'], hp)
        self.net_u = AttributeGraphNet(sizes, hp['layers_u'], sizes['user_nodes'], hp)
        self.trajectory = TrajectoryNet(sizes, hp)
        self.neighbor = nn.Linear(hp['neighbors'] * (hp['d_poi'] + 1), d)
        self.fusion = nn.Parameter(torch.full((4,), 0.25))      # W_g, W_d, W_u, W_n
        self.position = PositionalEncoding(d, hp['dropout'])
        layer = nn.TransformerEncoderLayer(d, hp['tran_heads'], hp['tran_ffn'], hp['dropout'])
        self.transformer = nn.TransformerEncoder(layer, hp['tran_layers'], enable_nested_tensor=False)
        self.decoder = nn.Linear(d, sizes['poi'] + 1)
        nn.init.uniform_(self.decoder.weight, -0.1, 0.1)
        nn.init.zeros_(self.decoder.bias)

    def global_features(self, g):
        """F_g, F_d: chung cho mọi mẫu. Khi đánh giá chỉ cần tính một lần cho cả tập"""
        return self.net_g(g.attributes[1:], g.freq_g, g.adj_g), self.net_d(g.near_ids, g.near_dis, g.adj_d)

    def geographical(self, x, select, f, g):
        """x, select: các quỹ đạo có độ dài gần nhau; f (B, d): phần đặc trưng không phụ thuộc bước"""
        poi = x[:, :, 1]        # hàng xóm N lấy theo POI ở TỪNG bước, bước t không thấy POI phía sau
        f_n = self.neighbor(torch.cat([self.trajectory.poi(g.n_ids[poi]), g.n_dis[poi][..., None]], -1).flatten(2))
        f = f[:, None] + self.fusion[3] * f_n                                   # (B, L, d)
        h = self.position(f.transpose(0, 1) * self.scale)                       # (L, B, d): vị trí theo trục thời gian
        length = x.shape[1]
        # Mặt nạ nhân quả. Đệm nằm bên phải nên các bước thật không bao giờ nhìn thấy vị trí đệm
        mask = torch.full((length, length), float('-inf'), device=x.device).triu(1)
        # Nhân MATH = cách tính của PyTorch 1.8. Nhân tối ưu của 2.x thỉnh thoảng cho gradient NaN vì điểm attention rất lớn
        with sdpa_kernel(SDPBackend.MATH):
            return self.transformer(h, mask).transpose(0, 1)[select]

    def forward(self, x, select, users, g, shared=None):
        """x (B, L, 5) = [user, POI, category, giờ, thứ], đệm 0 bên phải; select (B, L) = các bước cần dự đoán, không gồm ô đệm.
        Trả về điểm (số bước được chọn, số POI + 1)"""
        f_g, f_d = self.global_features(g) if shared is None else shared
        f_u = self.net_u(users.attributes, users.freq, users.adj, batch=users.batch, position=users.position, n_graphs=users.n)
        w = self.fusion
        f = (w[0] * f_g + w[1] * f_d + w[2] * f_u)[users.index]                 # (B, d)
        # Quỹ đạo dài ngắn rất lệch (trung vị 4, dài nhất 98): chạy riêng từng nhóm độ dài để khỏi tính trên ô đệm
        length, order = (x[:, :, 1] > 0).sum(1), (select.flatten().cumsum(0) - 1).view_as(select)
        long, geo, tra, at = length.max().item(), [], [], []
        edges = [0, 4, 12, long] if x.shape[0] * long > 2000 and long > 12 else [0, long]
        for low, high in zip(edges, edges[1:]):
            row = ((length > low) & (length <= high)).nonzero()[:, 0]
            if len(row):
                part, chosen = x[row, :high], select[row, :high]
                geo.append(self.geographical(part, chosen, f[row], g))
                tra.append(self.trajectory.hidden(part, chosen))
                at.append(order[row, :high][chosen])
        back = torch.cat(at).argsort()
        return self.trajectory.score(torch.cat(tra)[back]) + self.decoder(torch.cat(geo)[back])
