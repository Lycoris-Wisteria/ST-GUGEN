"""Đọc processed/ do folder Graph tạo ra và ghép thành đầu vào của từng biến thể.

Giai đoạn 1: học trên train, đánh giá trên val  -> processed/<data_name>/ và <data_name>_ST/f_st.pkl. Không mở file test.
Giai đoạn 2: học trên train + val, đánh giá trên test -> processed/<data_name>_trainval/ và <data_name>_trainval_ST/f_st.pkl
"""
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

import config
from layers import Adj

sys.path.insert(0, str(config.PROJECT / 'Graph'))
import build_st_graph  # noqa: E402  (công thức STdis chỉ viết một nơi: Graph/build_st_graph.py)


def load(path):
    if not path.is_file():
        raise FileNotFoundError('Không thấy {}. Hãy chạy: python prepare_data.py'.format(path))
    with open(path, 'rb') as f:
        return pickle.load(f)


def has_sentiment(data_name):
    path = config.PROCESSED / data_name / 'checkin_train.csv'
    return not path.is_file() or 'sentiment' in pd.read_csv(path, nrows=0)      # thiếu file thì để StageData báo lỗi


def ranges(start, count):
    """Nối các dãy start[i], start[i] + 1, ..., start[i] + count[i] - 1"""
    offset = count.cumsum(0) - count
    return torch.arange(int(count.sum()), device=count.device) + (start - offset).repeat_interleave(count)


class StageData:
    def __init__(self, data_name, stage, device):
        self.data_name, self.stage, self.device = data_name, stage, device
        name = data_name + ('_trainval' if stage == 2 else '')
        self.root, self.st_root = config.PROCESSED / name, config.PROCESSED / (name + '_ST')
        self.train = self._trajectories('train')
        self.eval = self._trajectories('val' if stage == 1 else 'test')

        g_g = load(self.root / 'global_graph_data.pkl')
        x = g_g.x.long()
        self.n_poi = len(x)
        self.attributes = torch.zeros(self.n_poi + 1, 4, dtype=torch.long)      # hàng = POI id; cột = POI, category, lat, lon
        self.attributes[1:] = x[:, [0, 1, 3, 4]]
        self.attributes = self.attributes.to(device)
        self.adj_g = Adj(g_g.edge_index.to(device), self.n_poi)
        self.g_d = load(self.root / 'global_dist_data.pkl')
        # G_d và G_st có cùng tập cạnh (các cặp POI từng có di chuyển), chỉ khác khoảng cách ghi ở nút
        self.adj_d = Adj(self.g_d.edge_index.to(device), self.n_poi)
        self.checkins = pd.read_csv(self.root / 'checkin_train.csv')
        self._user_graphs()
        self.sizes = dict(poi=self.n_poi, user=self.n_user, cat=int(x[:, 1].max()), lat=int(x[:, 3].max()) + 1,
                          lon=int(x[:, 4].max()) + 1, user_nodes=int(self.node_count.max()))

    def _trajectories(self, split):
        return [torch.from_numpy(np.asarray(t, dtype=np.int64)) for t in load(self.root / 'poi_data' / (split + '_data.pkl'))]

    def _user_graphs(self):
        """Nối mọi G_u thành mảng phẳng trên GPU; lấy đồ thị của một batch chỉ là phép tra chỉ số"""
        graphs = load(self.root / 'user_graphs.pkl')
        self.n_user = len(graphs)
        nodes, edges = zip(*(graphs[u] for u in range(1, self.n_user + 1)))
        node_count, edge_count = torch.tensor([0] + [len(n) for n in nodes]), torch.tensor([0] + [e.shape[1] for e in edges])
        self.node_user = torch.arange(self.n_user + 1).repeat_interleave(node_count)
        self.node_poi = torch.from_numpy(np.concatenate(nodes))
        d = self.device
        self.node_count, self.edge_count = node_count.to(d), edge_count.to(d)
        self.node_start, self.edge_start = (node_count.cumsum(0) - node_count).to(d), (edge_count.cumsum(0) - edge_count).to(d)
        self.node_attributes = self.attributes[self.node_poi.to(d)]
        self.edges = torch.from_numpy(np.concatenate(edges, axis=1)).to(d)

    def graphs(self, variant, alpha=None):
        """Phần đầu vào khác nhau giữa các biến thể"""
        v = config.VARIANTS[variant]
        # freq_g, freq_u: đếm lại từ check-in dùng để học
        c = self.checkins
        if v['sentiment'] and 'sentiment' in c:     # dữ liệu không có cảm xúc (Foursquare): đếm mọi check-in
            c = c[c['sentiment'] == 1]
        freq_g = np.bincount(c['poi'], minlength=self.n_poi + 1)[1:]
        key, count = np.unique(c['user'].to_numpy() * (self.n_poi + 1) + c['poi'].to_numpy(), return_counts=True)
        node = (self.node_user * (self.n_poi + 1) + self.node_poi).numpy()
        at = np.searchsorted(key, node).clip(max=len(key) - 1)
        freq_u = np.where(key[at] == node, count[at], 0)

        k = config.HYPER['neighbors']
        n_ids, n_dis = torch.zeros(self.n_poi + 1, k, dtype=torch.long), torch.zeros(self.n_poi + 1, k)
        if v['distance'] == 'euclid':
            x = self.g_d.x
            near = load(self.root / 'poi_data' / 'poi_neighbor_{}.pkl'.format(k))
            table = torch.from_numpy(np.stack([near[p] for p in range(1, self.n_poi + 1)]))
            dis = table[:, :, 1]
            n_ids[1:], n_dis[1:] = table[:, :, 0].long(), ((dis - dis.min()) / (dis.max() - dis.min())).float()
        else:
            saved = load(self.st_root / 'f_st.pkl')
            x = build_st_graph.build(saved['pairs'], alpha, self.n_poi, k)[0].x
            n_ids[1:], n_dis[1:] = x[:, 0::2].long(), x[:, 1::2]        # N của ST-GUGEN = các nút kề có STdis nhỏ nhất
        d = self.device
        return SimpleNamespace(
            attributes=self.attributes, adj_g=self.adj_g, adj_d=self.adj_d,
            freq_g=torch.from_numpy(freq_g).float().log1p().to(d), freq_u=torch.from_numpy(freq_u).float().log1p().to(d),
            near_ids=x[:, 0::2].long().to(d), near_dis=x[:, 1::2].to(d), n_ids=n_ids.to(d), n_dis=n_dis.to(d))

    def users(self, user, g):
        """Ghép G_u của các user trong batch thành một đồ thị. User lặp lại chỉ tính một lần: đồ thị thứ index[i] là của user[i]"""
        user, index = user.unique(return_inverse=True)
        n, m = self.node_count[user], self.edge_count[user]
        graph = torch.arange(len(user), device=user.device)
        nodes, first = ranges(self.node_start[user], n), n.cumsum(0) - n
        edges = self.edges[:, ranges(self.edge_start[user], m)] + first.repeat_interleave(m)
        batch = graph.repeat_interleave(n)
        return SimpleNamespace(attributes=self.node_attributes[nodes], freq=g.freq_u[nodes], adj=Adj(edges, len(nodes)),
                               batch=batch, position=torch.arange(len(nodes), device=user.device) - first[batch], index=index, n=len(user))

    def batches(self, trajectories, batch_size, generator=None):
        """x = quỹ đạo bỏ check-in cuối, y = POI kế tiếp ở từng bước (0 = đệm)"""
        n = len(trajectories)
        order = torch.randperm(n, generator=generator).tolist() if generator is not None else range(n)
        for i in range(0, n, batch_size):
            part = [trajectories[j] for j in order[i:i + batch_size]]
            x = pad_sequence([t[:-1] for t in part], batch_first=True)
            y = pad_sequence([t[1:, 1] for t in part], batch_first=True)
            yield x.to(self.device), y.to(self.device)
