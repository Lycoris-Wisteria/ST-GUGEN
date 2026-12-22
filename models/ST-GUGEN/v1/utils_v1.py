"""v1: utils dùng chung cho v1.1, v1.2, v1.3.
"""
import re
import os
import glob
import torch
import pickle
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.utils.data as data


class MinMaxNormalization(object):
    def __init__(self, min_=None, max_=None):
        self.min = min_
        self.max = max_
        pass

    def fit(self, X):
        if self.min is None:
            self._min = X.min()
            self._max = X.max()
        else:
            self._min = self.min
            self._max = self.max
        print("min:", self._min, "max: ", self._max)

    def transform(self, X):
        X = 1. * (X - self._min) / (self._max - self._min)
        X = X * 2. - 1.
        return X

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X):
        X = (X + 1.) / 2.
        X = 1. * X * (self._max - self._min) + self._min
        return X


# Cache để không đọc lại CSV ở mỗi dataset: {(checkin_path, s_value): (freq_u, freq_g)}
_FREQ_CACHE = {}


# Hàm đếm số lượt check-in để làm freq_u và freq_g, chỉ dùng check-in TẬP TRAIN
# s_value = 1: chỉ đếm lượt sentiment = 1 (v1.x); s_value = None: đếm TẤT CẢ lượt (mốc v0' để so sánh công bằng)
def count_freq(checkin_df, user_col='user', poi_col='poi', s_col='sentiment', s_value=1):
    # Giữ lại các hàng có sentiment = s_value, các lượt còn lại bị loại. s_value = None thì giữ tất cả
    sel = checkin_df if s_value is None else checkin_df[checkin_df[s_col] == s_value]
    # Gom nhóm theo cặp user-poi và đếm số lượng
    freq_u = {(int(u), int(p)): int(c) for (u, p), c in sel.groupby([user_col, poi_col]).size().items()}   # {(user, poi): số lượt}
    # Gom nhóm theo poi và đếm số lượng
    freq_g = {int(p): int(c) for p, c in sel.groupby(poi_col).size().items()}                              # {poi: số lượt}
    # In ra tổng số check-in được đếm, số cặp (user, POI) và số POI có ít nhất một lượt
    print('freq (s = {}): {} check-in, {} cặp (user, POI), {} POI'.format(
        'tất cả' if s_value is None else s_value, len(sel), len(freq_u), len(freq_g)))
    return freq_u, freq_g


# Hàm đọc CSV rồi đếm freq, kết quả được lưu cache để dùng lại cho train/val/test
def load_freq(checkin_path, s_value=1):
    key = (checkin_path, s_value)
    if key not in _FREQ_CACHE:
        _FREQ_CACHE[key] = count_freq(pd.read_csv(checkin_path), s_value=s_value)
    return _FREQ_CACHE[key]


# Hàm ghi số lượt (freq_g) của từng POI vào cột 2 của đồ thị toàn cục, sau khi count_freq đã đếm xong
# Gọi ở script train với v1.1 và v1.3 (v1.2 không cần vì GlobalGraphNet gốc bỏ qua cột 2)
def fill_global_freq(x, freq_g):
    # Cột 0 của x là POI id
    ids = x[:, 0].long().tolist()
    # POI không có lượt nào thì freq = 0, không bị bỏ
    vals = [freq_g.get(p, 0) for p in ids]
    x[:, 2] = torch.tensor(vals, dtype=x.dtype)
    # In ra số POI có freq > 0
    print('[freq_g] POI có freq > 0: {}/{}'.format(sum(v > 0 for v in vals), len(vals)))
    return x


class PoiDataset(data.Dataset):
    # data_name và root cho phép đổi bộ dữ liệu; mặc định đọc từ ./processed/<data_name>/
    def __init__(self, data_name, data_type='train', root='./processed', checkin_path=None, s_value=1):
        self.data_name = data_name
        self.max_graph_node = 0
        self.max_graph_edges = 0
        self.max_graph_weight_len = 0
        self.s_value = s_value
        poi_data_path = '{}/{}/poi_data/'.format(root, data_name)
        self.user_graph_path = '{}/{}/users'.format(root, data_name)
        if not os.path.isdir(self.user_graph_path):
            raise FileNotFoundError('Không thấy thư mục đồ thị user: ' + self.user_graph_path)
        with open(poi_data_path + '{}_data.pkl'.format(data_type), 'rb') as f:
            self.user_poi_data = pickle.load(f)
        self.poi_data = []
        self.past_data = []
        self.trajectory_len = []
        self.convert_tensor()
        self.user_graph_dict = {}
        self.user_graph_weight_dict = {}
        self.load_user_graph()
        # Tự đếm freq theo s_value và ghi freq_u vào cột 2 của đồ thị user (gọi trước pad_graph để không đụng node đệm)
        self.freq_u, self.freq_g = {}, {}
        if checkin_path is not None:
            self.freq_u, self.freq_g = load_freq(checkin_path, s_value)
            self.fill_user_freq()
        self.pad_graph()
        self.data_len = len(self.poi_data)


    def __getitem__(self, index):
        x = self.poi_data[index][:-1]
        y = self.poi_data[index][1:][:, 1]
        graph = self.user_graph_dict[int(x[0][0])]
        weight = self.user_graph_weight_dict[int(x[0][0])]
        return x, y, self.trajectory_len[index], graph.x, graph.edge_index, weight

    def __len__(self):
        return self.data_len

    def convert_tensor(self):
        '''
        for line in self.user_poi_data:
            t_vec = self.timestamp2vec(line[:, -1])
            line = np.hstack((line[:, :-1], t_vec))
            self.poi_data.append(torch.Tensor(line))
            self.trajectory_len.append(len(line) - 1)
        '''
        for line in zip(self.user_poi_data):
            poi = torch.Tensor(line)[0]
            self.poi_data.append(poi)
            self.trajectory_len.append(poi.shape[0] - 1)

    # Hàm ghi số lượt (freq_u) của từng user tại từng POI vào cột 2 của đồ thị user, kèm kiểm tra độ phủ
    def fill_user_freq(self):
        # total: tổng số node, hit: số node có freq > 0, same: số node trùng với cột 2 gốc trong pkl
        total, hit, same = 0, 0, 0
        for user, graph in self.user_graph_dict.items():
            # Cột 0 của x là POI id
            pois = graph.x[:, 0].long().tolist()
            # Tra freq_u theo cặp (user, POI), không có thì freq = 0
            new = torch.tensor([self.freq_u.get((user, p), 0) for p in pois], dtype=graph.x.dtype)
            total += len(pois)
            hit += int((new > 0).sum())
            same += int((new == graph.x[:, 2]).sum())   # so với cột 2 gốc trong pkl
            graph.x[:, 2] = new
        print('[freq_u] node có freq > 0: {}/{}'.format(hit, total))
        # Chế độ đếm tất cả: kiểm tra cách đếm có trùng cột 2 gốc không
        if self.s_value is None:
            print('[freq_u] khớp cột 2 gốc: {:.2f}%'.format(100. * same / max(total, 1)))
        # Toàn bộ freq bằng 0 nghĩa là id user/POI trong CSV không khớp với pkl
        if total > 0 and hit == 0:
            raise ValueError('freq_u toàn 0: id user/POI trong CSV không khớp với pkl')

    def pad_graph(self):
        for key in self.user_graph_dict.keys():
            #  padding nodes
            nodes = self.user_graph_dict[key].x.shape[0]
            pad = nn.ZeroPad2d(padding=(0, 0, 0, self.max_graph_node - nodes))
            self.user_graph_dict[key].x = pad(self.user_graph_dict[key].x)
            # padding edges
            edges = self.user_graph_dict[key].edge_index.shape[1]
            pad = nn.ZeroPad2d(padding=(0, self.max_graph_edges - edges, 0, 0))
            self.user_graph_dict[key].edge_index = pad(self.user_graph_dict[key].edge_index)
            #  padding weight
            weight_len = self.user_graph_weight_dict[key].shape[0]
            pad = nn.ZeroPad2d(padding=(0, 0, 0, self.max_graph_edges - weight_len))
            self.user_graph_weight_dict[key] = pad(self.user_graph_weight_dict[key])

    def load_user_graph(self):
        users_graphs = glob.glob(self.user_graph_path + '/*graph_data.pkl')
        for graph_file in users_graphs:
            user = int(os.path.basename(graph_file).split('_user')[0])
            with open(graph_file, "rb") as f:
                self.user_graph_dict[user] = pickle.load(f)
                if self.user_graph_dict[user].x.shape[0] > self.max_graph_node:
                    self.max_graph_node = self.user_graph_dict[user].x.shape[0]
                if self.user_graph_dict[user].edge_index.shape[1] > self.max_graph_edges:
                    self.max_graph_edges = self.user_graph_dict[user].edge_index.shape[1]
            weight_file = graph_file.replace('graph_data', 'graph_weight_data')
            with open(weight_file, "rb") as f:
                self.user_graph_weight_dict[user] = pickle.load(f)
        # print(self.max_graph_node)

    def timestamp2vec(self, days):
        ret = []
        for day in days:
            vec = []
            day = int(day)
            if day == 0:
                day = 7
            for i in range(7 - day):
                vec.append(0)
            vec.append(1)
            for i in range(day - 1):
                vec.append(0)
            ret.append(vec)
        return np.asarray(ret)

# Bổ sung hàm collate_fn để DataLoader có thể ghép các batch dữ liệu lại với nhau
def collate_fn(batch):
    xs, ys, lens, gx, ge, gw = zip(*batch)
    # Các chuỗi khác độ dài không ghép được thành tensor, nên phải đệm về độ dài lớn nhất
    lengths = torch.as_tensor(lens, dtype=torch.long)  # độ dài thật, dùng để bỏ qua vị trí đệm khi tính loss
    B, Lmax, nf = len(batch), int(lengths.max()), xs[0].shape[1]
    x = torch.zeros(B, Lmax, nf)
    y = torch.zeros(B, Lmax, dtype=torch.long)  # hàm loss cần nhãn kiểu số nguyên
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        n = xi.shape[0]
        x[i, :n] = xi
        y[i, :n] = yi.long()
    # Đồ thị user đã được đệm sẵn trong PoiDataset nên chỉ cần stack
    return x, y, lengths, torch.stack(gx), torch.stack(ge), torch.stack(gw)


if __name__ == '__main__':
    dataset = PoiDataset('Yelp', 'test')
    # Để bật tự lọc s = 1: PoiDataset('Yelp', 'test', checkin_path='./processed/Yelp/checkin_train.csv')
    # GUGEN gốc dùng lambda x: x (trả về danh sách mẫu chưa ghép); ở đây dùng collate_fn để đệm chuỗi và ghép thành tensor
    train_loader = data.DataLoader(dataset=dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    for _, batch_data in enumerate(train_loader, 1):
        print(1)
        break