"""Dataset và collate cho GUGEN. Đọc ./processed/<data_name>/ do các file trong folder Graph tạo ra (xem Graph/README.md).

[Sửa] so với bản gốc (./bản gốc trước khi sửa/utils.py):
  - Bỏ import build_trajectory_map: repo gốc không có file này nên code dừng ngay khi import.
  - Chạy được với mọi data_name, bản gốc chỉ nhận NYC và TKY.
  - Lấy user id bằng os.path.basename: regex 'users/(.*?)_user' của bản gốc không khớp đường dẫn '\\' trên Windows.
  - train/val/test dùng chung một lần đọc đồ thị user (load_user_graphs) thay vì mỗi tập đọc lại toàn bộ.
  - Bỏ các hàm không dùng (MinMaxNormalization, timestamp2vec).
"""
import os
import glob
import torch
import pickle
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import torch.utils.data as data
from torch.nn.functional import pad


def load_pickle(path):
    if not os.path.isfile(path):
        raise FileNotFoundError('Không thấy {}. Hãy tạo dữ liệu bằng folder Graph trước (xem Graph/README.md)'.format(path))
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_user_graphs(root, data_name):
    """Đọc và đệm mọi đồ thị user về cùng số node, số cạnh. Trả về ({user: (x, edge_index, weight)}, node_len)"""
    def read(path):
        graph = load_pickle(path)
        weight = load_pickle(path.replace('graph_data', 'graph_weight_data'))
        return int(os.path.basename(path).split('_user')[0]), (graph.x, graph.edge_index, weight)

    # Hàng chục nghìn file nhỏ: đọc song song nhanh hơn nhiều khi Windows phải quét file mới
    with ThreadPoolExecutor(16) as pool:
        graphs = dict(pool.map(read, glob.glob(os.path.join(root, data_name, 'users', '*_user_graph_data.pkl'))))
    if not graphs:
        raise FileNotFoundError('Không có đồ thị user nào trong ' + os.path.join(root, data_name, 'users'))
    nodes = max(x.shape[0] for x, _, _ in graphs.values())
    edges = max(e.shape[1] for _, e, _ in graphs.values())
    # Cạnh đệm là (0, 0): GCNConv và GATConv tự thay khuyên của mỗi node bằng đúng một khuyên nên cạnh đệm không đổi kết quả
    padded = {user: (pad(x, (0, 0, 0, nodes - x.shape[0])),
                     pad(e, (0, edges - e.shape[1])),
                     pad(w, (0, 0, 0, edges - w.shape[0]))) for user, (x, e, w) in graphs.items()}
    return padded, nodes


class PoiDataset(data.Dataset):
    """Mỗi phần tử là một quỹ đạo: x = các check-in trừ cái cuối, y = POI của check-in kế tiếp ở từng bước"""

    def __init__(self, data_name, data_type, user_graphs, root='./processed'):
        path = os.path.join(root, data_name, 'poi_data', '{}_data.pkl'.format(data_type))
        self.poi_data = [torch.from_numpy(np.asarray(line, dtype=np.int64)) for line in load_pickle(path)]
        self.user_graphs = user_graphs

    def __getitem__(self, index):
        line = self.poi_data[index]
        return (line[:-1], line[1:, 1]) + self.user_graphs[int(line[0, 0])]

    def __len__(self):
        return len(self.poi_data)


def collate_fn(batch):
    """Đệm 0 cho các quỹ đạo ngắn hơn. Trả về x (B, L, 5), y (B, L), độ dài thật, đồ thị user đã xếp chồng"""
    xs, ys, gx, ge, gw = zip(*batch)
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    y = torch.nn.utils.rnn.pad_sequence(ys, batch_first=True)
    return x, y, torch.tensor([len(i) for i in ys]), torch.stack(gx), torch.stack(ge), torch.stack(gw)
