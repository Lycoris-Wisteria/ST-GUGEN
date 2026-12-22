"""G_g: đồ thị toàn cục có hướng, dùng cho cả GUGEN và ST-GUGEN.

Nút   : mọi POI, nút i là POI id i + 1.
Cạnh  : p -> q nếu trong tập TRAIN có ít nhất một lần di chuyển p -> q (của bất kỳ user nào).
x     : [POI id, category id, freq_g, mã lat, mã lon]; freq_g = số check-in tại POI trong tập train.
weight: số lần di chuyển trên từng cạnh.

GUGEN gốc bỏ qua cột freq_g. ST-GUGEN (train_model_v1*.py) tự đếm lại cột này từ checkin_train.csv theo --s_value.
"""
import numpy as np
import torch
from torch_geometric.data import Data

from common import edge_index, save


def build(pois, train, trans):
    freq = np.bincount(train['poi'], minlength=len(pois) + 1)[1:]
    x = np.column_stack([pois['poi'], pois['cat'], freq, pois['lat_code'], pois['lon_code']]).astype(np.float32)
    edges = trans.groupby(['src', 'dst']).size().reset_index(name='n')
    graph = Data(x=torch.from_numpy(x), edge_index=edge_index(edges['src'], edges['dst']))
    return graph, torch.from_numpy(edges['n'].to_numpy(np.int64))


def run(ctx):
    graph, weight = build(ctx.pois, ctx.train, ctx.trans)
    save(graph, ctx.out / 'global_graph_data.pkl')
    save(weight, ctx.out / 'global_graph_weight_data.pkl')
    print('[G_g] {} nút, {} cạnh, {} POI chưa có check-in nào trong train'.format(
        graph.num_nodes, graph.num_edges, int((graph.x[:, 2] == 0).sum())))
