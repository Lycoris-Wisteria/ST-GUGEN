"""G_u: mỗi user một đồ thị có hướng từ các quỹ đạo TRAIN của user đó, dùng cho cả GUGEN và ST-GUGEN.

users/<user>_user_graph_data.pkl
    x         : [POI id, category id, freq_u, mã lat, mã lon], mỗi hàng là một POI user đã đến; freq_u = số lần user đến POI đó.
    edge_index: chỉ số HÀNG trong x (không phải POI id), p -> q nếu user từng đi p -> q.
users/<user>_user_graph_weight_data.pkl
    [thứ tự cạnh, số lần di chuyển]
user_graphs.pkl
    Mọi G_u gộp vào một file cho ST-GUGEN v2, đọc nhanh hơn hàng nghìn file nhỏ: {user: (POI id của các nút, edge_index)}
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch_geometric.data import Data

from common import save


def build(user_pois, src, dst, features):
    """user_pois: POI của mọi check-in train; src, dst: các lần di chuyển; features: (P, 5) giống G_g.x"""
    nodes, freq = np.unique(user_pois, return_counts=True)
    x = features[nodes - 1].copy()
    x[:, 2] = freq
    edges, n = np.unique(np.stack([src, dst]), axis=1, return_counts=True)
    index = np.searchsorted(nodes, edges)
    weight = np.column_stack([np.arange(len(n)), n]).astype(np.float32)
    return Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(index.astype(np.int64))), torch.from_numpy(weight)


def run(ctx):
    pois = ctx.pois
    features = np.column_stack([pois['poi'], pois['cat'], np.zeros(len(pois)), pois['lat_code'], pois['lon_code']]).astype(np.float32)
    visits = {u: g.to_numpy() for u, g in ctx.train.groupby('user')['poi']}
    moves = {u: g[['src', 'dst']].to_numpy() for u, g in ctx.trans.groupby('user')}
    none = np.empty((0, 2), dtype=np.int64)
    folder = ctx.out / 'users'
    folder.mkdir(parents=True, exist_ok=True)

    def one(user):
        m = moves.get(user, none)
        graph, weight = build(visits[user], m[:, 0], m[:, 1], features)
        save(graph, folder / '{}_user_graph_data.pkl'.format(user))
        save(weight, folder / '{}_user_graph_weight_data.pkl'.format(user))
        return graph.x[:, 0].long().numpy(), graph.edge_index.numpy()

    with ThreadPoolExecutor(16) as pool:
        graphs = dict(zip(visits, pool.map(one, visits)))
        # Đọc lại một lượt song song: phần mềm diệt virus trên Windows quét file ở lần đọc đầu tiên. Nếu để trainer
        # đọc tuần tự hàng chục nghìn file chưa quét thì lần train đầu mất tới 9 phút chỉ để nạp dữ liệu.
        list(pool.map(lambda p: len(p.read_bytes()), folder.glob('*.pkl')))
    save(graphs, ctx.out / 'user_graphs.pkl')
    sizes = np.array([(len(nodes), edges.shape[1]) for nodes, edges in graphs.values()])
    print('[G_u] {} đồ thị user; số nút trung bình {:.1f}, lớn nhất {}; số cạnh lớn nhất {}'.format(
        len(sizes), sizes[:, 0].mean(), sizes[:, 0].max(), sizes[:, 1].max()))
