"""G_d và tập hàng xóm N của GUGEN, theo khoảng cách Euclid trên (lon, lat) như công thức (1) của paper GUGEN.

G_d (vô hướng): cạnh nối hai POI có ít nhất một lần di chuyển trong TRAIN, theo chiều nào cũng được.
    x     : [id_1, dis_1, ..., id_20, dis_20], 20 nút kề gần nhất, gần -> xa, thiếu thì đệm 0; dis chuẩn hóa min-max về [0, 1].
    weight: dis của từng cạnh.
N : 20 POI gần nhất trong TOÀN BỘ POI, trừ chính nó -> poi_neighbor_20.pkl = {POI id: mảng (20, 2) gồm (POI id, khoảng cách)}.
"""
import numpy as np
import torch
from torch_geometric.data import Data

from common import edge_index, min_max, print_degree, save, top_k_table


def undirected_pairs(trans):
    """Các cặp POI (i < j) có ít nhất một lần di chuyển, bỏ hướng"""
    pairs = np.unique(np.sort(trans[['src', 'dst']].to_numpy(), axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


def both_ways(i, j, dis, n_poi, k):
    """Cặp vô hướng kèm khoảng cách -> (đồ thị PyG, trọng số cạnh)"""
    src, dst, dis = np.r_[i, j], np.r_[j, i], np.r_[dis, dis]
    graph = Data(x=top_k_table(src, dst, dis, n_poi, k), edge_index=edge_index(src, dst))
    return graph, torch.from_numpy(dis.astype(np.float32))


def build(pois, trans, k):
    i, j = undirected_pairs(trans)
    xy = pois[['lon', 'lat']].to_numpy()
    dis = np.linalg.norm(xy[i - 1] - xy[j - 1], axis=1)
    return both_ways(i, j, min_max(dis), len(pois), k)


def nearest(pois, k, chunk=512):
    """k POI gần nhất theo Euclid (so đủ mọi cặp). Bằng nhau thì xếp theo POI id"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    xy = torch.tensor(pois[['lon', 'lat']].to_numpy(), dtype=torch.float64, device=device)
    n, out = len(xy), {}
    for s in range(0, n, chunk):
        rows = torch.arange(s, min(s + chunk, n), device=device)
        d = ((xy[rows, None] - xy[None]) ** 2).sum(-1)
        d[torch.arange(len(rows), device=device), rows] = float('inf')
        kth = d.topk(k, largest=False).values[:, -1:]
        r, c = (d <= kth).nonzero(as_tuple=True)        # có thể nhiều hơn k nếu trùng khoảng cách ở vị trí thứ k
        v = d[r, c].sqrt().cpu().numpy()
        r, c = r.cpu().numpy(), c.cpu().numpy()
        order = np.lexsort((c, v, r))
        r, c, v = r[order], c[order], v[order]
        start = np.searchsorted(r, np.arange(len(rows)))
        for a, b in enumerate(start):
            out[s + a + 1] = np.column_stack([c[b:b + k] + 1, v[b:b + k]])
    return out


def run(ctx):
    graph, weight = build(ctx.pois, ctx.trans, ctx.k)
    save(graph, ctx.out / 'global_dist_data.pkl')
    save(weight, ctx.out / 'global_dist_weight_data.pkl')
    save(nearest(ctx.pois, ctx.k), ctx.out / 'poi_data' / 'poi_neighbor_{}.pkl'.format(ctx.k))
    print('[G_d] {} nút, {} cạnh (đã tính cả hai chiều); đã ghi hàng xóm N theo Euclid'.format(graph.num_nodes, graph.num_edges))
    print_degree(graph)
