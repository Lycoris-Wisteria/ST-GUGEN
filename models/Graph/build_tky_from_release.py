"""Dựng processed/TKY cho GUGEN từ dữ liệu Foursquare-TKY mà tác giả GUGEN công bố.

    python Graph/build_tky_from_release.py --release "E:/GUGEN Repos"

Cần: GUGEN-main/poi_data/{train_data,test_data,poi_neighbor_30}.pkl và <release>/{global_graph_data,global_dist_data}.pkl.
Vì sao không dùng thẳng file của tác giả:
  - Đồ thị gốc (G_g, G_u) được đếm từ cả tập TEST nên bị rò rỉ dữ liệu. Ở đây dựng lại chỉ từ train.
  - Cột hàng xóm trong G_d gốc là chỉ số dòng, không phải POI id, không xếp theo khoảng cách và có 1147 cặp mỗi nút.
  - val_data gốc rỗng. Ở đây chia 20% cuối của mỗi user thành val/test (80/10/10, test lấy phần làm tròn lên).
Hạn chế: bản công bố không có tọa độ và thời gian đầy đủ (chỉ có giờ và thứ), nên KHÔNG dựng được G_st cho TKY,
và mã lat/lon chỉ là số thứ tự tùy ý do tác giả gán. Muốn có thì chạy build_all.py trên check-in TKY gốc.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import build_global_graph
import build_user_graph
from build_all import commands, write_checkins, write_trajectories
from build_distance_graph import both_ways, undirected_pairs
from common import K, PROJECT, context, load, min_max, save


def read_trajectories(folder):
    """train_data.pkl + test_data.pkl -> bảng check-in; quỹ đạo của mỗi user giữ nguyên thứ tự thời gian"""
    parts, seq = [], 0
    for split in ('train', 'test'):
        for t in load(folder / (split + '_data.pkl')):
            part = pd.DataFrame(np.asarray(t, dtype=np.int64), columns=['user', 'poi', 'cat', 'hour', 'week'])
            parts.append(part.assign(seq=seq, pos=np.arange(len(part)), split=split))
            seq += 1
    df = pd.concat(parts, ignore_index=True)
    # val = floor(phần còn lại / 2) quỹ đạo đầu của tập test gốc
    rest = df[df['split'] == 'test'].drop_duplicates('seq')
    order, n = rest.groupby('user').cumcount(), rest.groupby('user')['seq'].transform('size')
    df.loc[df['seq'].isin(rest['seq'][order < n // 2]), 'split'] = 'val'
    return df


def main():
    a = argparse.ArgumentParser(description='Dựng processed/TKY từ dữ liệu GUGEN công bố')
    a.add_argument('--release', default=str(PROJECT.parent / 'GUGEN Repos'), help='Thư mục chứa global_graph_data.pkl, global_dist_data.pkl')
    a.add_argument('--poi_data', default=str(PROJECT / 'GUGEN-main' / 'poi_data'), help='Thư mục chứa train_data.pkl, test_data.pkl')
    a.add_argument('--data_name', default='TKY')
    a = a.parse_args()
    release, poi_data = Path(a.release), Path(a.poi_data)

    old = load(release / 'global_graph_data.pkl')
    x = old.x.numpy().astype(np.int64)      # [POI, category, freq, mã lat, mã lon], hàng không xếp theo POI id
    pois = pd.DataFrame({'poi': x[:, 0], 'cat': x[:, 1], 'lat_code': x[:, 3] + 1, 'lon_code': x[:, 4] + 1}).sort_values('poi', ignore_index=True)
    ctx = context(read_trajectories(poi_data), pois, a.data_name, K)
    write_trajectories(ctx)
    write_checkins(ctx)
    build_global_graph.run(ctx)
    build_user_graph.run(ctx)

    # Khoảng cách từng cạnh lấy lại từ G_d gốc: cạnh thứ m của nút i nằm ở cột 2m + 1
    src, dst = old.edge_index.numpy()
    first = np.searchsorted(src, np.arange(len(x)))
    dis = load(release / 'global_dist_data.pkl').x.numpy()[src, 2 * (np.arange(len(src)) - first[src]) + 1]
    pair = np.sort(np.column_stack([x[src, 0], x[dst, 0]]), axis=1)
    known = pd.Series(dis).groupby([pair[:, 0], pair[:, 1]]).mean()
    i, j = undirected_pairs(ctx.trans)
    graph, weight = both_ways(i, j, min_max(known.loc[list(zip(i, j))]), ctx.n_poi, ctx.k)
    save(graph, ctx.out / 'global_dist_data.pkl')
    save(weight, ctx.out / 'global_dist_weight_data.pkl')

    near = {p: np.array([q for q in items if q[0] != p][:K], dtype=np.float64) for p, items in load(poi_data / 'poi_neighbor_30.pkl').items()}
    save(near, ctx.out / 'poi_data' / 'poi_neighbor_{}.pkl'.format(K))
    print('[G_d] {} nút, {} cạnh (đã tính cả hai chiều)'.format(graph.num_nodes, graph.num_edges))
    commands(ctx, a.data_name, st=False)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
