"""G_st và tập hàng xóm N của ST-GUGEN, thay cho G_d.

Với mỗi cặp POI (i, j) có ít nhất một lần di chuyển trong TRAIN (bỏ hướng):
    dis_ij = Haversine(i, j)                             khoảng cách địa lý (km)
    int_ij = min |t_i - t_j| trên mọi lần di chuyển      thời gian di chuyển ước lượng (giây)
    STdis  = (1 - alpha) * dis* + alpha * int*           * là chuẩn hóa min-max về [0, 1]
x của nút  : [id_1, STdis_1, ..., id_20, STdis_20], 20 nút kề có STdis nhỏ nhất, thiếu thì đệm 0.
N          : chính là các POI trong x (train_model_v1*.py đọc N từ các cột chẵn của x).

(dis*, int*) không phụ thuộc alpha nên được lưu ở f_st.pkl. Đổi alpha chỉ mất vài giây:
    python Graph/build_st_graph.py --data_name Yelp-PA --alpha 0.3
"""
import argparse

import numpy as np
import pandas as pd

from build_distance_graph import both_ways
from common import OUT_ROOT, load, min_max, print_degree, save

EARTH_KM = 6371.0088


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def pair_table(pois, trans):
    """F_st: một dòng cho mỗi cặp i < j, gồm dis (km), int (giây) và bản chuẩn hóa dis_n, int_n"""
    ij = np.sort(trans[['src', 'dst']].to_numpy(), axis=1)
    f = pd.DataFrame({'i': ij[:, 0], 'j': ij[:, 1], 'int': trans['dt']}).groupby(['i', 'j'], as_index=False)['int'].min()
    lat, lon = pois['lat'].to_numpy(), pois['lon'].to_numpy()
    f['dis'] = haversine(lat[f['i'] - 1], lon[f['i'] - 1], lat[f['j'] - 1], lon[f['j'] - 1])
    f['dis_n'], f['int_n'] = min_max(f['dis']), min_max(f['int'])
    return f


def st_dis(f, alpha):
    return ((1 - alpha) * f['dis_n'] + alpha * f['int_n']).to_numpy()


def build(f, alpha, n_poi, k):
    return both_ways(f['i'].to_numpy(), f['j'].to_numpy(), st_dis(f, alpha), n_poi, k)


def write(out_st, f, alpha, n_poi, k):
    if not 0 <= alpha <= 1:
        raise ValueError('alpha phải thuộc [0, 1]')
    graph, weight = build(f, alpha, n_poi, k)
    graph.alpha = alpha     # ghi kèm để biết file đang ứng với alpha nào
    save(graph, out_st / 'global_dist_data.pkl')
    save(weight, out_st / 'global_dist_weight_data.pkl')
    print('[G_st] alpha = {}: {} nút, {} cạnh (đã tính cả hai chiều)'.format(alpha, graph.num_nodes, graph.num_edges))
    print_degree(graph)


def run(ctx, alpha):
    f = pair_table(ctx.pois, ctx.trans)
    save({'pairs': f, 'n_poi': ctx.n_poi, 'k': ctx.k}, ctx.out_st / 'f_st.pkl')
    print('[F_st] phân vị 5/25/50/75/95/100% của dis (km), int (giờ), dis*, int*:')
    q = f.assign(int=f['int'] / 3600)[['dis', 'int', 'dis_n', 'int_n']].quantile([.05, .25, .5, .75, .95, 1])
    print(q.T.to_string(float_format='{:.4f}'.format))
    speed = f['dis'] / (f['int'] / 3600).clip(lower=1 / 3600)
    print('  {:.1f}% cặp có vận tốc suy ra > 200 km/h (thời gian không phản ánh di chuyển thật)'.format(100 * (speed > 200).mean()))
    write(ctx.out_st, f, alpha, ctx.n_poi, ctx.k)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Dựng lại G_st với alpha khác từ f_st.pkl (cần chạy build_all.py trước một lần)')
    p.add_argument('--data_name', required=True)
    p.add_argument('--alpha', type=float, required=True, help='0 = chỉ khoảng cách, 1 = chỉ thời gian')
    a = p.parse_args()
    folder = OUT_ROOT / (a.data_name + '_ST')
    saved = load(folder / 'f_st.pkl')
    write(folder, saved['pairs'], a.alpha, saved['n_poi'], saved['k'])
