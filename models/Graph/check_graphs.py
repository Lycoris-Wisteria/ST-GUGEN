"""Kiểm tra processed/<data_name>/: đúng định dạng trainer cần và không rò rỉ dữ liệu val/test.

    python Graph/check_graphs.py --data_name Yelp-PA
    python Graph/check_graphs.py --data_name Yelp-PA_ST

Mọi thứ được đếm lại từ poi_data/train_data.pkl bằng vòng lặp đơn giản, không dùng lại code của các file build_*.py.
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import OUT_ROOT, load


def main(name):
    root = OUT_ROOT / name
    data = {s: load(root / 'poi_data' / (s + '_data.pkl')) for s in ('train', 'val', 'test')}
    g_g, g_d = load(root / 'global_graph_data.pkl'), load(root / 'global_dist_data.pkl')
    w_g, w_d = load(root / 'global_graph_weight_data.pkl'), load(root / 'global_dist_weight_data.pkl')
    n = g_g.num_nodes
    failed = []

    def check(label, ok):
        print('  {}  {}'.format('ĐẠT ' if ok else 'LỖI ', label))
        if not ok:
            failed.append(label)

    # Đếm lại từ quỹ đạo train
    visits, moves, u_visits, u_moves = Counter(), Counter(), {}, {}
    for t in data['train']:
        user, pois = int(t[0, 0]), t[:, 1].tolist()
        visits.update(pois)
        u_visits.setdefault(user, Counter()).update(pois)
        step = [(p, q) for p, q in zip(pois, pois[1:]) if p != q]
        moves.update(step)
        u_moves.setdefault(user, Counter()).update(step)
    print('{}: {} POI, {} user, quỹ đạo {}'.format(name, n, len(u_visits), {s: len(d) for s, d in data.items()}))

    merged = '_trainval' in name     # val đã gộp vào train nên phải rỗng
    check('train, test có dữ liệu; val ' + ('rỗng vì đã gộp vào train' if merged else 'có dữ liệu'),
          len(data['train']) > 0 and len(data['test']) > 0 and (len(data['val']) == 0) == merged)
    check('mỗi quỹ đạo có ít nhất 2 check-in, id POI trong 1..P', all(len(t) >= 2 and 1 <= t[:, 1].min() and t[:, 1].max() <= n for d in data.values() for t in d))
    check('mọi user của val/test có trong train', all(int(t[0, 0]) in u_visits for s in ('val', 'test') for t in data[s]))

    x = g_g.x.numpy()
    check('G_g: nút i là POI id i + 1', np.array_equal(x[:, 0], np.arange(1, n + 1)))
    check('G_g: freq_g đúng bằng số check-in trong train', all(visits[i + 1] == f for i, f in enumerate(x[:, 2].tolist())))
    edges = dict(zip(zip(*(g_g.edge_index.numpy() + 1).tolist()), w_g.tolist()))
    check('G_g: cạnh và trọng số đúng bằng các lần di chuyển trong train (không rò rỉ)', edges == dict(moves))

    adj = {}
    for (p, q), d in zip(zip(*(g_d.edge_index.numpy() + 1).tolist()), w_d.tolist()):
        adj.setdefault(p, {})[q] = d
    check('đồ thị khoảng cách: cạnh = các cặp có di chuyển trong train, hai chiều cùng trọng số',
          {(p, q) for p in adj for q in adj[p]} == set(moves) | {(q, p) for p, q in moves} and all(adj[q][p] == d for p in adj for q, d in adj[p].items()))
    ids, dis = g_d.x[:, 0::2].numpy().astype(int), g_d.x[:, 1::2].numpy()
    k = ids.shape[1]
    check('đồ thị khoảng cách: x là k nút kề gần nhất, xếp gần -> xa rồi theo POI id, đệm 0',
          all([q for q in row if q] == [q for _, q in sorted((d, q) for q, d in adj.get(i + 1, {}).items())[:k]] for i, row in enumerate(ids.tolist())))
    check('đồ thị khoảng cách: giá trị thuộc [0, 1]', 0 <= dis.min() and dis.max() <= 1)

    near = root / 'poi_data' / 'poi_neighbor_{}.pkl'.format(k)
    near = load(near)
    check('N (GUGEN): đủ {} hàng xóm cho mọi POI, không chứa chính nó, gần -> xa'.format(k),
          len(near) == n and all(len(v) == k and p not in v[:, 0] and (np.diff(v[:, 1]) >= 0).all() for p, v in near.items()))

    ok_nodes = ok_edges = ok_static = True
    def read(user):
        return [load(root / 'users' / '{}_user_graph_{}.pkl'.format(user, part)) for part in ('data', 'weight_data')]

    with ThreadPoolExecutor(16) as pool:
        user_graphs = list(pool.map(read, u_visits))
    for (user, count), (g, w) in zip(u_visits.items(), user_graphs):
        ux = g.x.numpy()
        poi = ux[:, 0].astype(int)
        ok_nodes &= dict(zip(poi.tolist(), ux[:, 2].tolist())) == dict(count)
        ok_edges &= dict(zip(zip(*poi[g.edge_index.numpy()].tolist()), w[:, 1].tolist())) == dict(u_moves[user])
        ok_static &= np.array_equal(ux[:, [1, 3, 4]], x[poi - 1][:, [1, 3, 4]])
    check('G_u: nút và freq_u đúng bằng check-in train của từng user (không rò rỉ)', ok_nodes)
    check('G_u: cạnh đúng bằng các lần di chuyển train của từng user', ok_edges)
    check('G_u: category, mã lat, mã lon trùng với G_g', ok_static)
    check('users/ không thừa đồ thị', len(list((root / 'users').glob('*_user_graph_data.pkl'))) == len(u_visits))
    print('KẾT LUẬN:', 'có {} mục LỖI'.format(len(failed)) if failed else 'mọi mục đều đạt')
    return not failed


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description='Kiểm tra đồ thị đã dựng')
    p.add_argument('--data_name', required=True)
    sys.exit(0 if main(p.parse_args().data_name) else 1)
