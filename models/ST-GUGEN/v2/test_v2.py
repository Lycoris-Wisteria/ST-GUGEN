"""Kiểm thử model ST-GUGEN v2 và folder Graph trên một bộ dữ liệu giả nhỏ, chạy bằng CPU, không đụng tới processed/ thật.
Vòng train, độ đo và các baseline: Experiments/test_experiments.py

    python "ST-GUGEN/v2/test_v2.py"             # tất cả
    python "ST-GUGEN/v2/test_v2.py" TestModel   # một nhóm
"""
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
import torch_geometric.nn as pyg

import config
import data as data_module
import layers
from model import STGUGEN, DistanceGraphNet

import build_st_graph       # data.py đã thêm folder Graph vào sys.path
import check_graphs
import common
import fake_data
from fake_data import quiet

CPU = torch.device('cpu')
SMALL = dict(d_user=8, d_poi=8, d_cat=8, d_lat=4, d_lon=4, d_hour=4, d_week=4, layers_g=2, layers_d=2, layers_u=1, channel=16,
             gru_layers=2, gru_hidden=16, tran_layers=2, tran_ffn=32, tran_heads=4, neighbors=20, d_model=32, dropout=0.5)


def setUpModule():
    global RAW, D1, D2
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    root = Path(tmp.name)
    for target, name in ((common, 'OUT_ROOT'), (check_graphs, 'OUT_ROOT'), (config, 'PROCESSED')):
        p = mock.patch.object(target, name, root / 'processed')
        p.start()
        unittest.addModuleCleanup(p.stop)
    RAW = fake_data.make_raw(root / 'raw')
    fake_data.build('Gia', root / 'raw')
    D1, D2 = data_module.StageData('Gia', 1, CPU), data_module.StageData('Gia', 2, CPU)


class TestLayers(unittest.TestCase):
    """layers.py phải cho cùng giá trị và cùng gradient với torch_geometric"""

    def same(self, ours, theirs, x, args, args_pyg):
        params = dict(ours.named_parameters())
        with torch.no_grad():
            for p in params.values():
                p.add_(torch.randn_like(p) * 0.3)
            for k, v in theirs.named_parameters():
                v.copy_(params[k].view_as(v))
        grad, out = torch.randn(len(x), 6, dtype=torch.float64), []
        for m, a in ((ours, args), (theirs, args_pyg)):
            z = x.clone().requires_grad_()
            y = m(z, *a)
            y.backward(grad)
            named = dict(m.named_parameters())
            out.append([y.detach(), z.grad] + [named[k].grad.flatten() for k in params])
        for a, b in zip(*out):
            torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-8)

    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(50, 5, dtype=torch.float64) * 2 + 3
        self.edges = torch.randint(0, 50, (2, 300)).unique(dim=1)       # có hướng, có khuyên, có nút cô lập
        self.edges = self.edges[:, (self.edges < 47).all(0)]
        self.adj = layers.Adj(self.edges, 50)

    def test_gcn(self):
        self.same(layers.GCNConv(5, 6).double(), pyg.GCNConv(5, 6).double(), self.x, (self.adj,), (self.edges,))

    def test_gat(self):
        self.same(layers.GATConv(5, 6).double(), pyg.GATConv(5, 6).double(), self.x, (self.adj,), (self.edges,))

    def test_graph_norm(self):
        x = torch.cat([self.x, self.x[:, :1]], 1)
        batch = torch.tensor([0] * 10 + [1] * 1 + [2] * 39)
        self.same(layers.GraphNorm(6).double(), pyg.GraphNorm(6).double(), x, (), ())
        self.same(layers.GraphNorm(6).double(), pyg.GraphNorm(6).double(), x, (batch, 3), (batch, 3))

    def test_distance_net_equals_dense_linear(self):
        g = D1.graphs('ST-GUGEN', 0.3)
        net = DistanceGraphNet(D1.sizes, 1, SMALL)
        dense = torch.cat([net.emb(g.near_ids), g.near_dis[..., None]], -1).flatten(1)
        expected = net.encoder(net.encoder.conv_in.lin(dense), g.adj_d)
        torch.testing.assert_close(net(g.near_ids, g.near_dis, g.adj_d), expected, rtol=1e-4, atol=1e-5)


class TestData(unittest.TestCase):
    def test_check_graphs(self):
        for name in ('Gia', 'Gia_ST', 'Gia_trainval', 'Gia_trainval_ST'):
            self.assertTrue(quiet(check_graphs.main, name), name)

    def test_checker_detects_leak(self):
        """Bộ kiểm tra phải bắt được đồ thị đếm cả test"""
        path = config.PROCESSED / 'Gia' / 'global_graph_data.pkl'
        original, g = path.read_bytes(), common.load(path)
        try:
            g.x[0, 2] += 1
            common.save(g, path)
            self.assertFalse(quiet(check_graphs.main, 'Gia'))
        finally:
            path.write_bytes(original)

    def test_stage_1_never_opens_test(self):
        opened, load = [], data_module.load
        with mock.patch.object(data_module, 'load', lambda p: opened.append(p.as_posix()) or load(p)):
            data_module.StageData('Gia', 1, CPU)
        self.assertTrue(opened)
        self.assertFalse([p for p in opened if p.endswith('test_data.pkl') or '_trainval' in p])

    def test_sizes_of_splits(self):
        n = RAW.groupby('split')['sequence_id'].nunique()
        self.assertEqual((len(D1.train), len(D1.eval)), (n['train'], n['val']))
        self.assertEqual((len(D2.train), len(D2.eval)), (n['train'] + n['val'], n['test']))

    def test_freq(self):
        """freq đếm lại từ dữ liệu thô bằng vòng lặp, cho cả hai giai đoạn"""
        user_id = {u: i + 1 for i, u in enumerate(sorted(RAW['user_id'].unique()))}
        poi_id = {p: i + 1 for i, p in enumerate(sorted(RAW['business_id'].unique()))}
        for d, splits in ((D1, ['train']), (D2, ['train', 'val'])):
            for variant, alpha, only_positive in (('GUGEN', None, False), ('GUGEN+S', None, True), ('ST-GUGEN', 0.5, True)):
                every, each = Counter(), Counter()
                for r in RAW[RAW['split'].isin(splits)].itertuples():
                    if r.sentiment == 1 or not only_positive:
                        every[poi_id[r.business_id]] += 1
                        each[user_id[r.user_id], poi_id[r.business_id]] += 1
                g = d.graphs(variant, alpha)
                self.assertEqual(g.freq_g.expm1().round().tolist(), [every[p] for p in range(1, d.n_poi + 1)])
                nodes = list(zip(d.node_user.tolist(), d.node_poi.tolist()))
                self.assertEqual(g.freq_u.expm1().round().tolist(), [each[n] for n in nodes])

    def test_st_dis(self):
        pois = pd.DataFrame({'lat': [0., 0., 0.], 'lon': [0., 1., 3.]})
        trans = pd.DataFrame({'src': [1, 2, 2, 1], 'dst': [2, 1, 3, 3], 'dt': [100., 40., 60., 90.]})
        f = build_st_graph.pair_table(pois, trans)
        self.assertEqual(f[['i', 'j', 'int']].values.tolist(), [[1, 2, 40], [1, 3, 90], [2, 3, 60]])        # min theo cả hai chiều
        np.testing.assert_allclose(f['dis'], np.array([1, 3, 2]) * 111.195, rtol=1e-4)
        np.testing.assert_allclose(build_st_graph.st_dis(f, 0), [0, 1, 0.5], atol=1e-9)
        np.testing.assert_allclose(build_st_graph.st_dis(f, 1), [0, 1, 0.4], atol=1e-9)
        np.testing.assert_allclose(build_st_graph.st_dis(f, 0.25), [0, 1, 0.475], atol=1e-9)

    def test_neighbors(self):
        """N của GUGEN = 20 POI gần nhất trong mọi POI; N của ST-GUGEN = các nút kề có STdis nhỏ nhất"""
        pairs = common.load(config.PROCESSED / 'Gia_ST' / 'f_st.pkl')['pairs']
        pois = RAW.drop_duplicates('business_id').sort_values('business_id')
        xy = pois[['longitude', 'latitude']].to_numpy()
        g, s = D1.graphs('GUGEN'), D1.graphs('ST-GUGEN', 0.7)
        value = 0.3 * pairs['dis_n'] + 0.7 * pairs['int_n']
        for p in range(1, D1.n_poi + 1):
            d = np.linalg.norm(xy - xy[p - 1], axis=1)
            d[p - 1] = np.inf
            self.assertEqual(g.n_ids[p].tolist(), (np.argsort(d, kind='stable')[:20] + 1).tolist())
            near = sorted([(v, j) for i, j, v in zip(pairs['i'], pairs['j'], value) if i == p] + [(v, i) for i, j, v in zip(pairs['i'], pairs['j'], value) if j == p])[:20]
            self.assertEqual(s.n_ids[p].tolist(), [j for _, j in near] + [0] * (20 - len(near)))
            np.testing.assert_allclose(s.n_dis[p], [v for v, _ in near] + [0] * (20 - len(near)), atol=1e-6)
        self.assertEqual(g.n_ids[0].sum() + s.n_ids[0].sum(), 0)

    def test_user_batch(self):
        """Ghép đồ thị theo batch phải ra đúng đồ thị đã lưu của từng user, kể cả khi user lặp lại"""
        g, users = D1.graphs('GUGEN'), [5, 1, 5, 30]
        b = D1.users(torch.tensor(users), g)
        for i, u in enumerate(users):
            saved = common.load(config.PROCESSED / 'Gia' / 'users' / '{}_user_graph_data.pkl'.format(u))
            mine = b.batch == b.index[i]        # user lặp lại chỉ được ghép một lần
            self.assertEqual(b.attributes[mine].tolist(), saved.x[:, [0, 1, 3, 4]].long().tolist())
            self.assertEqual(b.freq[mine].expm1().round().tolist(), saved.x[:, 2].tolist())
            self.assertEqual(b.position[mine].tolist(), list(range(saved.num_nodes)))
            first = mine.nonzero()[0, 0]
            edge = mine[b.adj.dst] & (b.adj.src != b.adj.dst)
            self.assertEqual(set(zip((b.adj.src[edge] - first).tolist(), (b.adj.dst[edge] - first).tolist())), set(zip(*saved.edge_index.tolist())))


class TestModel(unittest.TestCase):
    def setUp(self):
        self.g = D1.graphs('ST-GUGEN', 0.5)
        torch.manual_seed(1)
        self.model = STGUGEN(D1.sizes, SMALL).eval()
        self.x, self.y = next(D1.batches(D1.train, 8))

    def score(self, x, g=None):
        g = g or self.g
        with torch.no_grad():
            real = x[:, :, 1] > 0
            out = torch.zeros(*x.shape[:2], D1.n_poi + 1)
            out[real] = self.model(x, real, D1.users(x[:, 0, 0], g), g)
            return out

    def test_batch_independent_and_padding(self):
        """Kết quả của một quỹ đạo không phụ thuộc quỹ đạo khác trong batch hay số ô đệm"""
        full = self.score(self.x)
        for i in range(len(self.x)):
            n = int((self.x[i, :, 1] > 0).sum())
            torch.testing.assert_close(self.score(self.x[i:i + 1, :n])[0], full[i, :n], rtol=1e-3, atol=1e-4)

    def test_causal(self):
        i = int((self.x[:, :, 1] > 0).sum(1).argmax())
        n = int((self.x[i, :, 1] > 0).sum())
        self.assertGreater(n, 2)
        changed = self.x.clone()
        changed[i, n - 1, 1] = changed[i, n - 1, 1] % D1.n_poi + 1
        a, b = self.score(self.x)[i], self.score(changed)[i]
        torch.testing.assert_close(a[:n - 1], b[:n - 1], rtol=1e-4, atol=1e-5)
        self.assertGreater((a[n - 1] - b[n - 1]).abs().max(), 1e-3)

    def test_every_input_matters(self):
        """freq, alpha và biến thể đều phải đổi được đầu ra (GUGEN gốc bỏ quên freq)"""
        base = self.score(self.x)
        for name, g in (('GUGEN', D1.graphs('GUGEN')), ('GUGEN+S', D1.graphs('GUGEN+S')), ('alpha', D1.graphs('ST-GUGEN', 0.9))):
            self.assertGreater((self.score(self.x, g) - base).abs().max(), 1e-4, name)
        a, b = self.score(self.x, D1.graphs('GUGEN')), self.score(self.x, D1.graphs('GUGEN+S'))
        self.assertGreater((a - b).abs().max(), 1e-4)

    def test_every_parameter_learns(self):
        model = self.model.train()
        select = self.y > 0
        torch.nn.functional.cross_entropy(model(self.x, select, D1.users(self.x[:, 0, 0], self.g), self.g), self.y[select]).backward()
        dead = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
        self.assertEqual(dead, [])


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    unittest.main()
