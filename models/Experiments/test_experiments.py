"""Kiểm thử giao thức chung và mọi model trên một bộ dữ liệu giả nhỏ, không đụng tới processed/ và results/ thật.

    python Experiments/test_experiments.py                # tất cả, khoảng 2 phút
    python Experiments/test_experiments.py TestAuthors    # một nhóm

TestAuthors so phần viết lại với CODE GỐC của tác giả trên cùng trọng số. Cần GPU NVIDIA (code gốc gọi .cuda()).
"""
import argparse
import hashlib
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE.parent / 'Graph')]
import common  # noqa: E402
import dataset  # noqa: E402
import fake_data  # noqa: E402
import gugen  # noqa: E402
import hgarn  # noqa: E402
import protocol  # noqa: E402
import run_experiments as R  # noqa: E402
import snpm  # noqa: E402
from fake_data import quiet  # noqa: E402

GUGEN_SMALL = dict(d_user=8, d_poi=8, d_cat=8, d_lat=4, d_lon=4, d_hour=4, d_week=4, layers_g=2, layers_d=2, layers_u=1, channel=16,
                   gru_layers=2, gru_hidden=16, tran_layers=2, tran_ffn=32, tran_heads=4, neighbors=20, d_model=32, dropout=0.5)
SNPM_SMALL = dict(kge_steps=30, clusters=6, graph_epochs=2)
ALL = tuple(R.MODELS) + ('AGRAN anchor',)       # bản anchor chỉ bật khi có trên 8.000 POI nên phải gọi riêng


def hyper(model, **change):
    if model == 'AGRAN anchor':
        h = dict(R.trainer_class('AGRAN').hyper(SimpleNamespace(n_poi=10 ** 5)), anchor_num=20)
    else:
        h = R.trainer_class(model).hyper(D1)
    small = GUGEN_SMALL if 'GUGEN' in model else SNPM_SMALL if model == 'SNPM' else {}
    return {**h, **small, **change}


def stage(model, n=1, fresh=False):
    """Dữ liệu của một model. fresh: bản riêng để sửa mà không ảnh hưởng kiểm thử khác"""
    kind = gugen if 'GUGEN' in model else dataset
    if fresh:
        return kind.Stage('Gia', n)
    if (kind, n) not in CACHE:
        CACHE[kind, n] = kind.Stage('Gia', n)
    return CACHE[kind, n]


def trainer(model, data=None, seed=1, **change):
    alpha = 0.5 if model == 'ST-GUGEN' else None
    return R.trainer_class(model.split()[0])(data=data or stage(model), seed=seed, hyper=hyper(model, **change), alpha=alpha)


def scores(tr):
    """Điểm từng POI của mọi mẫu đánh giá"""
    tr.model.eval()
    with torch.no_grad():
        return torch.cat([s[:, 1:].float() for s, _ in tr.eval_batches()])


def spec(model, seed=1, n=1, epochs=None):
    return R.spec('Gia', model.replace(' ', '-'), n, seed, 0.5 if model == 'ST-GUGEN' else None, epochs)


def setUpModule():
    global CACHE, D1, RAW, ROOT
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    unittest.addModuleCleanup(tmp.cleanup)
    ROOT, CACHE = Path(tmp.name), {}
    for target, name, value in ((common, 'OUT_ROOT', ROOT / 'processed'), (protocol, 'PROCESSED', ROOT / 'processed'),
                                (protocol, 'RESULTS', ROOT / 'results'), (gugen.config, 'PROCESSED', ROOT / 'processed')):
        p = mock.patch.object(target, name, value)
        p.start()
        unittest.addModuleCleanup(p.stop)
    RAW = fake_data.make_raw(ROOT / 'raw')
    fake_data.build('Gia', ROOT / 'raw')
    D1 = stage('AGRAN')


class TestProtocol(unittest.TestCase):
    def test_metrics(self):
        m = protocol.metrics([1, 7, 30])
        self.assertAlmostEqual(m['MRR'], (1 + 1 / 7 + 1 / 30) / 3)
        self.assertEqual([m['ACC@5'], m['ACC@10'], m['ACC@20']], [1 / 3, 2 / 3, 2 / 3])
        self.assertAlmostEqual(m['MAP@5'], 1 / 3)
        self.assertAlmostEqual(m['MAP@20'], (1 + 1 / 7) / 3)

    def test_rank(self):
        """Cột đệm không được xếp hạng; hòa điểm lấy hạng xấu nhất; NaN là lỗi chứ không phải hạng 1"""
        s = torch.tensor([[99., 3, 2, 1], [99., 5, 5, 5], [99., 1, 2, 3]])
        self.assertEqual(protocol.rank(s, torch.tensor([2, 1, 3])).tolist(), [2, 3, 1])
        with self.assertRaises(FloatingPointError):
            protocol.rank(torch.full((1, 4), float('nan')), torch.tensor([1]))

    def test_compare(self):
        """Khác biệt đều ở mọi seed thì kết luận được; đổi dấu theo seed thì không, dù rất nhiều mẫu test"""
        base = np.random.default_rng(0).integers(2, 200, (3, 5000))
        better = np.where(np.random.default_rng(1).random(base.shape) < 0.1, 1, base)
        mixed_a, mixed_b = np.stack([better[0], base[1], base[2]]), np.stack([base[0], better[1], base[2]])
        for a, b, clear in ((better, base, 'cao hơn'), (base, better, 'thấp hơn'), (mixed_a, mixed_b, 'chưa phân biệt được')):
            runs = [[dict(setup=(k, i)) for i in range(3)] for k in range(2)]
            with mock.patch.object(protocol, 'path_of', lambda s, _: s), mock.patch.object(np, 'load', lambda s: (a, b)[s[0]][s[1]]):
                r = protocol.compare(*runs, n_boot=500)
            self.assertEqual(r['ket_luan'], clear)
            self.assertAlmostEqual(r['diff'], (1 / a - 1 / b).mean())

    def test_early_stopping(self):
        class Fake:
            replays_lr, scheduler, steps = False, None, 1

            def __init__(self, **kw):
                self.mrr = iter([0.1, 0.3, 0.2, 0.25, 0.9])
                self.model = torch.nn.Linear(1, 1)
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1.0)
            train_epoch = ranks = lambda self: 1.0

            def end_epoch(self, val):
                pass
        fake = SimpleNamespace(n_train=1, n_eval=1, source='x')
        values = [dict.fromkeys(protocol.NAMES, v) for v in (0.1, 0.3, 0.2, 0.25, 0.9)]
        with mock.patch.object(protocol, 'metrics', side_effect=values):
            r = protocol.run(R.spec('Gia', 'Dung-som', 1, 1), Fake, fake, dict(epochs=5, patience=2))
        self.assertEqual((r['best_epoch'], r['epochs_run'], r['metrics']['MRR']), (2, 4, 0.3))


class TestData(unittest.TestCase):
    def test_stage_1_never_reads_test(self):
        n = RAW.groupby('split').size()
        self.assertEqual(stage('AGRAN', 1).n_row, n['train'] + n['val'])
        self.assertEqual(stage('AGRAN', 1).is_train.sum().item(), n['train'])
        self.assertEqual(stage('AGRAN', 2).n_row, n.sum())
        self.assertEqual(stage('AGRAN', 2).is_train.sum().item(), n['train'] + n['val'])

    def test_every_model_gets_the_same_samples(self):
        """Hai cách đọc dữ liệu (GUGEN và baseline) phải cho cùng mẫu, cùng thứ tự, thì so từng cặp mới đúng"""
        for n in (1, 2):
            g, d = stage('GUGEN', n), stage('AGRAN', n)
            self.assertEqual((g.n_train, g.n_eval), (d.n_train, d.n_eval))
            for mine, seqs in ((g.train, d.train_seqs), (g.eval, d.eval_seqs)):
                for t, s in zip(mine, seqs.tolist()):
                    rows = slice(d.first[s], d.last[s] + 1)
                    self.assertEqual(t[:, 0].tolist(), d.user[rows].tolist())
                    self.assertEqual(t[:, 1].tolist(), d.poi[rows].tolist())

    def test_target_is_the_last_checkin(self):
        poi = {p: i + 1 for i, p in enumerate(sorted(RAW['business_id'].unique()))}
        last = RAW[RAW['split'] == 'test'].sort_values(['user_id', 'date']).groupby('sequence_id', sort=False).tail(1)
        for model in ALL:
            tr = trainer(model, stage(model, 2), **(dict(batch_size=7)))
            with torch.no_grad():
                targets = torch.cat([y for _, y in tr.eval_batches()]).tolist()
            self.assertEqual(targets, last['business_id'].map(poi).tolist(), model)


class TestModels(unittest.TestCase):
    def test_target_does_not_leak(self):
        """Đổi mọi thông tin của check-in cần đoán (POI, category, giờ, thứ, thời điểm) thì điểm không được đổi"""
        for model in ALL:
            with self.subTest(model):
                d = stage(model, fresh=True)
                tr = trainer(model, d)
                before = scores(tr)
                if 'GUGEN' in model:
                    for t in d.eval:
                        t[-1, 1:] = 1
                else:
                    at = d.last[d.eval_seqs]
                    for name in ('poi', 'cat', 'hour', 'week'):
                        getattr(d, name)[at] = 1
                    d.time[at] += 10 ** 6
                torch.testing.assert_close(scores(tr), before, rtol=1e-3, atol=1e-3)

    def test_history_matters(self):
        """Ngược lại, đổi check-in ngay trước đó thì điểm phải đổi"""
        for model in ALL:
            with self.subTest(model):
                d = stage(model, fresh=True)
                tr = trainer(model, d)
                before = scores(tr)
                if 'GUGEN' in model:
                    for t in d.eval:
                        t[-2, 1] = t[-2, 1] % d.n_poi + 1
                else:
                    at = d.last[d.eval_seqs] - 1
                    d.poi[at] = d.poi[at] % d.n_poi + 1
                self.assertGreater((scores(tr) - before).abs().max(1).values.min().item(), 1e-5)

    def test_batch_does_not_matter(self):
        for model in ALL:
            with self.subTest(model):
                tr = trainer(model)
                whole = scores(tr)
                tr.hp.batch_size = 4
                torch.testing.assert_close(scores(tr), whole, rtol=2e-3, atol=2e-3)

    def test_training_steps_do_not_see_the_future(self):
        """Đầu ra ở bước t khi có cả quỹ đạo = đầu ra ở bước t khi quỹ đạo dừng tại t"""
        d = D1
        s = d.train_seqs[(d.last - d.first)[d.train_seqs] >= 4][:8]
        tr = trainer('GETNext')
        tr.model.eval()
        with torch.no_grad():
            (user, poi, time, cat, real), _, n = tr.inputs(s)
            full = tr.model(tr.X, tr.A, user, poi, time, cat, real)[0]
            cut = tr.model(tr.X, tr.A, user, poi[:, :3], time[:, :3], cat[:, :3], real[:, :3])[0]
            first = (n.cumsum(0) - n)[:, None] + torch.arange(3, device=n.device)
            torch.testing.assert_close(cut, full[first.flatten()], rtol=1e-3, atol=1e-3)
        tr = trainer('SNPM')
        tr.model.eval()
        a, b = tr.win_start[:8], tr.win_end[:8]
        with torch.no_grad():
            full, _, n = tr.forward(a, b)
            cut, _, _ = tr.forward(a, a + 5)
            first = (n.cumsum(0) - n)[:, None] + torch.arange(5, device=n.device)
            torch.testing.assert_close(cut, full[first.flatten()], rtol=1e-3, atol=1e-3)
        for model in ('AGRAN', 'AGRAN anchor'):
            tr = trainer(model)
            tr.model.eval()
            users = tr.users[:4]
            seq, dt, km, _, _ = tr.inputs(users, d.train_end[users] - 1)
            anchor = (tr.model.anchor_idx + 1,) if 'anchor' in model else ()
            out = []
            with torch.no_grad():
                for change in (False, True):
                    if change:
                        seq = seq.copy()
                        seq[:, -1] = seq[:, -1] % d.n_poi + 1
                    out.append(tr.model(users, seq, dt, km, seq, seq, *anchor)[2].view(4, 50, -1))
            torch.testing.assert_close(out[0][:, :-1], out[1][:, :-1], rtol=1e-3, atol=1e-3)
            self.assertGreater((out[0][:, -1] - out[1][:, -1]).abs().max().item(), 1e-4)

    def test_every_parameter_learns(self):
        """Tham số không có gradient nghĩa là bị bỏ quên (như các đầu attention của HGARN gốc)"""
        for model in ALL:
            with self.subTest(model):
                tr = trainer(model)
                tr.train_epoch()
                in_optimizer = {id(p) for g in tr.optimizer.param_groups for p in g['params']}
                dead = [n for n, p in tr.model.named_parameters() if id(p) not in in_optimizer or p.grad is None or not p.grad.any()]
                self.assertEqual([n for n in dead if n not in EXPECTED_DEAD.get(model, ())], [])

    def test_memorises(self):
        """Học thuộc được 24 quỹ đạo rồi đoán lại đúng: đường đi lúc train và lúc đánh giá phải khớp nhau"""
        setting = {'RNN': dict(lr=3e-3), 'LSTM': dict(lr=1e-2), 'GRU': dict(lr=1e-2), 'AGRAN': dict(l2_emb=0.0, dropout_rate=0.0, lr=3e-3, kl_reg=0.1),
                   'AGRAN anchor': dict(l2_emb=0.0, dropout_rate=0.0, lr=3e-3, kl_reg=0.1), 'GETNext': dict(weight_decay=0.0),
                   'HGARN': dict(lr=2e-3, gamma=1.0, gt_w=1.0), 'SNPM': dict(l2=0.0, milestones=(10 ** 6,), gamma=1.0)}
        for model in ALL:
            with self.subTest(model):
                d = stage(model, fresh=True)
                if 'GUGEN' in model:
                    d.train = d.eval = d.train[:24]
                    tr = trainer(model, d, lr=3e-3, dropout=0.0)
                else:
                    d.train_seqs = d.eval_seqs = d.train_seqs[:24]
                    tr = trainer(model, d, **setting[model])
                before = protocol.metrics(tr.ranks())['MRR']
                for epoch in range(300):
                    tr.train_epoch()
                    if epoch % 20 == 19 and protocol.metrics(tr.ranks())['MRR'] > 0.7:
                        break
                after = protocol.metrics(tr.ranks())['MRR']
                self.assertGreater(after, 0.7, 'trước khi học {:.3f}'.format(before))

    def test_resume_equals_uninterrupted(self):
        """Bị ngắt giữa chừng rồi chạy tiếp phải ra cùng kết quả: bộ tối ưu, lịch learning rate, bộ sinh số đều được lưu"""
        for model in ALL:
            with self.subTest(model):
                s, d = spec(model), stage(model)
                h = hyper(model, epochs=4, patience=0)
                cls = R.trainer_class(model.split()[0])

                def make(**kw):
                    return cls(alpha=s['alpha'], **kw)

                def broken(**kw):
                    tr = make(**kw)
                    real, calls = tr.train_epoch, []

                    def step():
                        calls.append(1)
                        if len(calls) == 3:
                            raise RuntimeError('mất điện')
                        return real()
                    tr.train_epoch = step
                    return tr
                with mock.patch.object(protocol, 'RESULTS', ROOT / 'lien_mach'):
                    whole = protocol.run(s, make, d, h)
                with mock.patch.object(protocol, 'RESULTS', ROOT / 'ngat'), mock.patch.object(protocol, 'CHECKPOINT_MINUTES', 0):
                    with self.assertRaisesRegex(RuntimeError, 'mất điện'):
                        protocol.run(s, broken, d, h)
                    self.assertTrue(protocol.path_of(s, '.loi.txt').is_file())
                    again = protocol.run(s, make, d, h)
                    kept = torch.load(protocol.path_of(s, '.model.pt'), weights_only=False)
                    self.assertEqual((kept['epoch'], kept['metrics']), (again['best_epoch'], again['metrics']))
                    self.assertFalse(protocol.path_of(s, '.loi.txt').is_file())
                    self.assertIn('Chạy tiếp từ epoch 3', (ROOT / 'ngat' / 'Gia' / 'nhat_ky' / (protocol.run_id(s) + '.log')).read_text(encoding='utf-8'))
                    self.assertEqual(protocol.run(s, None, d, h), again)            # đã xong: không train lại
                    with self.assertRaises(RuntimeError):                           # khác cấu hình: không dùng lẫn
                        protocol.run(s, make, d, dict(h, lr=0.5))
                np.testing.assert_allclose([r['loss'] for r in again['history']], [r['loss'] for r in whole['history']], rtol=2e-2)


# Tác giả khai báo trong AGCN.py của bản anchor nhưng không dùng ở đâu
EXPECTED_DEAD = {'AGRAN anchor': ('gcn.cos_weight', 'gcn.bn.weight', 'gcn.bn.bias')}


def original(path, **stubs):
    """Nạp lại file gốc của tác giả từ đầu, không dính các chỗ đã thay trong phần viết lại"""
    name = 'code_' + hashlib.md5(str(protocol.PROJECT / path).encode()).hexdigest()[:8]
    with mock.patch.dict(sys.modules):
        sys.modules.pop(name, None)
        return protocol.load_code(path, **stubs)


@unittest.skipUnless(torch.cuda.is_available(), 'code gốc gọi .cuda()')
class TestAuthors(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        np.random.seed(0)

    def test_hgarn(self):
        """Attention thưa = attention dày đặc của tác giả; loss tính cả batch = calculate_loss lặp từng mẫu"""
        tr = trainer('HGARN')
        d, new = tr.data, tr.model.eval()
        params = SimpleNamespace(**vars(tr.hp), uid_size=d.n_user, pid_size=d.n_poi, cid_size=d.n_cat, gpu=0, setting=0, sum_loss=False)
        old = original('HGARN-master/Mymodel/hgat_newloss.py').Model(params).to(d.device).eval()
        self.assertNotIn('l_gat.attentions.0.W', dict(old.named_parameters()))       # lỗi của bản gốc: attention không được học
        old.load_state_dict({k: v for k, v in new.state_dict().items() if '.attentions.' not in k})
        for name in ('l_gat', 'c_hidden_gat', 'c_gat'):
            for a, b in zip(getattr(old, name).attentions, getattr(new, name).attentions):
                a.W.data, a.a.data = b.W.data, b.a.data
                a.eval()        # bản gốc: .eval() của model không tới được các đầu attention nên dropout vẫn bật khi đánh giá
        dense = []
        for (i, j), n in tr.graphs:
            m = torch.zeros(n, n, device=d.device)
            m[i, j] = 1
            dense.append(m)
        self.assertGreater(len(tr.graphs[0][0][0]), 0)          # đồ thị POI gần nhau có cạnh, và có cả nút cô lập
        self.assertLess(len(tr.graphs[0][0][0].unique()), d.n_poi)
        seqs = d.train_seqs[:40]
        x, n, poi, cat = tr.inputs(seqs)
        with torch.no_grad():
            got, want = tr.forward(x, n), old(x, (None, n.cpu()), *dense)
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
        for score, seen, target in ((got[0], x[1], poi), (got[1], x[4], cat)):
            ids, share = [], []
            for row, t in zip(seen, target):                    # đúng các dòng 789-803 của HGARN-master/utils.py
                k, c = torch.unique(F_pad(row), return_counts=True)
                k, c = k[1:], c[1:]
                k, c = k[k != t], c[k != t]
                ids.append(k)
                share.append(c / c.sum())
            want = old.calculate_loss(score, target, ids, [len(k) for k in ids], share, tr.hp.gt_w)
            torch.testing.assert_close(tr.weighted(score, seen, target), want, rtol=1e-4, atol=1e-5)

    def test_getnext(self):
        """Điểm chuyển POI của các hàng cần dùng = hàng tương ứng của NodeAttnMap gốc; A = Laplacian của tác giả"""
        tr = trainer('GETNext')
        d, stub = tr.data, SimpleNamespace(eigsh=None)
        utils = original('GETNext-master/utils.py', **{'scipy': stub, 'scipy.sparse': stub, 'scipy.sparse.linalg': stub})
        count = np.zeros((d.n_poi, d.n_poi))
        for s in d.train_seqs.tolist():
            p = (d.poi[d.first[s]:d.last[s] + 1] - 1).tolist()
            for a, b in zip(p, p[1:]):
                count[a, b] += 1
        want = torch.tensor(np.asarray(utils.calculate_laplacian_matrix(count, 'hat_rw_normd_lap_mat')), dtype=torch.float, device=d.device)
        torch.testing.assert_close(tr.A.to_dense(), want)
        rows = torch.tensor([3, 0, 59, 3], device=d.device)
        with torch.no_grad():
            torch.testing.assert_close(tr.model.attn_rows(tr.X, tr.A, rows), tr.model.node_attn(tr.X, want)[rows], rtol=1e-3, atol=1e-3)

    def test_agran(self):
        """Ma trận thời gian, khoảng cách và loss = code gốc"""
        stub = SimpleNamespace(sparse=None)
        utils = original('AGRAN-master/utils_ag.py', **{'scipy': stub, 'scipy.sparse': stub, 'dataset': SimpleNamespace(Testdataset=None, Validdataset=None)})
        tr = trainer('AGRAN')
        d, users = tr.data, tr.users[:6]
        seq, dt, km, rows, real = tr.inputs(users, d.train_end[users] - 1)
        raw, times = {}, set()
        for u in users.tolist():
            r = range(d.user_first[u], d.train_end[u])
            raw[u] = [[d.poi[i].item(), d.time[i].item(), '{},{}'.format(d.lon[d.poi[i]].item(), d.lat[d.poi[i]].item())] for i in r]
            times |= {i[1] for i in raw[u]}
        clean, _, _, _ = utils.cleanAndsort(raw, utils.timeSlice(times))
        by_user = {u: clean[k + 1] for k, u in enumerate(sorted(raw))}          # cleanAndsort đánh số lại user theo set()
        for k, u in enumerate(users.tolist()):
            with mock.patch.object(utils, 'tqdm', lambda it, **kw: it):
                want_t = utils.Relation({1: by_user[u]}, 1, tr.hp.maxlen, tr.hp.time_span)[1]
                want_d = utils.Relation_dis({1: by_user[u]}, 1, tr.hp.maxlen, tr.hp.dis_span)[1]
            np.testing.assert_array_equal(dt[k], want_t)
            self.assertLessEqual(np.abs(km[k] - want_d).max(), 1)               # làm tròn xuống km: lệch tối đa 1 khi rất sát số nguyên
            self.assertLess((km[k] != want_d).mean(), 0.01)

        def mask(x):                                                            # main.py
            return torch.where(x > 0, x, -1e16 * torch.ones_like(x))
        tr.model.eval()
        with torch.no_grad():
            _, _, logits, _, support = tr.model(users, seq, dt, km, seq, seq)
            y = (d.poi[rows + 1] * real).flatten()
            want = torch.nn.CrossEntropyLoss()(logits[y != 0], y[y != 0]) + tr.hp.kl_reg * torch.nn.KLDivLoss(reduction='batchmean')(
                torch.log(torch.softmax(mask(support), -1) + 1e-9), torch.softmax(mask(tr.prior_full), -1))
            torch.testing.assert_close(tr.loss(users), want, rtol=1e-4, atol=1e-4)

    def test_snpm(self):
        """Láng giềng động và toàn bộ model = DyGraph + Flashback gốc"""
        tr = trainer('SNPM')
        d, m = tr.data, tr.model.eval()
        net = m['pre_model']
        members = [(net.cluster == c).nonzero()[:, 0].cpu().numpy() for c in range(int(net.cluster.max()) + 1)]
        vecs = net.vecs.cpu().numpy()
        files = {'list_centroids': [vecs[k] for k in members], 'vecs_use': vecs, 'I': net.cluster.cpu().numpy()[:, None], 'list_number': members}

        class Index:
            def __init__(self, dim):
                self.ntotal = 0

            def add(self, x):
                self.ntotal += len(x)
        stubs = {'utils': SimpleNamespace(F=torch.nn.functional), 'scipy': SimpleNamespace(sparse=None), 'scipy.sparse': SimpleNamespace(), 'faiss': SimpleNamespace(IndexFlatL2=Index),
                 'GMSR': protocol.load_code('SNPM-main/GMSR.py')}
        dy_code, net_code = original('SNPM-main/network_dgraph.py', **stubs), original('SNPM-main/network.py', **stubs)
        with mock.patch.object(np, 'load', lambda p, **kw: files[Path(p).stem]):
            pre = dy_code.DyGraph(d.n_poi, d.n_user, 20, 20).cuda()
        pre.load_state_dict({k: v for k, v in net.state_dict().items() if k not in ('vecs', 'cluster', 'size', 'real', 'members')})
        f_t = lambda dt, n: ((torch.cos(dt * 2 * np.pi / 86400) + 1) / 2) * torch.exp(-(dt / 86400 * tr.hp.lambda_t))      # trainer.py
        f_s = lambda ds, n: torch.exp(-(ds * tr.hp.lambda_s))
        old = net_code.Flashback(d.n_poi, d.n_user, 20, f_t, f_s, None, 0, 0, False, None, False, False, None, pre).cuda().eval()
        for name in ('GMSR', 'user_encoder', 'poiembedding', 'fc'):
            getattr(old, name).load_state_dict(m[name].state_dict())
        full = (tr.win_end - tr.win_start == 20).nonzero()[:8, 0]
        self.assertEqual(len(full), 8)
        start, end = tr.win_start[full], tr.win_end[full]
        rows = (start[:, None] + torch.arange(20, device=start.device)).T.contiguous()
        x = d.poi[rows] - 1
        place = torch.stack([d.lat[d.poi[rows]], d.lon[d.poi[rows]]], -1)
        with torch.no_grad():
            pre.prepare_train()
            table = m['poiembedding'].weight
            got, theirs = net(x, table).flatten(0, 1), pre.emb_with_neighbor_output(x, table)
            # Láng giềng thứ 10 và 11 cách đều nhau thì chọn bên nào cũng đúng: chỉ những vị trí đó được phép khác
            c = net.cluster[x.flatten()]
            d10 = (net.poi_vectors()[net.members[c]] - net.queries(x)[:, None]).norm(dim=-1).masked_fill(~net.real[c], float('inf')).sort(1).values
            tie = (d10[:, 10] - d10[:, 9]).abs() < 1e-4 if d10.shape[1] > 10 else torch.zeros_like(c, dtype=torch.bool)
            wrong = ((got - theirs).abs() > 1e-3).any(1)
            self.assertFalse((wrong & ~tie).any().item(), 'khác ở {} vị trí không hòa'.format((wrong & ~tie).sum().item()))
            if wrong.any():
                self.skipTest('{} vị trí có hai láng giềng cách đều nhau'.format(wrong.sum().item()))
            want, _ = old(x, d.time[rows].double(), None, place, None, m.h0.expand(6, 8, -1), d.user[rows[:1]] - 1)
            h, _, _ = tr.forward(start, end)
            torch.testing.assert_close(m['fc'](h).view(8, 20, -1).transpose(0, 1), want.float(), rtol=1e-3, atol=1e-3)

    def test_snpm_spectral(self):
        """Vector riêng tính bằng lặp trên GPU = phân rã đầy đủ bằng numpy trên cùng Laplacian"""
        n = 300
        rng = np.random.default_rng(0)
        xy = rng.random((n, 2))
        near = np.argsort(((xy[:, None] - xy[None]) ** 2).sum(-1), 1)[:, :15]
        value = rng.random(near.shape) * 0.5 + 0.4
        got = snpm.spectral(torch.tensor(near, device='cuda'), torch.tensor(value, dtype=torch.float, device='cuda'), n, k=20).cpu().numpy()
        G = np.zeros((n, n))
        np.add.at(G, (np.repeat(np.arange(n), 15), near.flatten()), value.flatten())
        G[np.diag_indices(n)] += 0.01
        G /= np.linalg.norm(G, axis=1, keepdims=True)
        cos = G @ G.T
        W = np.zeros((n, n))
        top = np.argsort(-cos, 1)[:, :20]
        np.put_along_axis(W, top, np.take_along_axis(cos, top, 1), 1)
        W = np.maximum(W, W.T)
        L = np.eye(n) - W / W.sum(1, keepdims=True)
        lam, U = np.linalg.eig(L)
        order = np.argsort(lam.real)
        lam, U = lam.real[order], U.real[:, order]
        first = int((lam < 1e-5).sum())
        for k in range(20):         # mỗi vector tìm được là vector riêng đúng, theo đúng thứ tự trị riêng
            v = got[:, k]
            r = v @ (L @ v)
            self.assertAlmostEqual(r, lam[first + k], delta=2e-3)
            np.testing.assert_allclose(L @ v, lam[first + k] * v, atol=3e-3)


def F_pad(row):
    """Bảo đảm hàng có ô đệm 0 để dòng [1:] của tác giả bỏ đúng ô đệm (bản gốc bỏ nhầm một POI thật ở quỹ đạo dài nhất batch)"""
    return torch.cat([row, row.new_zeros(1)])


class TestScenario(unittest.TestCase):
    """Cả kịch bản qua đúng các hàm mà run_experiments.py gọi, trừ việc mở tiến trình con"""

    def args(self, **change):
        small = {'GUGEN': GUGEN_SMALL, 'GUGEN+S': GUGEN_SMALL, 'ST-GUGEN': GUGEN_SMALL, 'SNPM': SNPM_SMALL}
        over = {'{}.{}'.format(m, k): v for m, h in small.items() for k, v in h.items()}
        base = dict(data=['Gia'], model=['GUGEN', 'GUGEN+S', 'ST-GUGEN', 'GETNext'], seeds=[42, 43], alphas=[0.0, 0.5, 1.0], parallel=1, max_steps=0,
                    overrides=dict(over, epochs=3, patience=2), stamp='x')
        return argparse.Namespace(**dict(base, **change))

    def test_full_scenario(self):
        with mock.patch.object(protocol, 'RESULTS', ROOT / 'kich_ban'):
            a, real = self.args(), R.execute

            def sometimes(s, load, overrides):
                if s['model'] == 'GETNext' and s['seed'] == 43:
                    raise ValueError('model hỏng')
                return real(s, load, overrides)
            with mock.patch.object(R, 'execute', sometimes):
                quiet(R.worker, a)
            out, plan = ROOT / 'kich_ban' / 'Gia', R.Plan(a)
            # GETNext lỗi một seed: ghi lại, không chạy giai đoạn 2 của nó, các model khác vẫn xong
            self.assertTrue((out / 'runs' / 'GETNext_gd1_seed43.loi.txt').is_file())
            self.assertFalse(list((out / 'runs').glob('GETNext_gd2*')))
            grid = {al: np.mean([protocol.done(s)['metrics']['MRR'] for s in runs]) for al, runs in plan.grid('Gia').items()}
            star = plan.best_alpha('Gia')
            self.assertEqual(star, min(al for al in grid if grid[al] == max(grid.values())))
            final = [protocol.done(s) for s in plan.stage2('Gia', 'ST-GUGEN')]
            self.assertTrue(all(final))
            best = [protocol.done(s)['best_epoch'] for s in plan.first('Gia', 'ST-GUGEN', star)]
            self.assertEqual({r['epochs_run'] for r in final}, {max(1, round(np.median(best)))})
            self.assertEqual({r['setup']['n_eval'] for r in final}, {30})
            self.assertEqual(len(list((out / 'runs').glob('ST-GUGEN_*_gd2_*.json'))), 2)       # test chỉ đo ở alpha*
            quiet(R.report, a)
            # Model đã lưu (tốt nhất trên val, và model cuối) nạp lại phải cho đúng độ đo đã ghi
            self.assertEqual(len(list((out / 'runs').glob('*.model.pt'))), len(list((out / 'runs').glob('*.json'))))
            self.assertEqual(quiet(R.verify, a), 0)
            tot = pd.read_csv(out / 'mo_hinh_tot_nhat.csv')
            self.assertEqual(tot['model'].tolist(), ['GUGEN', 'GUGEN+S', 'ST-GUGEN'])
            for f in tot['model_tot_nhat_tren_val'].tolist() + tot['model_cuoi_train_val'].tolist():
                self.assertTrue((out / 'runs' / f).is_file(), f)
            table = pd.read_csv(out / 'bang_test.csv')
            self.assertEqual(table['model'].tolist(), ['GUGEN', 'GUGEN+S', 'ST-GUGEN (α={:.1f})'.format(star)])
            self.assertEqual(float(table['MRR'][2].split()[0]), round(np.mean([r['metrics']['MRR'] for r in final]), 4))
            self.assertEqual(len(pd.read_csv(out / 'rq2_luoi_alpha.csv')), 3)
            self.assertEqual(pd.read_csv(out / 'so_sanh.csv')['A'].tolist()[0], 'GUGEN+S')
            runs = pd.read_csv(ROOT / 'kich_ban' / 'runs.csv')
            self.assertEqual(len(runs), 2 * 2 * 2 + 3 * 2 + 2 + 1 + 1)      # GUGEN, GUGEN+S; lưới; ST-GUGEN gđ2; GETNext xong; GETNext lỗi
            self.assertEqual(runs['loi'].notna().sum(), 1)
            # Gọi lại: chạy nốt phần lỗi, không chạy lại phần đã xong; lệnh khác cấu hình bị chặn
            (out / 'runs' / 'GETNext_gd1_seed43.loi.txt').unlink()
            again = []
            with mock.patch.object(R, 'execute', lambda s, *rest: again.append(protocol.run_id(s)) or real(s, *rest)):
                quiet(R.worker, a)
            self.assertEqual(again, ['GETNext_gd1_seed43', 'GETNext_gd2_seed42', 'GETNext_gd2_seed43'])
            self.assertEqual(R.mismatched(a), [])
            other = R.mismatched(self.args(overrides=dict(a.overrides, **{'GETNext.lr': 0.5})))
            self.assertEqual({(s['model'], why) for s, why in other}, {('GETNext', 'lr 0.001 -> 0.5')})
            # --redo chỉ chuyển đúng model và seed được chọn
            quiet(R.set_aside, self.args(model=['GUGEN'], seeds=[42]))
            self.assertEqual(sorted(f.name for f in (out / 'cu_x').glob('*.json')), ['GUGEN_gd1_seed42.json', 'GUGEN_gd2_seed42.json'])
            self.assertTrue((out / 'runs' / 'GUGEN+S_gd1_seed42.json').is_file() and (out / 'runs' / 'GUGEN_gd1_seed43.json').is_file())

    def test_saved_models_reload(self):
        """Mọi model: file lưu ở epoch tốt nhất, nạp lại từ đầu, cho cùng độ đo. Epoch cuối cố ý bị phá để chắc là không lưu nhầm"""
        for model in R.MODELS:
            with self.subTest(model), mock.patch.object(protocol, 'RESULTS', ROOT / 'nap_lai'):
                cls, s = R.trainer_class(model), spec(model)

                def make(**kw):
                    tr = cls(alpha=s['alpha'], **kw)
                    real, calls = tr.train_epoch, []

                    def step():
                        calls.append(1)
                        loss = real()
                        if len(calls) == 4:
                            with torch.no_grad():
                                for p in tr.model.parameters():
                                    p.copy_(torch.randn_like(p))
                        return loss
                    tr.train_epoch = step
                    return tr
                r = protocol.run(s, make, stage(model), hyper(model, epochs=4, patience=0))
                tr, saved = R.restore(protocol.path_of(s, '.model.pt'))
                self.assertEqual(saved['epoch'], r['best_epoch'])
                again = protocol.metrics(tr.ranks())
                for k, v in r['metrics'].items():
                    self.assertAlmostEqual(again[k], v, delta=2e-3, msg=k)

    def test_no_sentiment(self):
        """Foursquare không có nhãn cảm xúc: bỏ GUGEN+S, ST-GUGEN đếm mọi check-in"""
        root = ROOT / 'raw4sq'
        place = ['categories', 'longitude', 'latitude']
        for split, part in RAW.groupby('split'):
            (root / split).mkdir(parents=True)
            part.drop(columns=place + ['sentiment']).to_parquet(root / split / 'checkins.parquet')
        RAW.drop_duplicates('business_id')[['business_id'] + place].assign(categories=lambda t: t['categories'].map(' > '.join)).to_parquet(root / 'poi.parquet')
        fake_data.build('Gia4', root, 'none')
        self.assertEqual((R.sentiment('Gia'), R.sentiment('Gia4')), (True, False))
        self.assertEqual(R.Plan(self.args(data=['Gia4'])).models('Gia4'), ['GUGEN', 'ST-GUGEN', 'GETNext'])
        a, b, c = gugen.Stage('Gia4', 1).graphs('ST-GUGEN', 0.5), stage('GUGEN').graphs('ST-GUGEN', 0.5), stage('GUGEN').graphs('GUGEN')
        self.assertTrue(torch.equal(a.near_dis, b.near_dis) and torch.equal(a.attributes, b.attributes))
        self.assertTrue(torch.equal(a.freq_g, c.freq_g) and torch.equal(a.freq_u, c.freq_u))

    def test_unknown_parameter_is_an_error(self):
        names = {m: R.trainer_class(m).hyper(D1) for m in ('GUGEN', 'GETNext')}
        R.check_overrides(list(names), names, {'lr': 1, 'GETNext.lr_patience': 3})
        for bad in ('batchsize', 'GUGEN.lr_patience', 'HGARN.lr'):
            with self.assertRaises(SystemExit):
                R.check_overrides(list(names), names, {bad: 1})


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    protocol.finish(int(not unittest.main(exit=False).result.wasSuccessful()))
