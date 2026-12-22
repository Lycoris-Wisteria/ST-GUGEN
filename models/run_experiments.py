"""Chạy toàn bộ thực nghiệm của Kịch bản thực nghiệm trên các bộ trong data/ (đã dựng bằng prepare_data.py).

    python run_experiments.py --estimate                  # đo thời gian trên máy này, in thời gian biểu. NÊN CHẠY TRƯỚC (vài phút)
    python run_experiments.py --estimate --parallel 3     # như trên, nhưng đo khi 3 tiến trình dùng chung GPU
    python run_experiments.py                             # chạy tất cả (trừ RNN, LSTM, GRU), bị ngắt thì gõ lại đúng lệnh này để chạy tiếp
    python run_experiments.py --parallel 3                # GPU 24 GB: 3 tiến trình cùng lúc
    python run_experiments.py --data Yelp-PA --model ST-GUGEN HGARN
    python run_experiments.py --model basics              # RNN, LSTM, GRU
    python run_experiments.py --report                    # chỉ lập lại các bảng từ kết quả đã có
    python run_experiments.py --verify                    # nạp lại mọi model đã lưu, đo lại và so với kết quả đã ghi
    python run_experiments.py --redo --model HGARN        # chạy lại từ đầu; kết quả cũ được chuyển sang results/<bộ>/cu_<giờ>/

Mỗi model, với mỗi bộ dữ liệu và mỗi seed:
    Giai đoạn 1: học trên train, chọn số epoch theo MRR trên val. ST-GUGEN chạy cả 11 alpha rồi chọn alpha* có MRR val trung bình cao nhất.
    Giai đoạn 2: học lại từ đầu trên train + val với số epoch trung vị của giai đoạn 1, đo test một lần.
Kết quả trong results/: TONG_HOP.md, runs.csv, nhat_ky_chung.log và trong từng <bộ>/: bang_test.csv, rq2_luoi_alpha.csv, so_sanh.csv,
mo_hinh_tot_nhat.csv, nhat_ky/*.log, runs/*.json, runs/*.model.pt
"""
import argparse
import gc
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'Experiments'))
import protocol  # noqa: E402

BASICS = ('RNN', 'LSTM', 'GRU')
# tên -> (file trong Experiments, lớp, lớp dữ liệu, code gốc để ghi dấu vân tay)
MODELS = {
    'GUGEN': ('gugen', 'GUGEN', 'gugen', ['ST-GUGEN/v2']),
    'GUGEN+S': ('gugen', 'GUGEN_S', 'gugen', ['ST-GUGEN/v2']),
    'ST-GUGEN': ('gugen', 'ST_GUGEN', 'gugen', ['ST-GUGEN/v2']),
    'AGRAN': ('agran', 'AGRAN', 'dataset', ['AGRAN-master']),
    'GETNext': ('getnext', 'GETNext', 'dataset', ['GETNext-master']),
    'HGARN': ('hgarn', 'HGARN', 'dataset', ['HGARN-master']),
    'SNPM': ('snpm', 'SNPM', 'dataset', ['SNPM-main']),
    'RNN': ('recurrent', 'RNN', 'dataset', ['Basics models']),
    'LSTM': ('recurrent', 'LSTM', 'dataset', ['Basics models']),
    'GRU': ('recurrent', 'GRU', 'dataset', ['Basics models']),
}
ALPHAS = tuple(round(i * 0.1, 1) for i in range(11))


def datasets():
    return sorted(p.parent.name[:-9] for p in protocol.PROCESSED.glob('*_trainval/nguon.txt'))


def sentiment(data):
    """Bộ không có nhãn cảm xúc (Foursquare) thì GUGEN+S trùng GUGEN nên không chạy"""
    import pyarrow.parquet as pq
    return 'sentiment' in pq.read_schema(protocol.PROCESSED / data / 'checkins.parquet').names


def spec(data, model, stage, seed, alpha=None, epochs=None, max_steps=0):
    return dict(data=data, model=model, alpha=alpha, stage=stage, seed=seed, epochs=epochs, max_steps=max_steps)


# ---------------------------------------------------------------- danh sách việc
class Plan:
    def __init__(self, a):
        self.a = a

    def models(self, data):
        return [m for m in self.a.model if m != 'GUGEN+S' or sentiment(data)]

    def first(self, data, model, alpha=None):
        """Các lần chạy giai đoạn 1 của một model (một alpha)"""
        return [spec(data, model, 1, s, alpha, max_steps=self.a.max_steps) for s in self.a.seeds]

    def grid(self, data):
        return {al: self.first(data, 'ST-GUGEN', al) for al in self.a.alphas}

    def stage1(self, data, model):
        return [r for runs in self.grid(data).values() for r in runs] if model == 'ST-GUGEN' else self.first(data, model)

    def best_alpha(self, data):
        """alpha* = MRR val trung bình cao nhất, hòa thì lấy alpha nhỏ hơn. None nếu chưa chạy đủ lưới"""
        score = {al: [protocol.done(r) for r in runs] for al, runs in self.grid(data).items()}
        if not all(all(rs) for rs in score.values()):
            return None
        mean = {al: sum(r['metrics']['MRR'] for r in rs) / len(rs) for al, rs in score.items()}
        return max(sorted(mean), key=lambda al: mean[al])

    def stage2(self, data, model):
        """Các lần chạy giai đoạn 2; None nếu giai đoạn 1 chưa xong"""
        alpha = None
        if model == 'ST-GUGEN':
            alpha = self.best_alpha(data)
            if alpha is None:
                return None
        runs = [protocol.done(r) for r in self.first(data, model, alpha)]
        if not all(runs):
            return None
        return [spec(data, model, 2, s, alpha, protocol.median_epoch(runs), self.a.max_steps) for s in self.a.seeds]

    def todo(self):
        """(việc làm được ngay, số nhóm giai đoạn 2 còn phải chờ giai đoạn 1). Bộ nhỏ chạy trước, giai đoạn 1 trước giai đoạn 2"""
        ready, waiting = [], []
        for data in self.a.data:
            for model in self.models(data):
                one = [r for r in self.stage1(data, model) if not protocol.done(r)]
                ready += one
                if getattr(self.a, 'stage1_only', False):       # chia lưới alpha cho nhiều máy: chưa đủ lưới thì chưa được chọn alpha*
                    continue
                two = self.stage2(data, model)
                if two is None:
                    waiting.append((data, model))
                else:
                    ready += [r for r in two if not protocol.done(r)]
        return ready, waiting


# ---------------------------------------------------------------- tiến trình làm việc
def note(text):
    """Một dòng vào nhật ký chung và màn hình"""
    line = '{} {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), text)
    print(line, flush=True)
    protocol.RESULTS.mkdir(exist_ok=True)
    with open(protocol.RESULTS / 'nhat_ky_chung.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


class Loader:
    """Giữ dữ liệu đang dùng để khỏi đọc lại giữa các seed và các alpha"""

    def __init__(self):
        self.key, self.data = None, None

    def __call__(self, s):
        module = importlib.import_module(MODELS[s['model']][2])
        key = (module, s['data'], s['stage'])
        if key != self.key:
            self.data = None                    # nhả bộ nhớ GPU trước khi nạp bộ mới
            self.key, self.data = key, module.Stage(s['data'], s['stage'])
        return self.data


def trainer_class(model):
    file, name, _, _ = MODELS[model]
    return getattr(importlib.import_module(file), name)


def check_overrides(models, names, overrides):
    """Tham số gõ sai tên phải báo lỗi, không được lặng lẽ bỏ qua"""
    for key in overrides:
        who, _, name = key.rpartition('.')
        if who and who not in models:
            sys.exit('--set {}: model {} không nằm trong các model sẽ chạy ({})'.format(key, who, ', '.join(models)))
        have = {m: h for m, h in names.items() if who in ('', m)}
        if not any(name in h for h in have.values()):
            sys.exit('--set {}: không có tham số này. Các tham số:\n{}'.format(key, '\n'.join('  {}: {}'.format(m, ', '.join(h)) for m, h in have.items())))


def hyper(model, data, overrides):
    h = trainer_class(model).hyper(data)
    for key, value in overrides.items():
        who, _, name = key.rpartition('.')
        if who in ('', model) and name in h:
            h[name] = value
    return h


class Size:
    """Kích thước của một bộ dữ liệu, đủ để biết siêu tham số mà không phải nạp dữ liệu lên GPU"""

    def __init__(self, data):
        import pyarrow.parquet as pq
        self.n_poi = pq.read_metadata(protocol.PROCESSED / data / 'pois.parquet').num_rows
        self.source = {1: (protocol.PROCESSED / data / 'nguon.txt').read_text(), 2: (protocol.PROCESSED / (data + '_trainval') / 'nguon.txt').read_text()}


def mismatched(a):
    """Các kết quả đã có nhưng của cấu hình hoặc dữ liệu khác với lần gọi này: không được trộn chung vào một bảng"""
    plan, out = Plan(a), []
    for data in a.data:
        size = Size(data)
        for model in plan.models(data):
            h = json.loads(json.dumps(hyper(model, size, a.overrides)))
            for s in plan.stage1(data, model) + (plan.stage2(data, model) or []):
                r = protocol.done(s)
                if r and r['setup']['nguon'] != size.source[s['stage']]:
                    out.append((s, 'dữ liệu đã đổi'))
                elif r and r['setup']['hyper'] != h:
                    old = r['setup']['hyper']
                    out.append((s, ', '.join('{} {} -> {}'.format(k, old.get(k), h.get(k)) for k in sorted(set(old) | set(h)) if old.get(k) != h.get(k))))
                elif r and r['setup']['epochs'] != s['epochs']:
                    out.append((s, 'số epoch {} -> {}'.format(r['setup']['epochs'], s['epochs'])))
    return out


def set_aside(a):
    """Chuyển kết quả cũ sang results/<bộ>/cu_<giờ>/ (không xóa)"""
    plan, n = Plan(a), 0
    for data in a.data:
        for model in plan.models(data):
            for f in (protocol.RESULTS / data / 'runs').glob(model + '_*'):
                rid = f.name.split('.json')[0].split('.ranks')[0].split('.model')[0].split('.dang_chay')[0].split('.loi')[0]
                parts = rid[len(model) + 1:].split('_')
                seed = [int(p[4:]) for p in parts if p.startswith('seed')]
                if not seed or seed[0] not in a.seeds or ('thu' in parts) != bool(a.max_steps):
                    continue
                to = protocol.RESULTS / data / ('cu_' + a.stamp)
                to.mkdir(exist_ok=True)
                f.replace(to / f.name)
                n += f.suffix == '.json'
    note('Đã chuyển {} kết quả cũ sang results/<bộ>/cu_{}/'.format(n, a.stamp))


def execute(s, load, overrides):
    data = load(s)
    cls = trainer_class(s['model'])
    files = [HERE / 'Experiments' / (n + '.py') for n in ('protocol', 'dataset', MODELS[s['model']][0])]
    for folder in MODELS[s['model']][3]:
        files += [f for f in (HERE / folder).rglob('*.py') if not f.name.startswith('test_')]
    return protocol.run(s, lambda **kw: cls(alpha=s['alpha'], **kw), data, hyper(s['model'], data, overrides), protocol.code_version(files))


RESTART = 75      # mã thoát của tiến trình làm việc khi cần mở lại phiên CUDA


def lock_path(s):
    return protocol.path_of(s, '.khoa')


def worker(a):
    """Lặp: nhận một việc chưa ai làm (tạo file khóa) và chạy. Hết việc thì thoát"""
    import torch
    plan, load, no_memory = Plan(a), Loader(), 0
    while True:
        ready, waiting = plan.todo()
        failed = [s for s in ready if protocol.path_of(s, '.loi.txt').is_file()]
        free = [s for s in ready if s not in failed and not lock_path(s).exists()]
        if not free:
            busy = [s for s in ready if s not in failed]
            if not busy:        # chỉ còn việc đã lỗi, hoặc giai đoạn 2 không bao giờ chạy được vì giai đoạn 1 lỗi
                return
            time.sleep(10)
            continue
        s = free[0]
        lock = lock_path(s)
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(lock, 'x') as f:
                f.write(os.environ.get('DS317_WORKER', ''))
        except FileExistsError:
            continue
        name, wait = '{} | {}'.format(s['data'], protocol.run_id(s)), 0
        note('BẮT ĐẦU  ' + name)
        try:
            r = execute(s, load, a.overrides)
            note('XONG     {} | {:.1f} phút, {} epoch | MRR {} {:.4f}'.format(name, r['phut'], r['epochs_run'], 'val' if s['stage'] == 1 else 'TEST', r['metrics']['MRR']))
        except torch.cuda.OutOfMemoryError if a.parallel > 1 and no_memory < 5 else () as e:
            no_memory += 1          # các tiến trình khác đang chiếm GPU: chờ rồi thử lại, chạy tiếp từ điểm lưu gần nhất
            protocol.path_of(s, '.loi.txt').unlink(missing_ok=True)
            note('THIẾU BỘ NHỚ GPU  {} | thử lại sau 2 phút (lần {}/5)'.format(name, no_memory))
            wait = 120
        except torch.AcceleratorError as e:
            # Lỗi phần cứng/driver làm hỏng phiên CUDA: mọi phép tính sau đó đều lỗi, nên phải thoát để tiến trình chính mở phiên mới
            count = protocol.path_of(s, '.loi_gpu')
            tries = int(count.read_text()) + 1 if count.is_file() else 1
            count.write_text(str(tries))
            if tries < 3:
                protocol.path_of(s, '.loi.txt').unlink(missing_ok=True)
            note('LỖI GPU  {} | {} (lần {}/3)'.format(name, str(e).splitlines()[0], tries))
            lock.unlink(missing_ok=True)
            protocol.finish(RESTART)
        except Exception as e:      # ghi lại rồi chạy tiếp việc khác. Chi tiết ở nhat_ky/<tên>.log
            protocol.path_of(s, '.loi.txt').write_text('{}: {}'.format(type(e).__name__, e), encoding='utf-8')
            note('LỖI      {} | {}: {}'.format(name, type(e).__name__, str(e).splitlines()[0] if str(e) else ''))
        finally:
            lock.unlink(missing_ok=True)
        if wait:
            load.key = load.data = None
        gc.collect()                # Trainer và đồ thị tính toán tham chiếu vòng nên phải gom rác thì GPU mới được nhả
        torch.cuda.empty_cache()
        time.sleep(wait)


def launch(a):
    """Mở các tiến trình làm việc và trông chừng: tiến trình nào chết đột ngột thì ghi lỗi cho việc đang làm rồi mở lại"""
    plan = Plan(a)
    ready, _ = plan.todo()
    for data in a.data:         # việc lỗi ở lần chạy trước được thử lại; khóa cũ của lần bị ngắt được gỡ
        for kind in ('*.khoa', '*.loi.txt', '*.loi_gpu'):
            for f in (protocol.RESULTS / data / 'runs').glob(kind):
                f.unlink()
    note('===== {} | {} việc làm được ngay | {} tiến trình ====='.format(' '.join(sys.argv[1:]) or 'chạy tất cả', len(ready), a.parallel))
    if not ready:
        return
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=str(max(1, min(8, os.cpu_count() // a.parallel))))
    command = [sys.executable, '-W', 'ignore', str(Path(__file__).resolve()), '--worker', json.dumps(vars(a))]

    started = []

    def start():
        # Mã riêng thay cho PID: python.exe của venv trên Windows mở thêm một tiến trình con nên PID không khớp
        started.append('{}_{}'.format(os.getpid(), len(started)))
        p = subprocess.Popen(command, env=dict(env, DS317_WORKER=started[-1]), cwd=HERE)
        p.key = started[-1]
        return p
    alive = []
    try:
        for i in range(min(a.parallel, len(ready))):
            alive.append(start())
            time.sleep(3)       # khỏi cùng nạp dữ liệu một lúc
        while alive:
            time.sleep(2)
            for p in list(alive):
                if p.poll() is None:
                    continue
                alive.remove(p)
                if p.returncode == 0:
                    continue
                if p.returncode == RESTART:
                    alive.append(start())
                    continue
                for data in a.data:
                    for lock in (protocol.RESULTS / data / 'runs').glob('*.khoa'):
                        if lock.read_text() == p.key:
                            text = 'Tiến trình dừng đột ngột, mã {}'.format(p.returncode)
                            lock.with_name(lock.name[:-5] + '.loi.txt').write_text(text, encoding='utf-8')
                            note('LỖI      {} | {} | {}'.format(data, lock.name[:-5], text))
                            lock.unlink()
                            alive.append(start())
                            break
    except KeyboardInterrupt:
        for p in alive:
            p.terminate()
        note('Đã dừng. Gõ lại đúng lệnh vừa rồi để chạy tiếp.')
        raise SystemExit(1)


# ---------------------------------------------------------------- ước tính thời gian
def estimate(a):
    """Chạy thử từng model trên từng bộ vài chục bước, suy ra thời gian của toàn bộ thực nghiệm trên máy này"""
    import torch
    a.max_steps = a.max_steps or 30
    load, rows = Loader(), []
    # Đo song song: mở thêm các tiến trình làm đúng danh sách này cùng lúc để GPU bị chia sẻ như khi chạy thật
    others = [subprocess.Popen([sys.executable, '-W', 'ignore', str(Path(__file__).resolve()), '--worker', json.dumps(dict(vars(a), parallel=1))],
                               env=dict(os.environ, PYTHONIOENCODING='utf-8'), cwd=HERE, stdout=subprocess.DEVNULL) for _ in range(a.parallel - 1)]
    print('Máy: {}. {} tiến trình cùng lúc, mỗi model chạy thử {} bước.\n'.format(protocol.environment()['gpu'], a.parallel, a.max_steps))
    print('{:18} {:9} {:>8} {:>9} {:>9} {:>8} {:>8} {:>10}'.format('Bộ dữ liệu', 'Model', 'ms/bước', 'bước/ep', 'giây/ep', 'GPU GB', 'lần chạy', 'giờ'), flush=True)
    for data_name in a.data:
        for model in Plan(a).models(data_name):
            try:
                s = spec(data_name, model, 1, a.seeds[0], 0.5 if model == 'ST-GUGEN' else None, max_steps=a.max_steps)
                data = load(s)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                h = hyper(model, data, a.overrides)
                tr = trainer_class(model)(data=data, seed=a.seeds[0], hyper=h, max_steps=5, alpha=s['alpha'])
                tr.train_epoch()        # làm nóng: lần chạy đầu của mỗi phép tính trên GPU chậm hơn
                build = time.time() - t
                tr.max_steps = a.max_steps
                t = time.time()
                tr.train_epoch()
                step = (time.time() - t) / tr.steps
                tr.max_steps = 0
                t = time.time()
                tr.ranks()
                val = time.time() - t
            except Exception as e:
                print('{:18} {:9} LỖI {}: {}'.format(data_name, model, type(e).__name__, str(e).splitlines()[0] if str(e) else ''))
                continue
            epoch = step * tr.steps_per_epoch() + val
            e1 = min(h['epochs'], a.epochs_guess[0 if 'NYC' in data_name else 1] + h['patience'])
            n1 = len(a.seeds) * (len(a.alphas) if model == 'ST-GUGEN' else 1)
            hours = (n1 * e1 * epoch + len(a.seeds) * (e1 - h['patience']) * epoch * data.n_train_all / data.n_train) / 3600 / a.parallel
            gb = torch.cuda.max_memory_reserved() / 2 ** 30
            rows.append((data_name, model, hours, gb))
            print('{:18} {:9} {:8.0f} {:9d} {:9.1f} {:8.1f} {:8d} {:10.2f}'.format(data_name, model, step * 1000, tr.steps_per_epoch(), epoch, gb, n1 + len(a.seeds), hours), flush=True)
            del tr
            gc.collect()
    for p in others:
        p.terminate()
    total = sum(r[2] for r in rows)
    print('\nTổng với {} tiến trình: khoảng {:.1f} giờ. Giả định mỗi lần chạy đạt tốt nhất ở epoch {} (NYC), {} (Yelp) rồi dừng sớm;'
          '\nsố epoch thật chỉ biết khi chạy. Đổi giả định bằng --epochs_guess.'.format(a.parallel, total, *a.epochs_guess))


# ---------------------------------------------------------------- dùng lại model đã lưu
def restore(path, load=None):
    """Dựng lại Trainer từ một file .model.pt: .model là model đã học, .ranks() đo lại, .eval_batches() cho điểm từng POI"""
    import torch
    saved = torch.load(path, map_location='cpu', weights_only=False)
    s = saved['setup']
    data = (load or Loader())(s)
    if data.source != s['nguon']:
        raise ValueError('{}: model học trên dữ liệu khác với processed/ hiện tại'.format(path))
    tr = trainer_class(s['model'])(data=data, seed=s['seed'], hyper=s['hyper'], alpha=s['alpha'], saved=saved['model'])
    tr.model.load_state_dict(saved['model'])
    return tr, saved


def verify(a):
    """Model lưu ra phải cho lại đúng độ đo đã ghi. Trả về số file sai"""
    load, bad, n = Loader(), 0, 0
    for data in a.data:
        for model in Plan(a).models(data):
            for path in sorted((protocol.RESULTS / data / 'runs').glob(model + '_*.model.pt')):
                if ('_thu.' in path.name) != bool(a.max_steps):
                    continue
                tr, saved = restore(path, load)
                got, want = protocol.metrics(tr.ranks())['MRR'], saved['metrics']['MRR']
                ok = abs(got - want) < 2e-3 * max(want, 0.01) + 1e-5       # phép tính trên GPU không trùng khớp từng bit
                n, bad = n + 1, bad + (not ok)
                print('{}  {} | {}  MRR đã ghi {:.5f}, đo lại {:.5f}'.format('OK ' if ok else 'SAI', data, path.name, want, got), flush=True)
                del tr
                gc.collect()
    print('{} model, {} sai'.format(n, bad))
    return bad


# ---------------------------------------------------------------- bảng kết quả
def best_models(plan, data):
    """Mỗi model: lần chạy có MRR val cao nhất (chọn theo val, không theo test) và file model tương ứng"""
    rows = []
    for model in plan.models(data):
        alpha = plan.best_alpha(data) if model == 'ST-GUGEN' else None
        if model == 'ST-GUGEN' and alpha is None:
            continue
        runs = [(protocol.done(s), s) for s in plan.first(data, model, alpha)]
        if not all(r for r, _ in runs):
            continue
        r, s = max(runs, key=lambda x: x[0]['metrics']['MRR'])
        final = dict(s, stage=2)
        t = protocol.done(final)
        rows.append([model, '' if alpha is None else alpha, s['seed'], r['best_epoch'], '{:.4f}'.format(r['metrics']['MRR']), protocol.path_of(s, '.model.pt').name,
                     '{:.4f}'.format(t['metrics']['MRR']) if t else '', protocol.path_of(final, '.model.pt').name if t else ''])
    return rows


def report(a):
    plan, out = Plan(a), ['# Tổng hợp kết quả', '', 'Trung bình ± độ lệch chuẩn qua các seed {}. Đo trên test ở bước cuối mỗi quỹ đạo, xếp hạng trên toàn bộ POI.'.format(', '.join(map(str, a.seeds))), '']
    for data in a.data:
        folder = protocol.RESULTS / data
        if not folder.is_dir():
            continue
        test = {}
        for model in plan.models(data):
            two = plan.stage2(data, model)
            runs = [protocol.done(r) for r in two] if two else []
            if runs and all(runs):
                test[model if model != 'ST-GUGEN' else 'ST-GUGEN (α={:.1f})'.format(two[0]['alpha'])] = runs
        out += ['## ' + data, '']
        if test:
            table = [[m, r[0]['epochs_run']] + ['{:.4f} ± {:.4f}'.format(*protocol.mean_std(r, n)) for n in protocol.NAMES] for m, r in test.items()]
            protocol.write_csv(folder / 'bang_test.csv', ['model', 'so_epoch'] + list(protocol.NAMES), table)
            out += ['| Model | Số epoch | ' + ' | '.join(protocol.NAMES) + ' |', '|' + '---|' * (len(protocol.NAMES) + 2)]
            out += ['| ' + ' | '.join(map(str, row)) + ' |' for row in table] + ['']
        if 'ST-GUGEN' in a.model:
            grid = {al: [r for r in map(protocol.done, runs) if r] for al, runs in plan.grid(data).items()}
            if any(grid.values()):
                star = plan.best_alpha(data)
                table = [[al, len(r)] + ['{:.4f} ± {:.4f}'.format(*protocol.mean_std(r, n)) for n in protocol.NAMES] for al, r in grid.items() if r]
                protocol.write_csv(folder / 'rq2_luoi_alpha.csv', ['alpha', 'so_seed'] + list(protocol.NAMES), table)
                means = [protocol.mean_std(r, 'MRR') for r in grid.values() if r]
                spread, noise = max(m for m, _ in means) - min(m for m, _ in means), max(s for _, s in means)
                out += ['RQ2, lưới α trên val: α* = {}.'.format('chưa đủ ({}/{} lần chạy)'.format(sum(map(len, grid.values())), len(a.alphas) * len(a.seeds)) if star is None else star)
                        + (' **Chênh lệch giữa các α ({:.4f}) nhỏ hơn dao động giữa các seed ({:.4f}), chưa kết luận được α nào tốt hơn.**'.format(spread, noise) if star is not None and spread < noise else ''), '',
                        '| α | số seed | MRR val |', '|---|---|---|'] + ['| {} | {} | {} |'.format(r[0], r[1], r[-1]) for r in table] + ['']
        best = best_models(plan, data)
        if best:
            protocol.write_csv(folder / 'mo_hinh_tot_nhat.csv', ['model', 'alpha', 'seed', 'epoch', 'MRR_val', 'model_tot_nhat_tren_val', 'MRR_test', 'model_cuoi_train_val'], best)
            out += ['Model tốt nhất của từng loại, chọn theo MRR val (file trong `{}/runs/`).'.format(data), '',
                    '| Model | α | Seed | Epoch | MRR val | Model tốt nhất trên val | MRR test | Model cuối (train + val) |', '|' + '---|' * 8]
            out += ['| ' + ' | '.join(map(str, r)) + ' |' for r in best] + ['']
        ours = [m for m in test if m.startswith('ST-GUGEN')]
        pairs = [('GUGEN+S', 'GUGEN')] + [(o, m) for o in ours for m in test if m != o]
        rows = []
        for x, y in pairs:
            if x in test and y in test:
                c = protocol.compare(test[x], test[y])
                rows.append([x, y, '{:+.4f}'.format(c['diff']), '[{:+.4f}, {:+.4f}]'.format(c['low'], c['high']), c['ket_luan']])
        if rows:
            protocol.write_csv(folder / 'so_sanh.csv', ['A', 'B', 'MRR A - B', 'khoang_tin_cay_95', 'ket_luan'], rows)
            out += ['So sánh MRR trên test (paired bootstrap, khoảng tin cậy 95%). RQ1 = GUGEN+S so với GUGEN.', '', '| A | B | A − B | Khoảng tin cậy 95% | A so với B |', '|---|---|---|---|---|']
            out += ['| ' + ' | '.join(r) + ' |' for r in rows] + ['']
    protocol.write_runs_csv()
    (protocol.RESULTS / 'TONG_HOP.md').write_text('\n'.join(out), encoding='utf-8')
    print('\n'.join(out))


def value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', nargs='+', help='Các bộ dữ liệu. Mặc định: mọi bộ đã dựng')
    p.add_argument('--model', nargs='+', help='Các model, hoặc "basics" (RNN LSTM GRU), "tat_ca". Mặc định: tất cả trừ basics')
    p.add_argument('--seeds', type=int, nargs='+', default=list(protocol.SEEDS))
    p.add_argument('--alphas', type=float, nargs='+', default=list(ALPHAS))
    p.add_argument('--parallel', type=int, default=1, help='Số tiến trình chạy cùng lúc trên GPU')
    p.add_argument('--set', nargs='+', default=[], metavar='MODEL.tham_số=giá_trị', help='Đổi siêu tham số, ví dụ ST-GUGEN.batch_size=32 hoặc patience=5 (mọi model)')
    p.add_argument('--max_steps', type=int, default=0, help='Chạy thử: mỗi epoch chỉ chạy bấy nhiêu batch, kết quả có đuôi _thu')
    p.add_argument('--estimate', action='store_true')
    p.add_argument('--epochs_guess', type=int, nargs=2, default=(15, 5), metavar=('NYC', 'YELP'), help='Cho --estimate: epoch tốt nhất giả định')
    p.add_argument('--report', action='store_true')
    p.add_argument('--stage1_only', action='store_true', help='Chỉ chạy giai đoạn 1. Dùng khi chia lưới alpha cho nhiều máy; gộp results/ rồi chạy lại không có tùy chọn này')
    p.add_argument('--verify', action='store_true', help='Nạp lại các model đã lưu và đo lại')
    p.add_argument('--redo', action='store_true', help='Chạy lại các model và seed đã chọn')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        a = argparse.Namespace(**json.loads(a.worker))
        (estimate if a.estimate else worker)(a)
        return
    known = datasets()
    if not known:
        sys.exit('Chưa có dữ liệu. Hãy chạy: python prepare_data.py')
    a.data = a.data or known
    if set(a.data) - set(known):
        sys.exit('Không có bộ {}. Các bộ đã dựng: {}'.format(', '.join(set(a.data) - set(known)), ', '.join(known)))
    names = a.model or [m for m in MODELS if m not in BASICS]
    a.model = [m for m in MODELS if m in names or 'tat_ca' in names or ('basics' in names and m in BASICS)]
    if not a.model or set(names) - set(MODELS) - {'basics', 'tat_ca'}:
        sys.exit('Tên model sai. Các model: ' + ', '.join(MODELS))
    a.alphas = sorted({round(x, 2) for x in a.alphas})
    a.overrides = {}
    for item in getattr(a, 'set'):
        key, sep, text = item.partition('=')
        if not sep:
            sys.exit('--set cần dạng MODEL.tham_số=giá_trị, nhận được: ' + item)
        a.overrides[key] = value(text)
    check_overrides(a.model, {m: hyper(m, Size(a.data[0]), {}) for m in a.model}, a.overrides)
    a.stamp = time.strftime('%Y%m%d_%H%M%S')
    if a.estimate:
        estimate(a)
        return
    if a.verify:
        if verify(a):
            protocol.finish(1)
        return
    if not a.report:
        if a.redo:
            set_aside(a)
        bad = mismatched(a)
        if bad:
            for s, why in bad[:10]:
                print('  {} | {}: {}'.format(s['data'], protocol.run_id(s), why))
            sys.exit('{} kết quả đã có dùng cấu hình khác với lệnh này (ở trên là {} cái đầu). Gõ lại lệnh với đúng --set như trước, hoặc thêm --redo để chạy lại.'
                     .format(len(bad), min(10, len(bad))))
        launch(a)
        if a.stage1_only:
            print('Xong phần giai đoạn 1 của máy này. Gộp thư mục results/ của các máy lại rồi chạy lệnh không có --stage1_only để chọn alpha* và đo test.')
            return
    report(a)


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')
    main()
    protocol.finish()
