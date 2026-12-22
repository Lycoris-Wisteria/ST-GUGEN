"""Giao thức chung cho MỌI model: seed, độ đo, vòng train, nhật ký, lưu và tổng hợp kết quả.

Mỗi lần chạy là một bộ (dữ liệu, model, alpha, giai đoạn, seed):
    Giai đoạn 1: học trên train, sau mỗi epoch đo trên val, dừng sớm theo MRR. Lấy ra số epoch tốt nhất.
    Giai đoạn 2: học lại từ đầu trên train + val với số epoch cố định, đo test đúng MỘT lần.
Mỗi lần chạy ghi vào results/<dữ liệu>/:
    runs/<tên>.json          cấu hình, môi trường, độ đo, diễn biến từng epoch
    runs/<tên>.model.pt      giai đoạn 1: model ở epoch có MRR val cao nhất; giai đoạn 2: model cuối, dùng để đo test
    runs/<tên>.ranks.npy     (giai đoạn 2) hạng của POI đúng ở từng mẫu test
    runs/<tên>.dang_chay.pt  điểm lưu để chạy tiếp khi bị ngắt, tự xóa khi xong
    nhat_ky/<tên>.log        nhật ký
"""
import csv
import ctypes
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT / 'processed'
RESULTS = PROJECT / 'results'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
KS = (5, 10, 20)
SEEDS = (42, 43, 44)
CHECKPOINT_MINUTES = 10     # lần chạy lâu hơn mức này thì lưu lại giữa chừng để chạy tiếp được khi bị ngắt

torch.set_float32_matmul_precision('high')      # nhân ma trận bằng TF32: nhanh hơn 2-3 lần, sai số tương đối khoảng 1e-3


# ---------------------------------------------------------------- độ đo
def rank(score, target):
    """Hạng (từ 1) của POI đúng trong TOÀN BỘ POI. score (B, số POI + 1), cột 0 là ô đệm nên bị loại.
    Hòa điểm thì lấy hạng xấu nhất: model cho mọi POI cùng một điểm phải bị coi là kém, không phải hạng 1"""
    score = score.float()
    score[:, 0] = float('-inf')
    right = score.gather(1, target[:, None])
    if not torch.isfinite(right).all():         # so sánh với NaN luôn False -> hạng sai mà không báo lỗi
        raise FloatingPointError('Đầu ra model là NaN/inf khi đánh giá')
    return (score >= right).sum(1)


def metrics(ranks):
    """Trung bình trên từng mẫu. Mỗi mẫu có đúng một POI đúng nên AP@K = 1/hạng nếu hạng <= K, ngược lại 0"""
    ranks = np.asarray(ranks, dtype=np.float64)
    out = {'ACC@{}'.format(k): float((ranks <= k).mean()) for k in KS}
    out.update({'MAP@{}'.format(k): float(((ranks <= k) / ranks).mean()) for k in KS})
    out['MRR'] = float((1 / ranks).mean())
    return out


NAMES = tuple(metrics([1]))


def short(m):
    return '  '.join('{} {:.4f}'.format(k, m[k]) for k in NAMES)


# ---------------------------------------------------------------- lớp cha của mọi model
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Trainer:
    """Lớp con cài:
        hyper(data)      (staticmethod) siêu tham số, gồm epochs và patience
        build()          dựng self.model, self.optimizer và nếu cần self.scheduler
        batches()        các batch train
        loss(batch)      loss của một batch
        eval_batches()   (điểm (B, số POI + 1), POI đúng (B,)) theo đúng thứ tự mẫu của data
    """
    replays_lr = False      # True: learning rate phụ thuộc val, nên giai đoạn 2 dùng lại lịch của giai đoạn 1 cùng seed

    def __init__(self, data, seed, hyper, max_steps=0, **options):
        self.data, self.hp, self.max_steps, self.options = data, SimpleNamespace(**hyper), max_steps, options
        self.scheduler = None
        set_seed(seed)
        self.generator = torch.Generator().manual_seed(seed)        # thứ tự batch
        self.build()

    def limited(self, batches):
        """Chỉ lấy max_steps batch đầu khi chạy thử"""
        for i, batch in enumerate(batches, 1):
            yield batch
            if i == self.max_steps:
                break

    def train_epoch(self):
        self.model.train()
        total, n = 0.0, 0
        for batch in self.limited(self.batches()):
            loss = self.loss(batch)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            total, n = total + loss.detach(), n + 1
        total = float(total)
        if not np.isfinite(total):
            raise FloatingPointError('Loss là NaN/inf')
        self.steps = n
        return total / n

    @torch.no_grad()
    def ranks(self):
        self.model.eval()
        return torch.cat([rank(score, target) for score, target in self.eval_batches()]).cpu().numpy()

    def steps_per_epoch(self):
        return -(-self.data.n_train // self.hp.batch_size)

    def end_epoch(self, val):
        """Giảm learning rate. val: độ đo trên val, None ở giai đoạn 2"""
        if self.scheduler is not None:
            self.scheduler.step()

    def set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group['lr'] = lr

    def state(self):
        out = {k: v.state_dict() for k, v in vars(self).items() if hasattr(v, 'state_dict')}
        return dict(out, generator=self.generator.get_state(), rng=torch.get_rng_state(), numpy=np.random.get_state(),
                    cuda=torch.cuda.get_rng_state_all() if DEVICE.type == 'cuda' else [])

    def load_state(self, state):
        for k, v in vars(self).items():
            if hasattr(v, 'state_dict'):
                v.load_state_dict(state[k])
        self.generator.set_state(state['generator'].cpu())
        torch.set_rng_state(state['rng'].cpu())
        np.random.set_state(state['numpy'])
        if state['cuda']:       # dropout trên GPU dùng bộ sinh số riêng
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save(obj, path):
    """Ghi ra file tạm rồi mới đổi tên: mất điện giữa chừng không để lại file hỏng"""
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def on_cpu(state_dict):
    return {k: v.detach().to('cpu', copy=True) for k, v in state_dict.items()}


def load_code(path, **stubs):
    """Nạp một file .py dưới tên riêng, vì các repo gốc trùng tên file (model.py, utils.py).
    stubs: thay cho các module mà file đó import nhưng phần được dùng không cần tới"""
    path = PROJECT / path
    name = 'code_' + hashlib.md5(str(path).encode()).hexdigest()[:8]
    if name in sys.modules:
        return sys.modules[name]
    before = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for k, v in before.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    sys.modules[name] = module
    return module


# ---------------------------------------------------------------- một lần chạy
def run_id(spec):
    parts = [spec['model']] + (['a{:.1f}'.format(spec['alpha'])] if spec['alpha'] is not None else [])
    parts += ['gd{}'.format(spec['stage']), 'seed{}'.format(spec['seed'])]
    return '_'.join(parts + (['thu'] if spec['max_steps'] else []))         # "thu" = chạy thử, không lẫn với kết quả thật


def path_of(spec, suffix='.json'):
    return RESULTS / spec['data'] / 'runs' / (run_id(spec) + suffix)


def done(spec):
    """Kết quả đã có của lần chạy này, None nếu chưa có"""
    path = path_of(spec)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def environment():
    """Môi trường chạy, ghi vào mỗi kết quả"""
    driver = ''
    if DEVICE.type == 'cuda':
        try:
            driver = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    return dict(python=platform.python_version(), he_dieu_hanh=platform.platform(), torch=torch.__version__, numpy=np.__version__,
                gpu=torch.cuda.get_device_name() if DEVICE.type == 'cuda' else 'cpu', driver=driver, cuda=torch.version.cuda)


def code_version(files):
    """Dấu vân tay của code đã dùng (dự án không dùng git nên không có mã commit)"""
    h = hashlib.md5()
    for f in sorted(files):
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:10]


def run(spec, make, data, hyper, code=''):
    """spec: data, model, alpha, stage, seed, epochs (giai đoạn 2), max_steps. make(**kw) dựng Trainer.
    Có kết quả rồi thì trả về luôn"""
    if (spec['stage'] == 2) != (spec['epochs'] is not None):
        raise ValueError('Giai đoạn 2 cần số epoch cố định, giai đoạn 1 thì không')
    setup = json.loads(json.dumps(dict(spec, hyper=hyper, n_train=data.n_train, n_eval=data.n_eval, nguon=data.source)))
    old = done(spec)
    if old:
        if old['setup'] != setup:
            raise RuntimeError('{} đã có kết quả nhưng với cấu hình hoặc dữ liệu khác. Thêm --redo để chạy lại.'.format(path_of(spec)))
        return old
    rid, path, ckpt = run_id(spec), path_of(spec), path_of(spec, '.dang_chay.pt')
    log_path = RESULTS / spec['data'] / 'nhat_ky' / (rid + '.log')
    for p in (path, log_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    env, start = environment(), time.time()
    if DEVICE.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    with open(log_path, 'a', encoding='utf-8') as f:
        def log(text):
            f.write('{} {}\n'.format(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), text))
            f.flush()
        log('===== {} | {} ====='.format(spec['data'], rid))
        log('Môi trường: ' + json.dumps(env, ensure_ascii=False))
        log('Cấu hình: ' + json.dumps(setup, ensure_ascii=False))
        try:
            state = dict(epoch=0, best_epoch=0, best=None, best_model=None, history=[], seconds=0.0)
            saved = torch.load(ckpt, map_location=DEVICE, weights_only=False) if ckpt.is_file() else None
            if saved and saved['setup'] != setup:
                saved = None
            trainer = make(data=data, seed=spec['seed'], hyper=hyper, max_steps=spec['max_steps'], saved=saved and saved['trainer']['model'])
            if saved:
                trainer.load_state(saved['trainer'])
                state = saved['state']
                if state['best_model']:
                    state['best_model'] = on_cpu(state['best_model'])       # để ở RAM, không chiếm GPU
                log('Chạy tiếp từ epoch {}'.format(state['epoch'] + 1))
                saved = None
            log('Số tham số: {:,}'.format(sum(p.numel() for p in trainer.model.parameters())))
            lrs = [h['lr'] for h in done(dict(spec, stage=1, epochs=None))['history']] if trainer.replays_lr and spec['stage'] == 2 else None
            last, saved_at = spec['epochs'] or hyper['epochs'], time.time()
            while state['epoch'] < last:
                if spec['stage'] == 1 and hyper['patience'] and state['epoch'] - state['best_epoch'] >= hyper['patience']:
                    log('Dừng sớm: MRR val không tăng trong {} epoch'.format(hyper['patience']))
                    break
                t = time.time()
                epoch = state['epoch'] = state['epoch'] + 1             # đếm từ 1
                if lrs:
                    trainer.set_lr(lrs[min(epoch, len(lrs)) - 1])
                row = dict(epoch=epoch, lr=trainer.optimizer.param_groups[0]['lr'], loss=trainer.train_epoch())
                row['ms_buoc'] = round((time.time() - t) / trainer.steps * 1000, 1)
                val = None
                if spec['stage'] == 1:
                    val = metrics(trainer.ranks())
                    row.update(val)
                    if state['best'] is None or row['MRR'] > state['best']['MRR']:
                        state['best'], state['best_epoch'], state['best_model'] = val, epoch, on_cpu(trainer.model.state_dict())
                if not lrs:
                    trainer.end_epoch(val)
                state['history'].append(row)
                state['seconds'] += time.time() - t
                log('epoch {}: loss {:.4f}  lr {:.2g}  {}  ({:.1f} giây)'.format(epoch, row['loss'], row['lr'], short(row) if val else '', time.time() - t))
                if time.time() - saved_at > CHECKPOINT_MINUTES * 60:
                    save(dict(setup=setup, trainer=trainer.state(), state=state), ckpt)
                    saved_at = time.time()
            if spec['stage'] == 1:
                result, weights, at = state['best'], state['best_model'], state['best_epoch']
            else:
                ranks = trainer.ranks()
                np.save(path_of(spec, '.ranks.npy'), ranks.astype(np.int32))
                result, weights, at = metrics(ranks), on_cpu(trainer.model.state_dict()), state['epoch']
            save(dict(setup=setup, model=weights, epoch=at, metrics=result, code=code), path_of(spec, '.model.pt'))
            log('Đã lưu model ở epoch {}: {}'.format(at, path_of(spec, '.model.pt').name))
        except Exception as e:
            log('LỖI:\n' + traceback.format_exc())
            path_of(spec, '.loi.txt').write_text('{}: {}'.format(type(e).__name__, e), encoding='utf-8')
            raise
        out = dict(setup=setup, metrics=result, best_epoch=state['best_epoch'] or None, epochs_run=state['epoch'],
                   phut=round((time.time() - start) / 60, 2), gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if DEVICE.type == 'cuda' else None,
                   code=code, moi_truong=env, xong_luc=datetime.datetime.now().isoformat(timespec='seconds'), history=state['history'])
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
        for leftover in (ckpt, path_of(spec, '.loi.txt'), path_of(spec, '.loi_gpu')):
            leftover.unlink(missing_ok=True)
        log('KẾT QUẢ {}: {}  | {:.1f} phút'.format('val (epoch {})'.format(state['best_epoch']) if spec['stage'] == 1 else 'TEST', short(result), out['phut']))
    return out


def finish(code=0):
    """Kết thúc tiến trình với mã `code`. PyTorch trên Windows crash lúc thoát (0xC0000409) nếu đã train GRU nhiều lớp có dropout trên GPU,
    dù mọi kết quả đã ghi xong. Crash nằm ở bước gỡ thư viện CUDA nên phải dừng tiến trình trực tiếp"""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == 'nt':
        ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), code)
    sys.exit(code)


# ---------------------------------------------------------------- tổng hợp
def median_epoch(runs):
    """Số epoch của giai đoạn 2 = trung vị số epoch tốt nhất của các seed ở giai đoạn 1"""
    return max(1, round(statistics.median(r['best_epoch'] for r in runs)))


def mean_std(runs, name):
    v = [r['metrics'][name] for r in runs]
    return statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0


def compare(runs_a, runs_b, n_boot=2000):
    """Paired bootstrap hai tầng cho chênh lệch MRR trên test của A so với B, ghép cặp theo seed và theo mẫu test.
    Lấy mẫu lại cả seed: nếu chỉ lấy lại mẫu test thì dao động do khởi tạo dễ bị nhầm thành cải thiện thật"""
    a, b = (np.stack([np.load(path_of(r['setup'], '.ranks.npy')) for r in runs]) for runs in (runs_a, runs_b))
    diff = 1 / a - 1 / b                                    # (số seed, số mẫu test)
    s, n = diff.shape
    rng = np.random.default_rng(0)
    boot = np.array([diff[rng.integers(s, size=s)].mean(0)[rng.integers(n, size=n)].mean() for _ in range(n_boot)])
    low, high = np.percentile(boot, [2.5, 97.5])
    return dict(diff=float(diff.mean()), low=float(low), high=float(high), n_seed=s,
                ket_luan='cao hơn' if low > 0 else 'thấp hơn' if high < 0 else 'chưa phân biệt được')


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:        # utf-8-sig: Excel đọc đúng tiếng Việt
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_runs_csv():
    """results/runs.csv: mỗi lần chạy thật một dòng, kể cả lần bị lỗi. Dựng lại từ các file kết quả nên không bao giờ trùng dòng"""
    rows = []
    for path in sorted(RESULTS.glob('*/runs/*.json')):
        r = json.loads(path.read_text(encoding='utf-8'))
        s = r['setup']
        if not s['max_steps']:
            rows.append([path.stem, r['code'], s['data'], s['model'], s['alpha'], s['seed'], s['stage'], r['best_epoch'], r['epochs_run']]
                        + [round(r['metrics'][n], 6) for n in NAMES] + [r['phut'], r['moi_truong']['gpu'], r['xong_luc'], ''])
    for path in sorted(RESULTS.glob('*/runs/*.loi.txt')):
        if '_thu' not in path.name:
            rows.append([path.name[:-8], '', path.parts[-3]] + [''] * (6 + len(NAMES) + 3) + [path.read_text(encoding='utf-8')])
    write_csv(RESULTS / 'runs.csv', ['run_id', 'code', 'dataset', 'model', 'alpha', 'seed', 'stage', 'best_epoch', 'epochs'] + list(NAMES)
              + ['phut', 'GPU', 'xong_luc', 'loi'], rows)
