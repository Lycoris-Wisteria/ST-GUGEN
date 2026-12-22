"""baseline_lstm.py: Baseline LSTM cho bài toán Next POI Recommendation (để so sánh với ST-GUGEN).

Mô hình
    Mỗi check-in được nhúng thành [Emb_u | Emb_v | Emb_c | Emb_hour | Emb_week]
    -> LSTM nhiều lớp -> Linear ra (poi_len + 1) lớp (lớp 0 là padding).
    Baseline chỉ học sở thích ngắn hạn trong quỹ đạo: không dùng đồ thị, tọa độ GPS hay sentiment.

Cấu hình
    Mọi siêu tham số nằm trong baseline_config.json (cạnh file này), dùng chung cho cả 3 file baseline_*.py.
    Tham số dòng lệnh ghi đè giá trị trong file. Xem danh sách tham số và giá trị đang dùng: python baseline_lstm.py -h

Giao thức giống train_model_v1.py của ST-GUGEN để so sánh công bằng
    - Đọc CÙNG dữ liệu đã tiền xử lý: <root>/<data_name>/poi_data/{train,val,test}_data.pkl
      (mỗi quỹ đạo 24h là một mảng L x F; cột 0 = user, 1 = POI, 2 = category, cột áp chót = giờ, cột cuối = thứ),
      nên dùng chung quỹ đạo, cách chia 80/10/10 và không gian nhãn với ST-GUGEN.
    - x = quỹ đạo[:-1], y = POI của quỹ đạo[1:]; loss CrossEntropy trên mọi bước (bỏ nhãn 0 = padding).
    - Adam, StepLR, số epoch, batch size lấy từ file cấu hình (mặc định theo Kịch bản thực nghiệm).
    - Chọn epoch tốt nhất theo MRR trên VAL -> nạp lại checkpoint -> đo TEST đúng một lần ở bước cuối mỗi quỹ đạo.
    - Độ đo: ACC@K, MAP@K (= 1/rank nếu rank <= K, ngược lại 0), MRR (trên toàn bộ danh sách xếp hạng).

Cách chạy (đứng ở thư mục chứa ./processed, hoặc truyền --root):
    python baseline_lstm.py                                   # chạy mọi seed trong file cấu hình
    python baseline_lstm.py --root "D:/data/processed" --seeds 1
Kết quả trong <out_dir>/results/:
    <data_name>_<tag>_seed<seed>.json   kết quả từng seed
    <data_name>_<tag>_summary.json      mean ± std qua các seed
    summary_baselines.csv               mỗi lần chạy một dòng, gom chung cả 3 baseline
"""
import os
import sys
import csv
import json
import time
import pickle
import random
import logging
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data

MODEL_NAME = 'LSTM'   # 3 file baseline chỉ khác nhau ở tên này: lớp hồi quy là getattr(nn, MODEL_NAME)
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baseline_config.json')
NOT_IN_CONFIG = {'help', 'config', 'tag'}   # các tham số chỉ truyền qua dòng lệnh


def build_parser():
    p = argparse.ArgumentParser(description='Baseline {} cho Next POI Recommendation'.format(MODEL_NAME),
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config', type=str, default=CONFIG_PATH, help='File cấu hình chung (JSON)')
    p.add_argument('--tag', type=str, default=None, help='Tiền tố tên lần chạy; mặc định baseline_<model>')
    # Mọi tham số dưới đây lấy giá trị mặc định từ file cấu hình
    # Dữ liệu
    p.add_argument('--data_name', type=str, help='Tên bộ dữ liệu (thư mục con trong --root)')
    p.add_argument('--root', type=str, help='Thư mục processed giống ST-GUGEN')
    p.add_argument('--poi_len', type=int, help='Số POI; null = POI id lớn nhất trong dữ liệu')
    p.add_argument('--user_len', type=int, help='Số user; null = suy ra từ dữ liệu')
    p.add_argument('--cat_len', type=int, help='Số category; null = suy ra từ dữ liệu')
    # Kiến trúc
    p.add_argument('--embed_size_user', type=int, help='Chiều embedding user')
    p.add_argument('--embed_size_poi', type=int, help='Chiều embedding POI')
    p.add_argument('--embed_size_cat', type=int, help='Chiều embedding category')
    p.add_argument('--embed_size_hour', type=int, help='Chiều embedding giờ trong ngày')
    p.add_argument('--embed_size_week', type=int, help='Chiều embedding thứ trong tuần')
    p.add_argument('--hid_dim', type=int, help='Kích thước hidden layer')
    p.add_argument('--rnn_layers', type=int, help='Số hidden layer')
    p.add_argument('--dropout', type=float, help='Dropout giữa các lớp hồi quy')
    # Huấn luyện
    p.add_argument('--epochs', type=int, help='Số epoch tối đa')
    p.add_argument('--batch_size', type=int, help='Batch size')
    p.add_argument('--lr', type=float, help='Learning rate ban đầu')
    p.add_argument('--lr_step', type=int, help='Giảm lr sau mỗi bao nhiêu epoch')
    p.add_argument('--lr_gamma', type=float, help='Hệ số giảm lr')
    p.add_argument('--weight_decay', type=float, help='Weight decay')
    p.add_argument('--clip', type=float, help='Giới hạn norm gradient; 0 = tắt (giống ST-GUGEN)')
    p.add_argument('--patience', type=int, help='Dừng sớm nếu MRR val không tăng sau N epoch; 0 = tắt, chạy đủ --epochs như ST-GUGEN')
    p.add_argument('--ks', type=int, nargs='+', help='Các giá trị K của ACC@K và MAP@K')
    p.add_argument('--seeds', '--seed', dest='seeds', type=int, nargs='+', help='Các random seed; mỗi seed train + test một lần')
    p.add_argument('--gpu_num', type=int, help='GPU dùng để train')
    p.add_argument('--out_dir', type=str, help='Nơi tạo các thư mục results/, model/, run_log/')
    return p


def parse_args():
    # Đọc --config trước để lấy file cấu hình, sau đó mới parse đầy đủ (dòng lệnh ghi đè file)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=str, default=CONFIG_PATH)
    path = pre.parse_known_args()[0].config
    parser = build_parser()
    if not os.path.isfile(path):
        parser.error('Không thấy file cấu hình: ' + path)
    with open(path, encoding='utf-8') as f:
        cfg = {k: v for k, v in json.load(f).items() if not k.startswith('_')}
    keys = {a.dest for a in parser._actions} - NOT_IN_CONFIG
    unknown, missing = sorted(set(cfg) - keys), sorted(keys - set(cfg))
    if unknown or missing:
        parser.error('File cấu hình {} sai khóa. Thừa: {}. Thiếu: {}'.format(path, unknown, missing))
    parser.set_defaults(**cfg)
    a = parser.parse_args()
    a.ks = sorted(set(a.ks))
    if a.epochs < 1 or not a.seeds:
        parser.error('epochs phải >= 1 và cần ít nhất một seed')
    return a


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class TrajectoryDataset(data.Dataset):
    """Đọc <split>_data.pkl của ST-GUGEN, chỉ giữ 5 cột cần cho baseline: user, POI, category, giờ, thứ"""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError('Không thấy file dữ liệu: ' + path)
        with open(path, 'rb') as f:
            raw = pickle.load(f)
        self.samples = []
        skipped = 0
        for traj in raw:
            # Ép kiểu giống ST-GUGEN: torch.Tensor (float32) rồi .int() (cắt phần thập phân)
            arr = np.asarray(traj, dtype=np.float32)
            # Cần ít nhất 2 check-in: 1 làm đầu vào, 1 làm nhãn
            if arr.ndim != 2 or arr.shape[0] < 2:
                skipped += 1
                continue
            self.samples.append(torch.from_numpy(arr[:, [0, 1, 2, -2, -1]].astype(np.int64)))
        if not self.samples:
            raise ValueError('Không có quỹ đạo hợp lệ trong ' + path)
        if skipped:
            print('[{}] bỏ {} quỹ đạo có ít hơn 2 check-in'.format(os.path.basename(path), skipped))

    def __getitem__(self, index):
        s = self.samples[index]
        return s[:-1], s[1:, 1]

    def __len__(self):
        return len(self.samples)

    def id_range(self):
        allv = torch.cat(self.samples, dim=0)
        return allv.max(dim=0).values.tolist(), allv.min(dim=0).values.tolist()


def collate_fn(batch):
    """Đệm các quỹ đạo về cùng độ dài. Vị trí đệm có nhãn 0 nên bị CrossEntropy bỏ qua;
    mạng hồi quy một chiều nên phần đệm ở cuối không ảnh hưởng đầu ra tại các vị trí thật."""
    xs, ys = zip(*batch)
    lengths = torch.as_tensor([len(x) for x in xs], dtype=torch.long)
    b, lmax = len(batch), int(lengths.max())
    x = torch.zeros(b, lmax, xs[0].shape[1], dtype=torch.long)
    y = torch.zeros(b, lmax, dtype=torch.long)
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        x[i, :len(xi)] = xi
        y[i, :len(yi)] = yi
    return x, y, lengths


class RecurrentPOIModel(nn.Module):
    def __init__(self, user_len, poi_len, cat_len, a):
        super(RecurrentPOIModel, self).__init__()
        self.embed_user = nn.Embedding(user_len + 1, a.embed_size_user)
        self.embed_poi = nn.Embedding(poi_len + 1, a.embed_size_poi)
        self.embed_cat = nn.Embedding(cat_len + 1, a.embed_size_cat)
        self.embed_hour = nn.Embedding(24, a.embed_size_hour)
        self.embed_week = nn.Embedding(7, a.embed_size_week)
        in_dim = a.embed_size_user + a.embed_size_poi + a.embed_size_cat + a.embed_size_hour + a.embed_size_week
        rnn_cls = getattr(nn, MODEL_NAME)
        self.rnn = rnn_cls(in_dim, a.hid_dim, a.rnn_layers, batch_first=True,
                           dropout=a.dropout if a.rnn_layers > 1 else 0.0)
        self.fc = nn.Linear(a.hid_dim, poi_len + 1)

    def forward(self, x):
        # x: B x L x 5 (user, POI, category, giờ, thứ) -> logits: B x L x (poi_len + 1)
        emb = torch.cat((self.embed_user(x[:, :, 0]), self.embed_poi(x[:, :, 1]), self.embed_cat(x[:, :, 2]),
                         self.embed_hour(x[:, :, 3]), self.embed_week(x[:, :, 4])), dim=2)
        out, _ = self.rnn(emb)
        return self.fc(out)


def load_datasets():
    """Đọc 3 tập một lần (dùng lại cho mọi seed), kiểm tra miền giá trị và suy ra kích thước từ điển"""
    folder = os.path.join(args.root, args.data_name, 'poi_data')
    sets = {s: TrajectoryDataset(os.path.join(folder, '{}_data.pkl'.format(s))) for s in ('train', 'val', 'test')}
    maxs, mins = zip(*(ds.id_range() for ds in sets.values()))
    mx = [max(col) for col in zip(*maxs)]
    mn = [min(col) for col in zip(*mins)]
    if mn[3] < 0 or mx[3] > 23:
        raise ValueError('Cột giờ (áp chót) phải trong [0, 23], đang là [{}, {}]'.format(mn[3], mx[3]))
    if mn[4] < 0 or mx[4] > 6:
        raise ValueError('Cột thứ (cuối) phải trong [0, 6], đang là [{}, {}]'.format(mn[4], mx[4]))
    if min(mn[:3]) < 0:
        raise ValueError('user/POI/category id không được âm')
    if mn[1] == 0:
        log('CẢNH BÁO: có POI id = 0, nhưng lớp 0 là padding nên các check-in này bị bỏ qua khi tính loss/độ đo')
    sizes = {}
    for name, col in (('user_len', 0), ('poi_len', 1), ('cat_len', 2)):
        given = getattr(args, name)
        if given is not None and given < mx[col]:
            raise ValueError('{}={} nhỏ hơn id lớn nhất trong dữ liệu ({})'.format(name, given, mx[col]))
        sizes[name] = given if given is not None else mx[col]
    log('Quỹ đạo train/val/test: {}/{}/{} | user_len={user_len} poi_len={poi_len} cat_len={cat_len}'.format(
        len(sets['train']), len(sets['val']), len(sets['test']), **sizes))
    return sets, sizes


def make_loaders(sets, seed):
    # Train: shuffle có seed để tái lập được; val/test: giữ nguyên thứ tự
    g = torch.Generator()
    g.manual_seed(seed)
    return {
        'train': data.DataLoader(sets['train'], batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, generator=g),
        'val': data.DataLoader(sets['val'], batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn),
        'test': data.DataLoader(sets['test'], batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn),
    }


@torch.no_grad()
def evaluate(title, loader, model, criterion):
    """ACC@K, MAP@K, MRR ở bước cuối của mỗi quỹ đạo, cộng dồn theo mẫu rồi chia tổng số mẫu (giống ST-GUGEN)"""
    model.eval()
    hits = {k: 0.0 for k in args.ks}
    ap = {k: 0.0 for k in args.ks}
    rr, n, loss_sum = 0.0, 0, 0.0
    for x, y, lengths in loader:
        x, y = x.to(device), y.to(device)
        y_pred = model(x)
        b = len(lengths)
        loss_sum += criterion(y_pred.transpose(1, 2), y).item() * b
        idx = torch.arange(b, device=device)
        last = (lengths - 1).to(device)
        logits = y_pred[idx, last].clone()
        logits[:, 0] = float('-inf')                       # lớp 0 là padding, không tham gia xếp hạng
        target = y[idx, last]
        target_score = logits.gather(1, target[:, None])
        rank = (logits > target_score).sum(dim=1) + 1      # hạng 1-based của POI đích
        rank_f = rank.float()
        rr += (1.0 / rank_f).sum().item()
        for k in args.ks:
            hit = rank <= k
            hits[k] += hit.sum().item()
            ap[k] += (hit.float() / rank_f).sum().item()
        n += b
    res = {'loss': loss_sum / n, 'mrr': rr / n}
    for k in args.ks:
        res['acc@{}'.format(k)] = hits[k] / n
    for k in args.ks:
        res['map@{}'.format(k)] = ap[k] / n
    log('{}: '.format(title) + '  '.join('{}:{:.4f}'.format(k, v) for k, v in res.items()))
    return res


def train(sets, sizes, seed, tag):
    """Train + đánh giá với một seed; trả về dict kết quả của lần chạy"""
    set_seed(seed)
    loaders = make_loaders(sets, seed)
    model = RecurrentPOIModel(sizes['user_len'], sizes['poi_len'], sizes['cat_len'], args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log('Model {}: {:,} tham số'.format(MODEL_NAME, n_params))
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step_lr = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    ckpt = os.path.join(args.out_dir, 'model', '{}_{}.pt'.format(args.data_name, tag))
    best_mrr, best_epoch = -1.0, -1
    n_steps = len(loaders['train'])
    for epoch in range(args.epochs):
        model.train()
        t0, loss_sum, n_batches = time.time(), 0.0, 0
        for step, (x, y, _) in enumerate(loaders['train'], 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x).transpose(1, 2), y)
            loss.backward()
            if args.clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1
            if step % 50 == 0 or step == n_steps:
                sys.stdout.write('\rEpoch {} | step {}/{} | loss {:.4f}'.format(epoch, step, n_steps, loss_sum / n_batches))
                sys.stdout.flush()
        print()
        log('Epoch {} | train loss {:.4f} | lr {:.6f} | {:.1f}s'.format(
            epoch, loss_sum / max(n_batches, 1), optimizer.param_groups[0]['lr'], time.time() - t0))
        # Chọn epoch theo MRR trên VAL (không dùng test để chọn)
        val_res = evaluate('VAL epoch {}'.format(epoch), loaders['val'], model, criterion)
        if val_res['mrr'] > best_mrr:
            best_mrr, best_epoch = val_res['mrr'], epoch
            torch.save(model.state_dict(), ckpt)
        step_lr.step()
        if args.patience > 0 and epoch - best_epoch >= args.patience:
            log('Dừng sớm: MRR val không tăng sau {} epoch'.format(args.patience))
            break

    # Nạp lại checkpoint tốt nhất theo val rồi đo test đúng một lần
    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_res = evaluate('TEST (best epoch {})'.format(best_epoch), loaders['test'], model, criterion)
    run = {'data_name': args.data_name, 'model': MODEL_NAME, 'seed': seed, 'tag': tag, 'best_epoch': best_epoch,
           'val_mrr': best_mrr, 'test': test_res, 'n_params': n_params, 'sizes': sizes, 'args': vars(args)}
    save_run(run)
    return run


def save_run(run):
    res_dir = os.path.join(args.out_dir, 'results')
    path = os.path.join(res_dir, '{}_{}.json'.format(args.data_name, run['tag']))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(run, f, indent=2, ensure_ascii=False)
    # Gom mọi lần chạy baseline vào một CSV để lập bảng so sánh
    summary = os.path.join(res_dir, 'summary_baselines.csv')
    row = {'data_name': args.data_name, 'model': MODEL_NAME, 'seed': run['seed'], 'tag': run['tag'],
           'best_epoch': run['best_epoch'], 'val_mrr': round(run['val_mrr'], 6)}
    row.update({k: round(v, 6) for k, v in run['test'].items() if k != 'loss'})
    header = None
    if os.path.isfile(summary):
        with open(summary, newline='', encoding='utf-8') as f:
            header = next(csv.reader(f), None)
    if header and set(header) != set(row):
        log('CẢNH BÁO: cột của {} khác lần chạy này (đổi ks?), cột không khớp sẽ bị bỏ trống/bỏ qua'.format(summary))
    with open(summary, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=header or list(row), extrasaction='ignore')
        if not header:
            w.writeheader()
        w.writerow(row)
    log('Đã ghi kết quả: {} và {}'.format(path, summary))


def summarize(runs, prefix):
    """Mean ± std (độ lệch chuẩn mẫu, ddof = 1) của các độ đo test qua các seed"""
    keys = [k for k in runs[0]['test'] if k != 'loss']
    vals = {k: np.array([r['test'][k] for r in runs]) for k in keys}
    mean = {k: float(v.mean()) for k, v in vals.items()}
    std = {k: float(v.std(ddof=1)) if len(v) > 1 else 0.0 for k, v in vals.items()}
    log('===== {} trên {} | seeds {} ====='.format(MODEL_NAME, args.data_name, [r['seed'] for r in runs]))
    for k in keys:
        log('{:>8}: {:.4f} ± {:.4f}'.format(k, mean[k], std[k]))
    out = {'data_name': args.data_name, 'model': MODEL_NAME, 'seeds': [r['seed'] for r in runs],
           'mean': mean, 'std': std, 'best_epochs': [r['best_epoch'] for r in runs]}
    path = os.path.join(args.out_dir, 'results', '{}_{}_summary.json'.format(args.data_name, prefix))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    log('Đã ghi tổng hợp: ' + path)


def log(msg):
    print(msg)
    logger.info(msg)


if __name__ == '__main__':
    args = parse_args()
    device = torch.device('cuda', args.gpu_num) if torch.cuda.is_available() else torch.device('cpu')
    prefix = args.tag or 'baseline_{}'.format(MODEL_NAME.lower())
    for sub in ('results', 'model', 'run_log'):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    logger = logging.getLogger(MODEL_NAME)
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(os.path.join(args.out_dir, 'run_log', 'run_{}_log_{}.log'.format(args.data_name, prefix)),
                                  encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    log('{} | device: {}'.format(vars(args), device))
    sets, sizes = load_datasets()
    runs = []
    for seed in args.seeds:
        log('===== seed {} ====='.format(seed))
        runs.append(train(sets, sizes, seed, '{}_seed{}'.format(prefix, seed)))
    summarize(runs, prefix)
