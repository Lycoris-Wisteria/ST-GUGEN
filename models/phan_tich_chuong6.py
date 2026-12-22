"""Số liệu cho chương 6 của báo cáo mà bảng kết quả chưa có: phân tích lỗi, vai trò từng nhánh, mốc độ phổ biến.

    python phan_tich_chuong6.py                              # model lấy trong results/<bộ>/runs/
    python phan_tich_chuong6.py --model_dir D:/model/results # model đã giải nén ở chỗ khác

Cần processed/ (prepare_data.py), data/ và các file *_gd2_*.model.pt của ST-GUGEN, GUGEN, GUGEN+S, AGRAN. Không train lại.
Kết quả là các bảng tổng hợp trong results/<bộ>/phan_tich/, không chứa mã người dùng. Biểu đồ vẽ từ các bảng này nằm trong
results/results_analysis.ipynb.
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_experiments as runner
import protocol
from dataset import Stage, haversine

DATASETS = ('Foursqure-NYC', 'Yelp-PA', 'Yelp-PA-Processed')
SHOWN = ('ST-GUGEN', 'GUGEN', 'AGRAN', 'SNPM')        # các model được phân tích lỗi, từ hạng đã ghi trong *.ranks.npy
RESTORED = ('ST-GUGEN', 'GUGEN', 'AGRAN')      # nạp lại model để lấy danh sách gợi ý. Không có SNPM: trên Yelp, SNPM nạp lại ở máy khác
                                               # cho hạng hơi khác lúc chạy thực nghiệm (MRR lệch tới 3%), nên danh sách không khớp bảng kết quả
FAMILY = ('ST-GUGEN', 'GUGEN+S', 'GUGEN')              # các model có cùng kiến trúc, được tách nhánh
TOP = 20


def interval(v, n_boot=1000):
    """v (số seed, số mẫu): trung bình và khoảng tin cậy 95%, lấy lại mẫu cả seed lẫn mẫu test như protocol.compare"""
    rng, (s, n) = np.random.default_rng(0), v.shape
    boot = [v[rng.integers(s, size=s)].mean(0)[rng.integers(n, size=n)].mean() for _ in range(n_boot)]
    return v.mean(), *np.percentile(boot, [2.5, 97.5])


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


# ---------------------------------------------------------------- đặc điểm của từng mẫu test
def samples(d):
    """Mỗi quỹ đạo test một dòng, đúng thứ tự của file ranks.npy. d: dataset.Stage giai đoạn 2"""
    first, last = d.first[d.eval_seqs], d.last[d.eval_seqs]
    prev, target, user = d.poi[last - 1], d.poi[last], d.user[last]
    train = d.is_train
    count = torch.bincount(d.poi[train], minlength=d.n_poi + 1)
    row = torch.arange(d.n_row, device=d.device)
    visited = torch.zeros(len(last), dtype=torch.bool, device=d.device)
    for i, (u, end, p) in enumerate(zip(user.tolist(), last.tolist(), target.tolist())):        # mọi lần ghé TRƯỚC check-in cần đoán
        visited[i] = (d.poi[int(d.user_first[u]):end] == p).any()
    same = (d.user[1:] == d.user[:-1]) & train[1:] & (torch.searchsorted(d.first, row[1:], right=True) == torch.searchsorted(d.first, row[:-1], right=True))
    seen = torch.unique(d.poi[:-1][same] * (d.n_poi + 1) + d.poi[1:][same])
    return pd.DataFrame({
        'poi': target.cpu(), 'cat': d.cat[last].cpu(), 'lat': d.lat[target].cpu(), 'lon': d.lon[target].cpu(),
        'so_luot_ghe': count[target].cpu(), 'da_tung_ghe': visited.cpu(),
        'da_co_canh': torch.isin(prev * (d.n_poi + 1) + target, seen).cpu(),
        'km': haversine(d.lat[prev], d.lon[prev], d.lat[target], d.lon[target]).cpu(),
        'do_dai': (last - first).cpu()}), count


GROUPS = {      # tiêu chí -> (cột, mốc, nhãn); nhóm thứ i là [mốc i, mốc i+1)
    'Đã từng ghé POI đích': ('da_tung_ghe', [0, 1, 2], ['Chưa từng ghé', 'Đã từng ghé']),
    'Bước di chuyển đã có trong tập học': ('da_co_canh', [0, 1, 2], ['Chưa có', 'Đã có']),
    'Số lượt ghé của POI đích khi học': ('so_luot_ghe', [0, 5, 10, 20, 50, 10 ** 9], ['0–4', '5–9', '10–19', '20–49', '≥ 50']),
    'Khoảng cách từ POI cuối đến POI đích (km)': ('km', [0, 1, 3, 10, 10 ** 9], ['< 1', '1–3', '3–10', '≥ 10']),
    'Số check-in đã biết trong quỹ đạo': ('do_dai', [2, 3, 4, 6, 10 ** 9], ['2', '3', '4–5', '≥ 6']),
}


def by_group(data, info, ranks):
    rows = []
    for name, (col, edges, labels) in GROUPS.items():
        which = np.searchsorted(edges, info[col].astype(float), side='right') - 1
        for i, text in enumerate(labels):
            at = which == i
            for model, r in ranks.items():
                for metric, v in (('ACC@10', r <= 10), ('MRR', 1 / r)):
                    mean, low, high = interval(v[:, at].astype(float)) if at.any() else (np.nan,) * 3
                    rows.append([data, name, i, text, int(at.sum()), model, metric, mean, low, high])
    return rows


# ---------------------------------------------------------------- danh sách gợi ý
def top_lists(tr):
    """Top 20 POI của từng mẫu test, và hạng của POI đúng"""
    tr.model.eval()
    top, ranks = [], []
    with torch.no_grad():
        for score, target in tr.eval_batches():
            ranks.append(protocol.rank(score, target))      # hàm này đã loại cột đệm
            top.append(score.topk(TOP, 1).indices)
    return torch.cat(top).cpu().numpy(), torch.cat(ranks).cpu().numpy()


def near_miss(top, info, d, count):
    """Trong 10 gợi ý có: đúng POI / POI cùng loại hình / POI cách POI đích dưới 1 km; và mức độ tập trung vào POI phổ biến"""
    t = torch.as_tensor(top[:, :10], device=d.device)
    target = torch.as_tensor(info['poi'].to_numpy(), device=d.device)
    exact = (t == target[:, None]).any(1)
    cat = (d.poi_cat[t] == d.poi_cat[target][:, None]).any(1)
    near = (haversine(d.lat[t], d.lon[t], d.lat[target][:, None], d.lon[target][:, None]) < 1).any(1)
    popular = torch.zeros(d.n_poi + 1, dtype=torch.bool, device=d.device)
    popular[count.argsort(descending=True)[:round(d.n_poi * 0.01)]] = True
    return {'Đúng POI': exact, 'Có POI cùng loại hình': cat, 'Có POI cách dưới 1 km': near,
            'Cùng loại hình và dưới 1 km': ((d.poi_cat[t] == d.poi_cat[target][:, None]) &
                                            (haversine(d.lat[t], d.lon[t], d.lat[target][:, None], d.lon[target][:, None]) < 1)).any(1),
            'Tỉ lệ gợi ý thuộc 1% POI phổ biến nhất': popular[t].float().mean(1)}, len(t.unique()) / d.n_poi


# ---------------------------------------------------------------- vai trò từng nhánh của GUGEN, GUGEN+S, ST-GUGEN
class Branches:
    """Thay đầu ra của một nhánh bằng giá trị trung bình của nó trên tập test, tức là xóa phần thông tin riêng của từng mẫu"""

    def __init__(self, model):
        self.model, self.record, self.fixed, self.off = model, None, {}, set()
        for name, module in (('G_g', model.net_g), ('G_d/G_st', model.net_d), ('G_u', model.net_u), ('N', model.neighbor), ('Y_e', model.decoder)):
            module.register_forward_hook(self.hook(name))
        score, after = model.trajectory.score, self.hook('Y_s')
        model.trajectory.score = lambda h: after(None, None, score(h))

    def hook(self, name):
        def f(module, inputs, out):
            flat = out.reshape(-1, out.shape[-1])
            if self.record is not None:
                total, square, n = self.record.get(name, (0, 0, 0))
                self.record[name] = total + flat.double().sum(0), square + flat.double().square().sum(0), n + len(flat)
            return self.fixed[name].expand_as(out) if name in self.off else out
        return f

    def study(self, tr):
        """{nhánh: hạng khi cố định nhánh đó}, {nhánh: (chuẩn của vectơ trung bình, chuẩn của độ lệch chuẩn giữa các mẫu)}"""
        self.record = {}
        out = {'Đầy đủ': tr.ranks()}
        self.fixed = {k: (t / n).float() for k, (t, _, n) in self.record.items()}
        size = {k: (float((t / n).norm()), float((q / n - (t / n) ** 2).clamp(min=0).sum().sqrt())) for k, (t, q, n) in self.record.items()}
        self.record = None
        for name in self.fixed:
            self.off = {name}
            out[name] = tr.ranks()
        self.off = set()
        return out, size


def shuffled_inputs(tr, repeats=3):
    """Mức quan trọng của từng loại đầu vào: xáo trộn riêng nó giữa các mẫu test rồi đo lại. Cột: user, POI, category, giờ, thứ"""
    original, out = tr.data.eval, {}
    n = torch.tensor([len(t) for t in original])
    end = n.cumsum(0)
    flat = torch.cat(original)
    is_target, is_last = (torch.zeros(len(flat), dtype=torch.bool) for _ in range(2))
    is_target[end - 1], is_last[end - 2] = True, True       # dòng cuối là đáp án, không được đụng tới
    owner = torch.arange(len(n)).repeat_interleave(n)
    for name in ('Người dùng', 'POI vừa ghé', 'Các POI trước đó', 'Giờ và thứ'):
        for i in range(repeats):
            g, x = torch.Generator().manual_seed(i), flat.clone()
            if name == 'Người dùng':
                x[:, 0] = flat[end - 1, 0][torch.randperm(len(n), generator=g)][owner]
            else:
                rows = (is_last if name == 'POI vừa ghé' else ~is_target & ~is_last if name == 'Các POI trước đó' else ~is_target).nonzero()[:, 0]
                cols = torch.tensor([3, 4] if name == 'Giờ và thứ' else [1, 2])
                x[rows[:, None], cols] = flat[rows[torch.randperm(len(rows), generator=g)][:, None], cols]
            tr.data.eval = list(x.split(n.tolist()))
            out.setdefault(name, []).append(tr.ranks())
    tr.data.eval = original
    return {k: np.stack(v) for k, v in out.items()}


# ---------------------------------------------------------------- một ví dụ
def category_names(data, d):
    """Tên loại hình của từng POI id. processed/ chỉ giữ mã số nên tra lại theo tọa độ trong data/"""
    raw = pd.read_parquet(protocol.PROJECT / 'data' / data / 'poi.parquet')
    raw['ten'] = raw['categories'].map(lambda c: c if isinstance(c, str) else ' / '.join(c))
    key = {(round(a, 6), round(b, 6)): c for a, b, c in zip(raw['latitude'], raw['longitude'], raw['ten'])}
    return [''] + [key.get((round(a, 6), round(b, 6)), '?') for a, b in zip(d.lat[1:].tolist(), d.lon[1:].tolist())]


def example(data, d, tops, ranks, info):
    """Chọn ngẫu nhiên MỘT mẫu trong số các mẫu mà cả 3 seed đều đưa POI đúng vào top 5, có ít nhất 3 check-in đầu vào"""
    ok = np.flatnonzero((ranks <= 5).all(0) & (info['do_dai'] >= 3).to_numpy() & (info['do_dai'] <= 6).to_numpy())
    if len(ok) < 100:       # trên Yelp chỉ vài mẫu thỏa điều kiện, lấy ra làm ví dụ sẽ gây hiểu sai
        return []
    i = int(np.random.default_rng(0).choice(ok))
    names, last = category_names(data, d), int(d.last[d.eval_seqs[i]])
    first, user = int(d.first[d.eval_seqs[i]]), int(d.user[last])
    past = d.poi[int(d.user_first[user]):last]
    rows = [[data, len(ok), 'Đã ghé', k + 1, names[p], '{:02d}:00'.format(int(d.hour[first + k])), '', int((past[:first + k - int(d.user_first[user])] == p).sum()), '']
            for k, p in enumerate(d.poi[first:last].tolist())]
    here = int(d.poi[last - 1])
    for k, p in enumerate(tops[0][i][:5].tolist()):
        km = float(haversine(d.lat[here], d.lon[here], d.lat[p], d.lon[p]))
        rows.append([data, len(ok), 'Gợi ý', k + 1, names[p], '', round(km, 2), int((past == p).sum()), 'x' if p == int(d.poi[last]) else ''])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', type=Path, default=protocol.RESULTS)
    p.add_argument('--data', nargs='+', default=DATASETS, choices=DATASETS)
    a = p.parse_args()
    for data in a.data:
        out = protocol.RESULTS / data / 'phan_tich'
        out.mkdir(exist_ok=True)
        tables = {k: [] for k in ('nhom_mau', 'goi_y', 'nhanh', 'dau_vao', 'pho_bien', 'buoc_di_chuyen', 'vi_du')}
        d = Stage(data, 2)
        info, count = samples(d)
        saved = {m: np.stack([np.load(f) for f in sorted((protocol.RESULTS / data / 'runs').glob(m + ('_a*' if m == 'ST-GUGEN' else '') + '_gd2_*.ranks.npy'))])
                 for m in dict.fromkeys(SHOWN + FAMILY) if any((protocol.RESULTS / data / 'runs').glob(m + '_*'))}

        # Mốc "cách làm hiện nay": ai cũng nhận danh sách POI có nhiều lượt ghé nhất. Hòa điểm lấy hạng xấu nhất như mọi model
        target = torch.as_tensor(info['poi'].to_numpy(), device=d.device)
        popular = (count[1:][None] >= count[target][:, None]).sum(1).cpu().numpy()
        np.save(out / 'pho_bien.ranks.npy', popular)
        tables['pho_bien'].append([data, len(info)] + list(protocol.metrics(popular).values()))
        tables['nhom_mau'] += by_group(data, info, dict({m: saved[m] for m in SHOWN}, **{'Độ phổ biến': popular[None]}))

        # Hai check-in liên tiếp trong cùng quỹ đạo: thời gian ghi nhận có giống thời gian di chuyển không
        seq = torch.searchsorted(d.first, torch.arange(d.n_row, device=d.device), right=True)
        step = (seq[1:] == seq[:-1]) & (d.poi[1:] != d.poi[:-1])
        minute = ((d.time[1:] - d.time[:-1])[step].double() / 60).cpu().numpy()
        km = haversine(d.lat[d.poi[:-1]], d.lon[d.poi[:-1]], d.lat[d.poi[1:]], d.lon[d.poi[1:]])[step].cpu().numpy()
        speed = km / np.maximum(minute / 60, 1 / 3600)
        tables['buoc_di_chuyen'].append([data, len(minute), np.median(minute), np.median(km), (minute < 5).mean(), (speed > 120).mean()]
                                        + [np.mean((minute >= lo) & (minute < hi)) for lo, hi in ((0, 1), (1, 5), (5, 30), (30, 120), (120, 1e9))])

        lists = {'Độ phổ biến': [np.tile(count[1:].argsort(descending=True, stable=True)[:TOP].cpu().numpy() + 1, (len(info), 1))]}
        load = runner.Loader()
        for model in dict.fromkeys(RESTORED + FAMILY):
            for i, path in enumerate(sorted((a.model_dir / data / 'runs').glob(model + ('_a*' if model == 'ST-GUGEN' else '') + '_gd2_*.model.pt'))):
                tr, _ = runner.restore(path, load)
                top, ranks = top_lists(tr)
                got, want = (1 / ranks).mean(), (1 / saved[model][i]).mean()
                print('{} {}: MRR đo lại {:.5f}, đã ghi {:.5f}, cùng hạng {:.1%} số mẫu'.format(data, path.name, got, want, (ranks == saved[model][i]).mean()), flush=True)
                if abs(got - want) > 2e-3 * max(want, 0.01) + 1e-5:
                    sys.exit('Model không cho lại đúng kết quả đã ghi')
                if model in RESTORED:
                    lists.setdefault(model, []).append(top)
                if model == 'ST-GUGEN':
                    for name, r in dict({'Đầy đủ': ranks[None]}, **shuffled_inputs(tr)).items():
                        tables['dau_vao'].append([data, i, name, (1 / r).mean(), (r <= 10).mean()])
                if model in FAMILY:
                    branches = Branches(tr.model)
                    result, size = branches.study(tr)
                    # vectơ điểm trung bình của mỗi nhánh có xếp POI theo độ phổ biến không (Spearman với số lượt ghé trong tập học)
                    rho = {k: spearman(branches.fixed[k][1:].cpu().numpy(), count[1:].cpu().numpy()) for k in ('Y_s', 'Y_e')}
                    for name, r in result.items():
                        tables['nhanh'].append([data, model, i, name, *size.get(name, ('', '')), rho.get(name, ''), (1 / r).mean(), (r <= 10).mean()])
                del tr
                gc.collect()
                torch.cuda.empty_cache()
        for model, tops in lists.items():
            for i, top in enumerate(tops):
                share, cover = near_miss(top, info, d, count)
                tables['goi_y'].append([data, model, i, cover] + [float(v.float().mean()) for v in share.values()])
        tables['vi_du'] = example(data, d, lists['ST-GUGEN'], saved['ST-GUGEN'], info)
        write(out, tables, list(share))
        print('Đã ghi', out, '| GPU nhiều nhất {:.1f} GB'.format(torch.cuda.max_memory_allocated() / 2 ** 30))


def write(out, tables, shares):
    m = list(protocol.NAMES)
    head = dict(nhom_mau=['dataset', 'tieu_chi', 'thu_tu', 'nhom', 'so_mau', 'model', 'do_do', 'gia_tri', 'thap', 'cao'], goi_y=['dataset', 'model', 'lan', 'Độ phủ POI của top 10'] + shares,
                nhanh=['dataset', 'model', 'lan', 'nhanh', 'chuan_trung_binh', 'chuan_bien_thien', 'spearman_voi_luot_ghe', 'MRR', 'ACC@10'],
                dau_vao=['dataset', 'lan', 'dau_vao', 'MRR', 'ACC@10'],
                vi_du=['dataset', 'so_mau_thoa', 'loai', 'thu_tu', 'loai_hinh', 'gio', 'km_tu_POI_cuoi', 'so_lan_da_ghe', 'POI_dung'], pho_bien=['dataset', 'so_mau'] + m,
                buoc_di_chuyen=['dataset', 'so_buoc', 'phut_trung_vi', 'km_trung_vi', 'duoi_5_phut', 'tren_120_km_gio', '< 1 phút', '1–5 phút', '5–30 phút', '30–120 phút', '≥ 2 giờ'])
    for name, rows in tables.items():
        protocol.write_csv(out / (name + '.csv'), head[name], rows)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
    protocol.finish()
