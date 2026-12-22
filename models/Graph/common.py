"""Phần dùng chung: đọc check-in, mã hóa id, tính các lần di chuyển, chọn K nút gần nhất, ghi file."""
import hashlib
import os
import pickle
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / 'data'             # mỗi bộ dữ liệu là một thư mục con: data/<tên>/{train,val,test}/checkins.parquet
OUT_ROOT = PROJECT / 'processed'
# Nhãn cảm xúc để riêng ở một file, tìm lần lượt ở hai chỗ này
SENTIMENT = (DATA / 'sentiment.parquet', PROJECT.parent / 'DS317 - Dữ liệu' / 'data' / 'processed' / 'final-sentiment' / 'checkins.parquet')
SPLITS = ('train', 'val', 'test')
K = 20              # số POI hàng xóm (Kịch bản thực nghiệm, mục 3.6)
GPS_BINS = 1000     # số khoảng phân vị khi rời rạc hóa lat, lon


# ---------------------------------------------------------------- đọc dữ liệu
def datasets():
    """Tên các bộ dữ liệu trong data/ đã chia đủ train/val/test"""
    return sorted(p.name for p in DATA.iterdir() if all((p / s / 'checkins.parquet').is_file() for s in SPLITS))


def fingerprint(data_root):
    """Dấu vân tay nội dung của dữ liệu nguồn, để phát hiện dữ liệu đã đổi sau khi dựng đồ thị"""
    h = hashlib.md5()
    for s in SPLITS:
        h.update((Path(data_root) / s / 'checkins.parquet').read_bytes())
    return h.hexdigest()


def add_sentiment(df, path):
    """Ghép nhãn 0/1 theo (user, POI, thời điểm). Check-in không có nhãn ghi -1: không được tính là tích cực"""
    key = ['user_id', 'business_id', 'date']
    labels = pd.read_parquet(path, columns=key + ['sentiment'])
    if not labels['sentiment'].isin([0, 1]).all():
        raise ValueError('sentiment trong {} phải là 0 hoặc 1'.format(path))
    df = df.merge(labels.assign(date=labels['date'].astype(df['date'].dtype)), on=key, how='left', validate='many_to_one')
    missing = df['sentiment'].isna()
    if missing.all():                   # nhãn của bộ dữ liệu khác: bộ này (Foursquare) không có cảm xúc
        return df.drop(columns='sentiment')
    if missing.mean() > 0.05:
        raise ValueError('{:.1f}% check-in không có nhãn cảm xúc: {} không khớp với dữ liệu'.format(100 * missing.mean(), path))
    print('[cảm xúc] {} check-in không có nhãn ({:.2f}%), không tính là tích cực; {:.1f}% số còn lại là tích cực'.format(
        missing.sum(), 100 * missing.mean(), 100 * df['sentiment'].mean()))
    return df.assign(sentiment=df['sentiment'].fillna(-1).astype(int))


def one_category(categories):
    """Mỗi POI lấy đúng một category: nhãn cụ thể nhất, tức nhãn có ít POI nhất trong các nhãn của nó (hòa thì theo bảng chữ cái).
    Dùng cả tổ hợp nhãn thì Yelp-PA có hàng nghìn category, quá nửa chỉ có một POI"""
    labels = [[x.strip() for x in c.split(',')] if isinstance(c, str) else [str(x).strip() for x in c] for c in categories]
    count = Counter(x for row in labels for x in set(row))
    return [min(row, key=lambda x: (count[x], x)) for row in labels]


def load_checkins(data_root, sentiment='auto'):
    """Đọc <data_root>/{train,val,test}/checkins.parquet. Trả về (df, pois) với id nguyên bắt đầu từ 1 (0 dành cho đệm).

    sentiment: 'auto' (cột sentiment có sẵn, không có thì tìm file ở SENTIMENT), đường dẫn, hoặc None.
    df  : user, poi, cat, hour, week, seq, pos, time, split[, sentiment], sắp theo user, thời gian
    pois: hàng i là POI id i + 1, cột poi, cat, lat, lon, lat_code, lon_code
    """
    data_root = Path(data_root)
    place = ['categories', 'longitude', 'latitude']
    parts = {s: pd.read_parquet(data_root / s / 'checkins.parquet') for s in SPLITS}
    cols = ['user_id', 'sequence_id', 'pos', 'business_id', 'date'] + [c for c in ['sentiment'] if c in parts['train']]
    df = pd.concat([part[cols + [c for c in place if c in part]].assign(split=s) for s, part in parts.items()], ignore_index=True)
    if 'categories' in df:
        poi = df.drop_duplicates('business_id')[['business_id'] + place]
        df = df.drop(columns=place)
    else:       # Foursquare: thông tin POI để riêng ở poi.parquet
        poi = pd.read_parquet(data_root / 'poi.parquet', columns=['business_id'] + place)
        poi = poi[poi['business_id'].isin(df['business_id'])]
    if sentiment == 'auto' and 'sentiment' not in df:
        sentiment = next((p for p in SENTIMENT if p.is_file()), None)
    if sentiment is None:
        df = df.drop(columns='sentiment', errors='ignore')
    elif 'sentiment' not in df:
        df = add_sentiment(df, sentiment)
    poi = poi.assign(cat=pd.factorize(np.array(one_category(poi['categories']), dtype=object), sort=True)[0] + 1)
    df = df.merge(poi.drop(columns='categories'), on='business_id', how='left', validate='many_to_one')
    if df[['cat', 'longitude', 'latitude']].isna().any(axis=None):
        raise ValueError('Thiếu category hoặc tọa độ của một số POI')
    for new, old in (('user', 'user_id'), ('poi', 'business_id')):
        df[new] = pd.factorize(df[old], sort=True)[0] + 1
    df['hour'], df['week'] = df['date'].dt.hour, df['date'].dt.dayofweek
    df = df.rename(columns={'sequence_id': 'seq', 'date': 'time'})
    df['start'] = df.groupby('seq')['time'].transform('min')
    df = df.sort_values(['user', 'start', 'seq', 'pos'], ignore_index=True)
    pois = df.drop_duplicates('poi').sort_values('poi', ignore_index=True)[['poi', 'cat', 'latitude', 'longitude']]
    pois.columns = ['poi', 'cat', 'lat', 'lon']
    return df.drop(columns=['user_id', 'business_id', 'longitude', 'latitude', 'start']), add_gps_codes(pois)


def add_gps_codes(pois, bins=GPS_BINS):
    """Rời rạc hóa lat, lon theo phân vị thành mã 1..bins (0 là nút đệm), dùng CHUNG cho G_g và mọi G_u"""
    for c in ('lat', 'lon'):
        edges = np.quantile(pois[c], np.linspace(0, 1, bins + 1)[1:-1])
        pois[c + '_code'] = np.searchsorted(edges, pois[c], side='right') + 1
    return pois


def transitions(df):
    """Lần di chuyển = hai check-in liên tiếp trong CÙNG quỹ đạo, bỏ cặp trùng POI. Trả về user, src, dst, dt (giây)"""
    df = df.sort_values(['seq', 'pos'], kind='stable')
    a, b = df.iloc[:-1], df.iloc[1:]
    keep = (a['seq'].values == b['seq'].values) & (a['poi'].values != b['poi'].values)
    out = pd.DataFrame({'user': a['user'].values, 'src': a['poi'].values, 'dst': b['poi'].values})
    if 'time' in df:
        out['dt'] = np.abs((b['time'].values - a['time'].values) / np.timedelta64(1, 's'))
    return out[keep].reset_index(drop=True)


# ---------------------------------------------------------------- dựng tensor
def min_max(x):
    """Đưa về [0, 1]; trả 0 nếu mọi giá trị bằng nhau"""
    x = np.asarray(x, dtype=np.float64)
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


def top_k_table(src, dst, dis, n_poi, k=K):
    """Với mỗi POI, xếp phẳng k nút kề có dis nhỏ nhất: [id_1, dis_1, id_2, dis_2, ...], gần -> xa, thiếu thì đệm 0.
    Bằng nhau thì xếp theo POI id. src, dst là POI id và phải chứa đủ cả hai chiều."""
    order = np.lexsort((dst, dis, src))
    src, dst, dis = src[order], dst[order], dis[order]
    degree = np.bincount(src, minlength=n_poi + 1)
    rank = np.arange(len(src)) - (np.cumsum(degree) - degree)[src]     # thứ tự trong nhóm của src
    keep = rank < k
    x = np.zeros((n_poi, 2 * k), dtype=np.float32)
    x[src[keep] - 1, 2 * rank[keep]] = dst[keep]
    x[src[keep] - 1, 2 * rank[keep] + 1] = dis[keep]
    return torch.from_numpy(x)


def print_degree(graph):
    """Số nút kề của đồ thị khoảng cách, để biết bao nhiêu POI bị cắt bớt hoặc phải đệm trong x"""
    k, degree = graph.x.shape[1] // 2, np.bincount(graph.edge_index[0], minlength=graph.num_nodes)
    print('  số nút kề: trung bình {:.1f}, lớn nhất {}; {:.1f}% POI có hơn {} nút kề (bị cắt bớt trong x), {:.1f}% có ít hơn {} (đệm 0)'.format(
        degree.mean(), degree.max(), 100 * (degree > k).mean(), k, 100 * (degree < k).mean(), k))


def edge_index(src, dst):
    """POI id (từ 1) -> chỉ số nút (từ 0). Nút i của mọi đồ thị toàn cục là POI id i + 1"""
    return torch.from_numpy(np.stack([src, dst]).astype(np.int64) - 1)


# ---------------------------------------------------------------- ghi file
def save(obj, path):
    """Ghi ra file tạm rồi đổi tên: không để lại file dở, và không ghi đè lên bản hard link ở thư mục _ST"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def context(df, pois, data_name, k=K, fit_on='train'):
    """Gói mọi thứ các file build_*.py cần. Đồ thị chỉ được thấy ctx.train và ctx.trans (tập học).
    fit_on='trainval': gộp val vào train (giai đoạn 2 của Kịch bản thực nghiệm, mục 5.2.2), kết quả ở <data_name>_trainval"""
    if fit_on == 'trainval':
        df = df.assign(split=df['split'].replace('val', 'train'))
        data_name += '_trainval'
    train = df[df['split'] == 'train']
    return SimpleNamespace(df=df, pois=pois, train=train, trans=transitions(train), n_poi=len(pois), k=k,
                           out=OUT_ROOT / data_name, out_st=OUT_ROOT / (data_name + '_ST'))
