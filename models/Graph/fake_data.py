"""Bộ dữ liệu giả nhỏ cho các file kiểm thử, cùng định dạng với data/. Không ghi gì vào data/ và processed/ thật."""
import contextlib
import io
import sys
from unittest import mock

import numpy as np
import pandas as pd

import build_all


def quiet(f, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kw)


def make_raw(root, n_user=30, n_poi=60, seed=0):
    """Check-in giả, cùng cột với dữ liệu Yelp: mỗi user 8 quỹ đạo train, 1 val, 1 test. Nhãn cảm xúc ở <root>/sentiment.parquet"""
    rng = np.random.default_rng(seed)
    lat, lon, cat = rng.uniform(30, 40, n_poi), rng.uniform(-90, -80, n_poi), rng.integers(0, 6, n_poi)
    # 45 POI đầu đi thành từng nhóm ba, cách nhau 22-55 m, để đồ thị POI gần nhau của HGARN có cạnh; 15 POI còn lại đứng riêng
    near = 3 * (n_poi // 4)
    for k, step in ((1, 2e-4), (2, 5e-4)):
        lat[k:near:3], lon[k:near:3] = lat[:near:3] + step, lon[:near:3]
    rows, seq = [], 0
    for user in range(n_user):
        time = pd.Timestamp('2015-01-01') + pd.Timedelta(days=int(rng.integers(100)))
        for t in range(10):
            split = 'train' if t < 8 else 'val' if t == 8 else 'test'
            time += pd.Timedelta(days=30)
            now = time
            for pos in range(rng.integers(2, 7)):
                p = int(rng.integers(n_poi))
                now += pd.Timedelta(minutes=int(rng.integers(1, 3000)))
                rows.append((split, 'u{:03}'.format(user), seq, pos, 'p{:03}'.format(p), ['A{}'.format(cat[p]), 'B'], lon[p], lat[p], now, int(rng.random() < 0.6)))
            seq += 1
    df = pd.DataFrame(rows, columns=['split', 'user_id', 'sequence_id', 'pos', 'business_id', 'categories', 'longitude', 'latitude', 'date', 'sentiment'])
    for split, part in df.groupby('split'):
        (root / split).mkdir(parents=True)
        part.drop(columns=['split', 'sentiment']).to_parquet(root / split / 'checkins.parquet')
    df[['user_id', 'business_id', 'date', 'sentiment']].to_parquet(root / 'sentiment.parquet')
    return df


def build(name, root, sentiment=None):
    """Dựng đồ thị cho cả hai giai đoạn qua đúng dòng lệnh của Graph/build_all.py"""
    for fit_on in ('train', 'trainval'):
        argv = ['x', '--data_name', name, '--data_root', str(root), '--sentiment', sentiment or str(root / 'sentiment.parquet'), '--fit_on', fit_on]
        with mock.patch.object(sys, 'argv', argv):
            quiet(build_all.main)
