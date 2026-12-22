"""Dựng toàn bộ đầu vào của một bộ dữ liệu trong data/. Muốn dựng cả ba bộ, cả hai giai đoạn: python prepare_data.py

    python Graph/build_all.py --data_name Yelp-PA --alpha 0.5
    python Graph/build_all.py --data_name Yelp-PA --fit_on trainval      # giai đoạn 2: học trên train + val

Kết quả: processed/<data_name>/     cho GUGEN    (đồ thị khoảng cách = G_d)
         processed/<data_name>_ST/  cho ST-GUGEN (đồ thị khoảng cách = G_st với alpha đã chọn)
         Với --fit_on trainval, tên thư mục là <data_name>_trainval và <data_name>_trainval_ST.
Các file giống nhau ở hai thư mục là hard link nên không tốn thêm dung lượng.
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np

import build_distance_graph
import build_global_graph
import build_st_graph
import build_user_graph
from common import DATA, K, SPLITS, context, fingerprint, load_checkins, save

DIST_FILES = ('global_dist_data.pkl', 'global_dist_weight_data.pkl')     # hai file duy nhất khác nhau giữa hai thư mục


def write_trajectories(ctx):
    """poi_data/<split>_data.pkl: danh sách mảng (L, 5) = [user, POI, category, giờ, thứ (0 = thứ Hai)]"""
    cols = ['user', 'poi', 'cat', 'hour', 'week']
    for s in SPLITS:
        part = ctx.df[ctx.df['split'] == s]     # df đã xếp theo user, thời gian
        starts = (part['seq'] != part['seq'].shift()).to_numpy().nonzero()[0][1:]
        data = [a.copy() for a in np.split(part[cols].to_numpy('int64'), starts)] if len(part) else []
        save(data, ctx.out / 'poi_data' / (s + '_data.pkl'))
        print('[quỹ đạo] {}: {}'.format(s, len(data)))


def write_checkins(ctx):
    """checkin_train.csv: ST-GUGEN đếm freq_g, freq_u từ file này (chỉ check-in sentiment = 1).
    checkins.parquet, pois.parquet: bảng đầy đủ (có thời gian, tọa độ) cho các baseline AGRAN, GETNext, HGARN, SNPM"""
    cols = ['user', 'poi'] + (['sentiment'] if 'sentiment' in ctx.train else [])
    ctx.train[cols].to_csv(ctx.out / 'checkin_train.csv', index=False)
    ctx.df.to_parquet(ctx.out / 'checkins.parquet')
    ctx.pois.to_parquet(ctx.out / 'pois.parquet')


def share(src, dst):
    """Hard link mọi file của src sang dst, trừ đồ thị khoảng cách; ổ đĩa không hỗ trợ thì chép"""
    for folder, _, files in os.walk(src):
        target = dst / os.path.relpath(folder, src)
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            if name in DIST_FILES or name.endswith('.tmp'):
                continue
            new = target / name
            new.unlink(missing_ok=True)
            try:
                os.link(os.path.join(folder, name), new)
            except OSError:
                shutil.copy2(os.path.join(folder, name), new)


def commands(ctx, data_name, st=True):
    """In lệnh chạy sẵn với đúng kích thước dữ liệu"""
    p = ctx.pois
    print('\nChạy GUGEN (đứng ở thư mục "DS317 - Models"):')
    print('  python GUGEN-main/train_model.py --data_name {} --seed 42'.format(data_name))
    if st:
        print('Chạy ST-GUGEN:')
        print('  python "ST-GUGEN/v1 (theo model mới)/train_model_v1.py" --model_file Model_v1_1 --s_value {} --data_name {}_ST'
              ' --poi_len {} --user_len {} --cat_len {} --lat_len {} --long_len {} --cat_dim 200 --poi_dim 100 --gps_dim 200 --gcn_channel 128'
              ' --graph_out_dim 1024 --global_graph_layers 5 --global_dist_layers 4 --user_graph_layers 3 --embed_size_user 150'
              ' --embed_size_poi 100 --embed_size_cat 200 --embed_size_hour 24 --hid_dim 128 --lstm_layers 2 --seed 42'.format(
                  1 if 'sentiment' in ctx.df else -1, data_name, len(p), ctx.df['user'].max(), p['cat'].max(), p['lat_code'].max() + 1, p['lon_code'].max() + 1))


def main():
    a = argparse.ArgumentParser(description='Dựng đồ thị cho GUGEN và ST-GUGEN', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    a.add_argument('--data_name', required=True, help='Tên thư mục trong data/, cũng là tên thư mục kết quả trong processed/')
    a.add_argument('--data_root', default=None, help='Thư mục chứa train/, val/, test/checkins.parquet; mặc định data/<data_name>')
    a.add_argument('--sentiment', default='auto', help='"auto": tự tìm; "none": không dùng; hoặc đường dẫn file parquet có cột sentiment')
    a.add_argument('--alpha', type=float, default=0.5, help='Trọng số thời gian trong STdis: 0 = chỉ khoảng cách, 1 = chỉ thời gian')
    a.add_argument('--k', type=int, default=K, help='Số hàng xóm')
    a.add_argument('--fit_on', choices=('train', 'trainval'), default='train', help='Dựng đồ thị từ train, hoặc từ train + val')
    a = a.parse_args()
    start = time.time()
    data_root = a.data_root or DATA / a.data_name
    df, pois = load_checkins(data_root, None if a.sentiment.lower() == 'none' else a.sentiment)
    print('[dữ liệu] {} check-in, {} user, {} POI, {} category, {} quỹ đạo'.format(
        len(df), df['user'].nunique(), len(pois), pois['cat'].max(), df['seq'].nunique()))
    ctx = context(df, pois, a.data_name, a.k, a.fit_on)
    write_trajectories(ctx)
    write_checkins(ctx)
    build_global_graph.run(ctx)
    build_distance_graph.run(ctx)
    build_user_graph.run(ctx)
    share(ctx.out, ctx.out_st)
    build_st_graph.run(ctx, a.alpha)
    (ctx.out / 'nguon.txt').write_text(fingerprint(data_root))      # ghi sau cùng: có file này nghĩa là đã dựng xong
    print('Xong sau {:.0f} giây: {} và {}'.format(time.time() - start, ctx.out, ctx.out_st))
    if a.fit_on == 'train':
        commands(ctx, a.data_name)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
