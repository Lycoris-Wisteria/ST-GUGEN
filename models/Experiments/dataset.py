"""Check-in của một giai đoạn, dạng mảng phẳng trên GPU, dùng cho các baseline RNN/LSTM/GRU, AGRAN, GETNext, HGARN, SNPM.

Mỗi dòng là một check-in, xếp theo user rồi thời gian, nên "lịch sử của user trước check-in t" là một đoạn dòng liền nhau.
Mẫu đánh giá: mỗi quỹ đạo của val (giai đoạn 1) hoặc test (giai đoạn 2) cho một mẫu, đoán check-in CUỐI từ các check-in trước nó.
Thứ tự mẫu giống hệt ST-GUGEN v2 nên so được từng cặp.
"""
import numpy as np
import pandas as pd
import torch

import protocol


def haversine(lat1, lon1, lat2, lon2):
    """Khoảng cách theo mặt cầu, km"""
    lat1, lon1, lat2, lon2 = (torch.deg2rad(a) for a in (lat1, lon1, lat2, lon2))
    a = torch.sin((lat2 - lat1) / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * torch.asin(a.sqrt().clamp(max=1))


def dense_rows(csr, rows):
    """Các hàng `rows` của ma trận thưa CSR dưới dạng ma trận đặc (len(rows), số cột)"""
    start = csr.crow_indices()[rows]
    count = csr.crow_indices()[rows + 1] - start
    at = torch.arange(len(rows), device=rows.device).repeat_interleave(count)
    pos = torch.arange(int(count.sum()), device=rows.device) + (start - count.cumsum(0) + count).repeat_interleave(count)
    out = torch.zeros(len(rows), csr.shape[1], device=rows.device, dtype=csr.values().dtype)
    return out.index_put_((at, csr.col_indices()[pos]), csr.values()[pos])


class Stage:
    def __init__(self, name, stage, device=None):
        root = protocol.PROCESSED / (name + ('_trainval' if stage == 2 else ''))
        if not (root / 'nguon.txt').is_file():
            raise FileNotFoundError('Chưa có {}. Hãy chạy: python prepare_data.py'.format(root))
        self.name, self.stage, self.device = name, stage, device or protocol.DEVICE
        self.source = (root / 'nguon.txt').read_text()
        # Giai đoạn 1 không đọc dòng nào của test
        df = pd.read_parquet(root / 'checkins.parquet', filters=[('split', 'in', ['train', 'val' if stage == 1 else 'test'])])
        pois = pd.read_parquet(root / 'pois.parquet')
        self.n_poi, self.n_user, self.n_cat, self.n_row = len(pois), int(df['user'].max()), int(pois['cat'].max()), len(df)

        def put(a, dtype=torch.long):
            return torch.as_tensor(np.array(a), dtype=dtype, device=self.device)
        for c in ('user', 'poi', 'cat', 'hour', 'week'):
            setattr(self, c, put(df[c]))
        time = df['time'].astype('datetime64[s]').astype('int64')
        self.time = put(time - time.min())                          # giây, tính từ check-in đầu tiên
        self.is_train = put(df['split'] == 'train', torch.bool)
        first = (df['seq'] != df['seq'].shift()).to_numpy().nonzero()[0]
        self.first, self.last = put(first), put(np.append(first[1:], len(df)) - 1)      # dòng đầu, dòng cuối của mỗi quỹ đạo
        self.user_first = put(np.searchsorted(df['user'], np.arange(self.n_user + 2)))  # dòng đầu của mỗi user id
        # Dòng train của mỗi user là một đoạn đầu liền nhau (chia theo thời gian): train_end[u] = dòng ngay sau dòng train cuối
        n_train = torch.zeros(self.n_user + 1, dtype=torch.long, device=self.device).index_add_(0, self.user, self.is_train.long())
        self.train_end = self.user_first[:-1] + n_train
        if (self.is_train != (torch.arange(self.n_row, device=self.device) < self.train_end[self.user])).any():
            raise ValueError('{}: có check-in train nằm sau check-in đánh giá của cùng user'.format(root))
        train = self.is_train[self.first]
        self.train_seqs, self.eval_seqs = train.nonzero()[:, 0], (~train).nonzero()[:, 0]
        self.n_train, self.n_eval = len(self.train_seqs), len(self.eval_seqs)
        self.n_train_all = self.n_train + (self.n_eval if stage == 1 else 0)       # số quỹ đạo học ở giai đoạn 2
        # Thông tin tĩnh của POI, chỉ số = POI id, hàng 0 là ô đệm
        self.poi_cat = put(np.append(0, pois['cat']))
        self.lat, self.lon = (put(np.append(0.0, pois[c]), torch.float64) for c in ('lat', 'lon'))

    @staticmethod
    def split(items, batch_size, generator=None):
        """Chia thành batch; có generator thì trộn thứ tự"""
        if generator is not None:
            items = items[torch.randperm(len(items), generator=generator).to(items.device)]
        return items.split(batch_size)

    def rows(self, start, end, align='left'):
        """Chỉ số dòng của các đoạn [start, end) xếp thành ma trận (số đoạn, độ dài lớn nhất), kèm mặt nạ ô thật.
        align='left': đệm bên phải; 'right': đệm bên trái"""
        n = end - start
        at = torch.arange(int(n.max()), device=start.device)[None]
        if align == 'right':
            at = at - (at.shape[1] - n)[:, None]
        real = (at >= 0) & (at < n[:, None])
        return (start[:, None] + at) * real, real
