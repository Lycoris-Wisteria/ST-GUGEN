"""Tiền xử lý tệp lượt ghé, cùng quy tắc với lúc huấn luyện: khớp mã, chia chuỗi 24 giờ, sắp theo thời gian."""
from __future__ import annotations
import numpy as np, pandas as pd
from mo_hinh.cagnn.data import _window_ids   # đúng hàm chia chuỗi 24 giờ dùng khi huấn luyện

CAN = ["user_id", "business_id", "date"]


def vn(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def tien_xu_ly(df: pd.DataFrame, mh):
    """Trả về (bảng sạch, chuỗi gần nhất của từng khách, nhật ký từng bước). Nhật ký: (tên bước, kết quả, có cảnh báo)."""
    thieu = [c for c in CAN if c not in df.columns]
    if thieu:
        raise ValueError("Tệp thiếu cột: " + ", ".join(thieu))
    nk = []
    n0 = len(df)
    df = df.copy()
    df["date"] = pd.to_datetime(df.date, errors="coerce")
    df["user_id"], df["business_id"] = df.user_id.astype("string"), df.business_id.astype("string")
    nk.append(("Đọc tệp", f"{vn(n0)} lượt ghé, {vn(df.user_id.nunique())} khách", False))

    a = df.dropna(subset=CAN)
    b = a.drop_duplicates(CAN)
    bo_trong, bo_trung = n0 - len(a), len(a) - len(b)
    nk.append(("Dòng trống, trùng", f"bỏ {bo_trong} dòng thiếu dữ liệu, {bo_trung} dòng trùng" if bo_trong + bo_trung
               else "không có", bool(bo_trong + bo_trung)))
    c = b[b.business_id.isin(mh.so_diem)]
    nk.append(("Khớp mã địa điểm", f"bỏ {len(b) - len(c)} lượt có mã lạ" if len(b) > len(c) else "khớp hết", len(b) > len(c)))

    if "sentiment" in c:
        s = pd.to_numeric(c.sentiment, errors="coerce")
        c = c.assign(sentiment=s)
        nk.append(("Cảm xúc", f"{vn(s.eq(1).sum())} thích, {vn(s.eq(0).sum())} không thích", bool(s.isna().any())))
    else:
        c = c.assign(sentiment=np.nan)
        nk.append(("Cảm xúc", "tệp không có cột sentiment, bỏ qua lý do theo sở thích", True))

    c = c.sort_values(["user_id", "date"], kind="stable").reset_index(drop=True)
    if len(c):
        c["chuoi"] = _window_ids(c.user_id.to_numpy(), c.date.astype("datetime64[s]").astype("int64").to_numpy(), 86400.0, None)
        nk.append(("Chia chuỗi 24 giờ", f"{vn(c.chuoi.nunique())} chuỗi, sắp theo thời gian", False))
    moi = sorted(set(c.user_id) - set(mh.so_khach)) if len(c) else []
    d = c[~c.user_id.isin(moi)]
    nk.append(("Kiểm tra khách", f"{vn(d.user_id.nunique())} khách chạy được" + (
        f", {len(moi)} khách mới chưa có trong tập huấn luyện" if moi else ""), bool(moi)))
    chuoi = []
    if len(d):
        cuoi = d[d.chuoi.eq(d.groupby("user_id").chuoi.transform("max"))]
        for u, g in cuoi.groupby("user_id", sort=False):
            chuoi.append(dict(user_id=str(u), poi=g.business_id.astype(str).tolist(), gio=g.date.dt.hour.tolist(),
                              ngay=g.date.tolist(), cam_xuc=g.sentiment.tolist()))   # hai cột này để sẵn cho ST-GUGEN
    return d, chuoi, nk
