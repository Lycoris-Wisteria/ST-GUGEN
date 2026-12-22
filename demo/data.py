"""
Lớp dữ liệu giả lập.

Khi có dữ liệu thật, CHỈ sửa file này. Mọi màn hình gọi qua các hàm ở đây
và không biết dữ liệu đến từ đâu.

Mỗi hàm ghi rõ schema mà nó trả về. Khi nhóm chốt "Bảng ánh xạ dữ liệu",
đối chiếu lại tên cột ở đây rồi thay phần sinh số bằng pd.read_parquet(...)
hoặc truy vấn thật.
"""
from __future__ import annotations
import zlib
import numpy as np
import pandas as pd
import streamlit as st

SEED = 20261221
CATEGORIES = ["Quán cà phê", "Nhà hàng", "Bảo tàng", "Công viên", "Chợ đêm", "Bãi biển", "Điểm ngắm cảnh"]
STATUSES = ["Chưa tư vấn", "Chờ tour riêng", "Đã có tour riêng", "Đã tư vấn", "Đã đặt tour", "Đã đi xong"]
SALES = ["Trần Bích Ngọc", "Nguyễn Văn A", "Phan Thuỳ Dung", "Lê Quốc Dũng", "Hoàng Anh Tú"]
CENTER = (10.7769, 106.7009)

_FIRST = ["Trần", "Nguyễn", "Lê", "Phạm", "Võ", "Đặng", "Bùi", "Hồ", "Ngô", "Lý", "Trương", "Dương", "Vũ", "Lâm", "Cao", "Đỗ", "Hoàng", "Trịnh", "Phan", "Lưu", "Mai", "Đoàn", "Tạ"]
_MID = ["Thu", "Minh", "Ngọc", "Hoàng", "Khánh", "Tuấn", "Thanh", "Gia", "Phương", "Đức", "Bảo", "Hà", "Quang", "Nhật", "Hồng", "Tú"]
_LAST = ["Hà", "Quân", "Anh", "Nam", "Linh", "Kiệt", "Mai", "Bảo", "Thảo", "Huy", "Châu", "Vy", "Tâm", "Phong", "Dương", "Minh", "Vân", "Hân", "Long", "Nhung", "Khang", "Trang"]
_POI = ["Lakeside Roastery", "Harbor View Bistro", "Old Mill Museum", "Riverside Park", "Juniper & Co.",
        "Stone Bridge Gallery", "Marina Seafood House", "Hilltop Tea Room", "Fern Valley Trail", "Copper Lantern",
        "Night Market Lane", "Coral Bay Resort", "Sunset Pier Grill", "Blue Lagoon Beach", "Seashell Market",
        "Lighthouse Point", "Driftwood Cafe", "Garden Terrace", "Amber Hall", "Willow Creek Walk",
        "Saffron Kitchen", "Pearl Pavilion", "Cobblestone Yard", "Maple Street Diner", "Heritage House"]


def _rng(salt: int = 0) -> np.random.Generator:
    return np.random.default_rng(SEED + salt)


def _key(s: str) -> int:
    """Số ổn định theo chuỗi. hash() của Python đổi sau mỗi lần khởi động nên không dùng được."""
    return zlib.crc32(s.encode()) % 9999


def _names(n: int, salt: int) -> list[str]:
    r = _rng(salt)
    out, seen = [], set()
    while len(out) < n:
        nm = f"{r.choice(_FIRST)} {r.choice(_MID)} {r.choice(_LAST)}"
        if nm not in seen:
            seen.add(nm)
            out.append(nm)
    return out


# ---------------------------------------------------------------- khách hàng
@st.cache_data
def customers(need_contact_days: int = 7) -> pd.DataFrame:
    """customer_id, name, sales, status, last_contact, need_contact, reason, interest, n_visits, like_rate"""
    n = 236
    r = _rng(1)
    names = _names(n, 1)
    today = pd.Timestamp("2026-12-21")
    status = r.choice(STATUSES, n, p=[.19, .08, .13, .25, .27, .08])
    last = today - pd.to_timedelta(r.integers(0, 18, n), unit="D")
    df = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(n)],
        "name": names,
        "sales": r.choice(SALES, n, p=[.20, .25, .19, .22, .14]),
        "status": status,
        "last_contact": last,
        "interest": r.choice(CATEGORIES, n),
        "n_visits": r.integers(0, 42, n),
        "like_rate": np.round(r.uniform(.45, .95, n), 2),
    })
    df.loc[df.sample(frac=.07, random_state=3).index, "n_visits"] = 0  # khách mới, chưa có lượt ghé
    days = (today - df.last_contact).dt.days
    reason = np.select(
        [df.status.eq("Chưa tư vấn"),
         df.status.eq("Đã có tour riêng"),
         df.status.eq("Đã tư vấn") & days.gt(need_contact_days),
         df.status.eq("Đã đi xong")],
        ["Chưa liên hệ", "Chưa chào tour", "Đã chào quá " + days.astype(str) + " ngày", "Chưa ghi đánh giá"],
        default="")
    df["reason"] = reason
    df["need_contact"] = df.reason.ne("")
    return df


@st.cache_data
def category_profile(customer_id: str) -> pd.DataFrame:
    """category, n_visits - loại hình khách hay ghé"""
    r = _rng(_key(customer_id))
    k = r.integers(3, 6)
    cats = r.choice(CATEGORIES, k, replace=False)
    return pd.DataFrame({"category": cats, "n_visits": sorted(r.integers(2, 12, k), reverse=True)})


@st.cache_data
def vi_tri(customer_id: str) -> tuple[float, float]:
    """(lat, lon) - vị trí hiện tại của khách. Dữ liệu thật: toạ độ của điểm khách ghé gần nhất."""
    r = _rng(_key(customer_id) + 13)
    return CENTER[0] + float(r.uniform(-.03, .03)), CENTER[1] + float(r.uniform(-.04, .04))


@st.cache_data
def recommendations(customer_id: str, k: int = 20) -> pd.DataFrame:
    """rank, poi_name, category, lat, lon, distance_km, reason - output của mô hình, đã tính sẵn"""
    r = _rng(_key(customer_id) + 7)
    idx = r.choice(len(_POI), min(k, len(_POI)), replace=False)
    cats = r.choice(CATEGORIES, len(idx))
    reasons = ["Cùng loại hình với nơi khách hay ghé", "Khách tương tự đã thích",
               "Gần nơi khách ghé gần nhất", "Cùng khu với nơi đã ghé"]
    lat0, lon0 = vi_tri(customer_id)
    lat = lat0 + r.normal(0, .03, len(idx))
    lon = lon0 + r.normal(0, .04, len(idx))
    # khoảng cách đường chim bay tính từ chính toạ độ, để số ghi ra khớp với bản đồ
    p1, p2 = np.radians(lat0), np.radians(lat)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - lon0) / 2) ** 2
    dist = np.round(2 * 6371 * np.arcsin(np.sqrt(a)), 1)
    return pd.DataFrame({
        "rank": np.arange(1, len(idx) + 1),
        "poi_name": [_POI[i] for i in idx],
        "category": cats,
        "lat": lat,
        "lon": lon,
        "distance_km": dist,
        "reason": r.choice(reasons, len(idx)),
    })


# ------------------------------------------------------- travel consultant
@st.cache_data
def waiting_queue() -> pd.DataFrame:
    """customer_id, name, sales, marked_at, days_waiting, note"""
    cus = customers()
    q = cus[cus.status.eq("Chờ tour riêng")].head(18).copy()
    r = _rng(11)
    notes = ["thích biển, đi 4 ngày, tránh leo núi", "gia đình 2 người lớn 1 trẻ em",
             "muốn thêm bảo tàng vào lịch trình", "ngân sách dưới 15 triệu",
             "ưu tiên quán cà phê và chợ đêm", "đi công tác kết hợp nghỉ 2 ngày",
             "không ăn hải sản", "nhóm bạn 6 người", "thích công viên, đi bộ nhiều"]
    q["days_waiting"] = r.integers(1, 11, len(q))
    q["note"] = r.choice(notes, len(q))
    return q.sort_values("days_waiting", ascending=False)


@st.cache_data
def top_groups() -> pd.DataFrame:
    """category, n_customers - nhóm điểm được gợi ý cho nhiều khách nhất"""
    vals = [412, 341, 238, 180, 126, 95, 71]
    return pd.DataFrame({"category": CATEGORIES, "n_customers": vals})


@st.cache_data
def tour_packages() -> pd.DataFrame:
    """package, price_m, n_points, n_hot_points, coverage"""
    data = [("Khám phá phố cổ 3N2Đ", 8.9, 5, 4), ("Biển xanh cuối tuần", 6.2, 5, 3),
            ("Hành trình ẩm thực", 11.5, 7, 4), ("Phố thị 2 ngày", 5.4, 4, 2),
            ("Nghỉ dưỡng cao cấp", 19.8, 4, 1), ("Trekking núi rừng", 7.4, 6, 1),
            ("City tour 1 ngày", 1.9, 3, 0), ("Làng nghề truyền thống", 4.6, 5, 2),
            ("Cung đường ven biển", 13.2, 6, 3), ("Đêm phố cổ", 2.8, 3, 2),
            ("Vườn quốc gia 2N1Đ", 9.1, 5, 1), ("Food tour đường phố", 3.5, 4, 3)]
    df = pd.DataFrame(data, columns=["package", "price_m", "n_points", "n_hot_points"])
    df["coverage"] = df.n_hot_points / df.n_points
    return df.sort_values("coverage", ascending=False)


# ------------------------------------------------------------ sales manager
@st.cache_data
def sales_performance() -> pd.DataFrame:
    """sales, n_customers, n_advised, n_sold, close_rate, revenue_m"""
    cus = customers()
    g = cus.groupby("sales").size().rename("n_customers")
    r = _rng(21)
    df = g.reset_index()
    df["n_advised"] = (df.n_customers * r.uniform(.72, .92, len(df))).round().astype(int)
    df["n_sold"] = (df.n_advised * r.uniform(.24, .44, len(df))).round().astype(int)
    df["close_rate"] = (df.n_sold / df.n_advised).round(3)
    df["revenue_m"] = (df.n_sold * r.uniform(9, 13, len(df))).round(0)
    return df.sort_values("close_rate", ascending=False).reset_index(drop=True)


@st.cache_data
def monthly_trend() -> pd.DataFrame:
    """month, close_rate, revenue_m, n_sold - số liệu toàn nhóm theo tháng"""
    return pd.DataFrame({
        "month": ["T6", "T7", "T8", "T9", "T10", "T11"],
        "close_rate": [.24, .28, .27, .30, .32, .34],
        "revenue_m": [392, 468, 441, 560, 648, int(sales_performance().revenue_m.sum())],
        "n_sold": [41, 49, 46, 58, 64, 69],
    })


@st.cache_data
def sales_monthly(sales_name: str) -> pd.DataFrame:
    """month, n_sold, close_rate - số của một Sales theo tháng. Tháng cuối đúng bằng dòng của người đó
    trong sales_performance(), nên trang Sales và trang Sales Manager luôn khớp nhau."""
    t, p = monthly_trend(), sales_performance().set_index("sales").loc[sales_name]
    return pd.DataFrame({"month": t.month, "n_sold": (t.n_sold / t.n_sold.iloc[-1] * p.n_sold).round().astype(int),
                         "close_rate": (t.close_rate / t.close_rate.iloc[-1] * p.close_rate).round(2)})


@st.cache_data
def suggestion_effect() -> pd.DataFrame:
    """group, n_offers, n_booked, close_rate - UC đánh giá hiệu quả gợi ý"""
    df = pd.DataFrame({"group": ["Tour có điểm gợi ý", "Tour không có điểm gợi ý"],
                       "n_offers": [128, 94], "n_booked": [52, 24]})
    df["close_rate"] = (df.n_booked / df.n_offers).round(3)
    return df
