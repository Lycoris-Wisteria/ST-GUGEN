"""Tiền xử lý dữ liệu cho CAGNN (Yelp-Processed / Foursquare / bất kỳ bảng check-in nào).

Đầu vào: bảng check-in có các cột (tên cột tự nhận diện, xem ALIASES):
    user, poi, category, longitude, latitude, time [, sentiment]  (sentiment bị bỏ qua: CAGNN không dùng)

Quy trình:
  0. KIỂM TRA & LÀM SẠCH (validate_and_clean): giá trị thiếu, tọa độ sai, timestamp không đọc được / ngoài
     khoảng hợp lý, trùng lặp, timestamp trùng nhau, thời gian chỉ có ngày, POI có nhiều toạ độ ...
     Mọi dòng bị loại và mọi cảnh báo đều được ghi vào report.
  1. (tuỳ chọn) lấy mẫu một phần user để chạy nhẹ
  2. lọc: POI < min_poi check-in, user < min_user check-in, chuỗi < min_seq_len, user < min_user_seqs chuỗi
  3. tách chuỗi theo cửa sổ 24h (hoặc theo ngày lịch)
  4. chia train/val/test (split_mode='user': từng user 80/10/10 theo thời gian;
                           split_mode='global_time': cắt theo mốc thời gian chung)
  5. dựng đồ thị chuyển tiếp CHỈ từ chuỗi train, cùng đặc trưng:
       - phân phối khoảng cách (theo bin) của mỗi POI khi là nguồn / đích của chuyển tiếp
       - tần suất check-in theo 24 giờ của mỗi POI
  6. audit_leakage(): tự dựng lại đồ thị / đặc trưng từ train theo đường code độc lập và đối chiếu.

Category nhiều nhãn (vd Yelp "Restaurants, Pizza, Italian"): tự nhận dấu phân tách, mỗi POI có tối đa
max_cats nhãn; model dùng embedding TRUNG BÌNH các nhãn.  Nhãn của POI = giá trị xuất hiện nhiều nhất.

Lưu ý còn lại về rò rỉ: ngưỡng lọc min_poi / min_user được đếm trên TOÀN BỘ dữ liệu (kể cả val/test), giống
cách làm chuẩn của GUGEN/CAGNN; nó chỉ quyết định POI/user nào được giữ, không đưa thông tin val/test vào đặc trưng.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CACHE_VERSION = 3
CAT_SEP = "\x1f"  # ký tự nội bộ nối các nhãn category của một POI

ALIASES = {
    "user": ["user", "user_id", "uid", "userid"],
    "poi": ["poi", "poi_id", "business_id", "venue_id", "venueid", "location_id", "item"],
    "category": ["category", "poi_category", "categories", "cat", "category_id", "venue_category_id",
                 "venue_category_name"],
    "lon": ["longitude", "lon", "lng", "long"],
    "lat": ["latitude", "lat"],
    "time": ["time", "timestamp", "date", "datetime", "utc_time", "check_in_time", "checkin_time"],
}
CANON_COLS = ["user", "poi", "category", "lon", "lat", "time"]

# Biên các bin khoảng cách (km). 20 bin: [0,.1) [.1,.25) ... [>=500)
DEFAULT_DIST_EDGES_KM = [0.1, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500]


def _norm(c: str) -> str:
    return str(c).strip().lower().replace(" ", "_").replace("-", "_")


def resolve_columns(columns, overrides: dict | None = None) -> dict:
    """Map tên chuẩn -> tên cột thật trong file."""
    norm_to_real = {_norm(c): c for c in columns}
    out = {}
    for key, names in ALIASES.items():
        if overrides and key in overrides:
            if overrides[key] not in columns:
                raise KeyError(f"Cột '{overrides[key]}' (cho '{key}') không có trong file. Cột hiện có: {list(columns)}")
            out[key] = overrides[key]
            continue
        for n in names:
            if n in norm_to_real:
                out[key] = norm_to_real[n]
                break
        else:
            raise KeyError(f"Không nhận diện được cột '{key}'. Cột hiện có: {list(columns)}. "
                           f"Dùng --col_{key} <tên_cột> để chỉ định.")
    return out


def load_table(path: str, overrides: dict | None = None, sample_users: int | None = None,
               sample_frac: float | None = None, seed: int = 0) -> pd.DataFrame:
    """Đọc CSV/Parquet, chỉ giữ 6 cột cần thiết (tiết kiệm RAM), lấy mẫu user nếu muốn.
    KHÔNG dropna ở đây: giá trị thiếu được đếm và báo cáo trong validate_and_clean()."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".pq"):
        import pyarrow.parquet as pq
        cols_all = pq.ParquetFile(path).schema.names
        cmap = resolve_columns(cols_all, overrides)
        df = pd.read_parquet(path, columns=list(cmap.values()))
    else:
        cols_all = list(pd.read_csv(path, nrows=0).columns)
        cmap = resolve_columns(cols_all, overrides)
        df = pd.read_csv(path, usecols=list(cmap.values()))
    df = df.rename(columns={v: k for k, v in cmap.items()})[list(cmap.keys())]

    if sample_users or sample_frac:
        rng = np.random.default_rng(seed)
        users = df["user"].dropna().unique()
        n = sample_users if sample_users else max(1, int(len(users) * sample_frac))
        keep = rng.choice(users, size=min(n, len(users)), replace=False)
        df = df[df["user"].isin(keep)]
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Thời gian + kiểm tra đầu vào
# ----------------------------------------------------------------------------------------------
def parse_time(s: pd.Series):
    """Trả về (epoch_giây float64 [NaN nếu không đọc được], giờ trong ngày int64, info dict)."""
    info: dict = {}
    if pd.api.types.is_numeric_dtype(s.dtype):
        v = pd.to_numeric(s, errors="coerce").astype("float64").to_numpy()
        mx = np.nanmax(v) if np.isfinite(v).any() else np.nan
        unit = "ms" if mx > 1e11 else "s"
        if unit == "ms":
            v = v / 1000.0
        info["kind"] = f"numeric_{unit}"
        info["suspicious_numeric"] = bool(np.isfinite(v).any() and np.nanmax(v) < 1e8)  # trước năm 1973
        dt = pd.DatetimeIndex(pd.to_datetime(v, unit="s", errors="coerce"))
    else:
        info["kind"] = "string"
        step = max(1, len(s) // 2000)
        sample = s.iloc[::step].astype(str)
        info["tz_offset_in_strings"] = bool(sample.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).mean() > 0.01)
        dt = pd.DatetimeIndex(pd.to_datetime(s, errors="coerce", utc=True)).tz_localize(None)
    # không dùng asi8 vì độ phân giải mặc định của pandas 3 có thể là us/s thay vì ns
    sec = ((dt - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy().astype("float64")
    hour = np.where(np.isnan(sec), 0, dt.hour.to_numpy(dtype="float64", na_value=0)).astype("int64")
    return sec, hour, info


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def validate_and_clean(df: pd.DataFrame, min_year: int = 1990, max_year: int | None = None,
                       dedup: bool = True):
    """Kiểm tra + làm sạch bảng 6 cột chuẩn. Trả về (df_sạch có thêm cột sec, hour; report).
    Raise ValueError nếu dữ liệu không dùng được (>=50% timestamp không đọc được, hoặc mất >=50% dòng)."""
    rep: dict = {"warnings": [], "dropped": {}, "info": {}}
    n_in = len(df)
    rep["rows_in"] = n_in
    if n_in == 0:
        raise ValueError("Bảng check-in rỗng.")
    max_year = max_year or (pd.Timestamp.now().year + 1)

    # 1) giá trị thiếu
    rep["missing"] = {c: int(df[c].isna().sum()) for c in CANON_COLS}
    df = df.dropna(subset=CANON_COLS)
    rep["dropped"]["missing_values"] = n_in - len(df)

    # 2) toạ độ
    lat = pd.to_numeric(df["lat"], errors="coerce")
    lon = pd.to_numeric(df["lon"], errors="coerce")
    ok = (lat.between(-90, 90) & lon.between(-180, 180)).to_numpy()
    rep["dropped"]["invalid_latlon"] = int((~ok).sum())
    df = df.assign(lat=lat, lon=lon)[ok]
    zero = ((df["lat"] == 0) & (df["lon"] == 0)).to_numpy()
    rep["dropped"]["latlon_0_0"] = int(zero.sum())  # (0,0) thường là giá trị thiếu bị điền 0
    df = df[~zero].reset_index(drop=True)
    if rep["dropped"]["invalid_latlon"]:
        rep["warnings"].append(f"{rep['dropped']['invalid_latlon']:,} dòng có lat/lon ngoài khoảng hợp lệ (bị loại).")
    if rep["dropped"]["latlon_0_0"]:
        rep["warnings"].append(f"{rep['dropped']['latlon_0_0']:,} dòng có toạ độ (0,0) (bị loại).")

    # 3) timestamp
    sec, hour, info = parse_time(df["time"])
    df["sec"], df["hour"] = sec, hour
    nat = df["sec"].isna().to_numpy()
    rep["dropped"]["unparseable_time"] = int(nat.sum())
    if len(df) and nat.mean() > 0.5:
        bad = df.loc[nat, "time"].head(3).tolist()
        raise ValueError(f"Không đọc được {100 * nat.mean():.0f}% timestamp (vd: {bad}). Kiểm tra định dạng cột time.")
    if nat.any():
        rep["warnings"].append(f"{int(nat.sum()):,} timestamp không đọc được (bị loại).")
    df = df[~nat]
    yr = np.asarray(pd.DatetimeIndex(pd.to_datetime(df["sec"], unit="s")).year)
    out_range = ~((yr >= min_year) & (yr <= max_year))
    rep["dropped"]["time_out_of_range"] = int(out_range.sum())
    if out_range.any():
        rep["warnings"].append(f"{int(out_range.sum()):,} dòng có năm ngoài [{min_year}, {max_year}] "
                               f"(vd epoch 0 -> 1970) bị loại.")
    df = df[~out_range].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("Không còn dòng nào sau khi kiểm tra timestamp/toạ độ.")
    rep["info"]["time_kind"] = info["kind"]
    rep["info"]["time_min"] = str(pd.Timestamp(df["sec"].min(), unit="s"))
    rep["info"]["time_max"] = str(pd.Timestamp(df["sec"].max(), unit="s"))
    if info.get("suspicious_numeric"):
        rep["warnings"].append("Cột time là số nhưng giá trị rất nhỏ (<1e8): có thể không phải epoch.")
    if info.get("tz_offset_in_strings"):
        rep["warnings"].append("Timestamp có múi giờ/offset: đã đổi sang UTC nên 'giờ' là giờ UTC, không phải giờ địa "
                               "phương. Nếu cần giờ địa phương hãy chuyển trước khi đưa vào.")
    date_only = float((np.mod(df["sec"].to_numpy(), 86400) == 0).mean())
    rep["info"]["date_only_frac"] = date_only
    if date_only > 0.9:
        rep["warnings"].append(f"{100 * date_only:.0f}% timestamp là 00:00:00 (chỉ có ngày): đặc trưng giờ trong ngày "
                               f"suy biến và cửa sổ '24h' tương đương '--window day'.")
    elif float((df["hour"] == 0).mean()) > 0.5:
        rep["warnings"].append("Hơn 50% check-in rơi vào giờ 0: kiểm tra lại múi giờ / định dạng time.")

    # 4) trùng lặp
    dup = df.duplicated(subset=["user", "poi", "sec"]).to_numpy()
    rep["info"]["duplicate_rows"] = int(dup.sum())
    if dedup and dup.any():
        rep["dropped"]["duplicates"] = int(dup.sum())
        df = df[~dup].reset_index(drop=True)
    ties = int(df.duplicated(subset=["user", "sec"], keep=False).sum())
    rep["info"]["same_user_same_time_rows"] = ties
    if ties:
        rep["warnings"].append(f"{ties:,} dòng cùng user cùng timestamp nhưng khác POI: thứ tự trong chuỗi lấy theo "
                               f"thứ tự file (không xác định theo thời gian).")

    # 5) POI có nhiều toạ độ
    g = df.groupby("poi").agg(lat_min=("lat", "min"), lat_max=("lat", "max"), lon_min=("lon", "min"),
                              lon_max=("lon", "max"))
    spread = haversine_km(g["lat_min"].to_numpy(), g["lon_min"].to_numpy(), g["lat_max"].to_numpy(),
                          g["lon_max"].to_numpy())
    rep["info"]["pois_coord_spread_gt_1km"] = int((spread > 1.0).sum())
    if (spread > 1.0).any():
        rep["warnings"].append(f"{int((spread > 1.0).sum()):,} POI có toạ độ lệch >1km giữa các dòng "
                               f"(dùng toạ độ trung bình; có thể trùng id).")

    rep["rows_out"] = len(df)
    if len(df) < 0.5 * n_in:
        raise ValueError(f"Mất {100 * (1 - len(df) / n_in):.0f}% dòng ở bước kiểm tra: {rep['dropped']}")
    return df.reset_index(drop=True), rep


# ----------------------------------------------------------------------------------------------
# Category (nhiều nhãn)
# ----------------------------------------------------------------------------------------------
def _is_listlike(v) -> bool:
    return isinstance(v, (list, tuple, set, np.ndarray)) or (hasattr(v, "__iter__") and not isinstance(v, (str, bytes)))


def detect_cat_sep(col: pd.Series, sample: int = 50000):
    vals = col.iloc[:: max(1, len(col) // sample)]
    strs = [v for v in vals if isinstance(v, str)]
    if not strs:
        return None
    best, frac = None, 0.0
    for sep in (",", ";", "|"):
        f = float(np.mean([sep in v for v in strs]))
        if f > frac:
            best, frac = sep, f
    return best if frac >= 0.01 else None


def canonicalize_categories(col: pd.Series, cat_sep="auto"):
    """Chuẩn hoá mỗi giá trị category thành chuỗi các nhãn nối bằng CAT_SEP. Trả về (Series, info)."""
    if cat_sep == "auto":
        sep = detect_cat_sep(col)
    elif cat_sep in (None, "", "none"):
        sep = None
    else:
        sep = cat_sep

    def canon(v):
        if _is_listlike(v):
            toks = [str(x).strip() for x in v]
        elif isinstance(v, str) and sep:
            toks = [t.strip() for t in v.split(sep)]
        else:
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            toks = [str(v).strip()]
        toks = [t for t in dict.fromkeys(toks) if t and t.lower() not in ("nan", "none", "null")]
        return CAT_SEP.join(toks)

    try:  # nhanh: chỉ xử lý giá trị duy nhất
        mapping = {u: canon(u) for u in col.unique()}
        out = col.map(mapping)
    except TypeError:  # giá trị không băm được (list/ndarray)
        out = col.map(canon)
    info = {"sep": sep if sep is not None else "(list/single)",
            "rows_multi_label_pct": float(out.str.contains(CAT_SEP, regex=False).mean() * 100)}
    return out, info


def build_poi_categories(df: pd.DataFrame, n_pois: int, max_cats: int = 6, min_cat_freq: int = 1):
    """df có cột p (POI đã mã hoá) và category (chuỗi đã canonical). Trả về (poi_cats [P, m], vocab, info).
    poi_cats dùng id = len(vocab) làm padding."""
    cnt = df.groupby(["p", "category"], sort=False).size().rename("n").reset_index()
    n_variants = cnt.groupby("p").size()
    top = (cnt.sort_values(["p", "n"], ascending=[True, False], kind="stable").drop_duplicates("p")
           .set_index("p")["category"])
    poi_tokens = {int(p): [t for t in key.split(CAT_SEP) if t] for p, key in top.items()}

    freq: dict = {}
    for toks in poi_tokens.values():
        for t in toks:
            freq[t] = freq.get(t, 0) + 1
    vocab_toks = sorted([t for t, c in freq.items() if c >= min_cat_freq], key=lambda t: (-freq[t], t))
    need_unk = any(not [t for t in toks if freq.get(t, 0) >= min_cat_freq] for toks in poi_tokens.values()) \
        or len(poi_tokens) < n_pois
    if need_unk:
        vocab_toks.append("<unk>")
    vocab = vocab_toks
    tid = {t: i for i, t in enumerate(vocab)}
    pad = len(vocab)

    rows, n_trunc = [], 0
    for p in range(n_pois):
        toks = [t for t in poi_tokens.get(p, []) if t in tid]
        if len(toks) > max_cats:
            n_trunc += 1
            toks = toks[:max_cats]
        if not toks:
            toks = ["<unk>"]
        rows.append([tid[t] for t in toks])
    m = max(len(r) for r in rows)
    mat = np.full((n_pois, m), pad, dtype="int64")
    for p, r in enumerate(rows):
        mat[p, :len(r)] = r
    n_per = (mat != pad).sum(1)
    info = dict(n_cats=len(vocab), pois_multi_label_pct=float((n_per > 1).mean() * 100),
                mean_cats_per_poi=float(n_per.mean()), max_cats_effective=int(m),
                pois_truncated_pct=float(n_trunc / n_pois * 100),
                pois_inconsistent_category=int((n_variants > 1).sum()))
    return mat, vocab, info


# ----------------------------------------------------------------------------------------------
# Chuỗi + chia dữ liệu
# ----------------------------------------------------------------------------------------------
def _window_ids(user: np.ndarray, t: np.ndarray, window_s: float | None, day: np.ndarray | None) -> np.ndarray:
    """Gán id chuỗi. user, t đã sắp theo (user, t). window_s: cửa sổ 24h tính từ check-in đầu tiên của chuỗi."""
    n = len(user)
    seq = np.empty(n, dtype=np.int64)
    if window_s is None:  # theo ngày lịch
        return (pd.DataFrame({"u": user, "d": day}).groupby(["u", "d"], sort=False).ngroup()
                .to_numpy().astype(np.int64))
    cur, start, prev_u = -1, 0.0, None
    for i in range(n):
        if user[i] != prev_u or t[i] - start >= window_s:
            cur += 1
            start = t[i]
            prev_u = user[i]
        seq[i] = cur
    return seq


@dataclass
class Prepared:
    n_users: int
    n_pois: int
    n_cats: int
    poi_lat: np.ndarray
    poi_lon: np.ndarray
    poi_cats: np.ndarray   # [P, m] id nhãn category của POI, padding = n_cats
    cat_vocab: list
    seqs: list             # mỗi phần tử: dict(user=int, poi=np.int64[k], hour=np.int64[k])
    split: dict            # {'train': [seq_id...], 'val': [...], 'test': [...]}
    seq_user: np.ndarray
    seq_start: np.ndarray  # epoch giây của check-in đầu chuỗi
    seq_end: np.ndarray    # epoch giây của check-in cuối chuỗi
    stats: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)
    user_ids: list = field(default_factory=list)   # user_ids[i] = mã khách gốc của số i
    poi_ids: list = field(default_factory=list)    # poi_ids[i]  = business_id của số i


def make_split(seq_user: np.ndarray, seq_start: np.ndarray, mode: str = "user", ratios=(0.8, 0.1, 0.1)):
    split = {"train": [], "val": [], "test": []}
    info = {"split_mode": mode, "eval_seqs_dropped_cold_user": 0}
    if mode == "user":
        for u in np.unique(seq_user):
            ids = np.where(seq_user == u)[0]
            ids = ids[np.argsort(seq_start[ids], kind="stable")]
            n = len(ids)
            n_val = max(1, int(round(n * ratios[1])))
            n_test = max(1, int(round(n * ratios[2])))
            n_train = n - n_val - n_test
            if n_train < 1:
                n_train, n_val, n_test = n - 2, 1, 1
                if n_train < 1:
                    continue
            split["train"] += ids[:n_train].tolist()
            split["val"] += ids[n_train:n_train + n_val].tolist()
            split["test"] += ids[n_train + n_val:].tolist()
    elif mode == "global_time":
        order = np.argsort(seq_start, kind="stable")
        n = len(order)
        n_tr, n_va = int(n * ratios[0]), int(n * ratios[1])
        split["train"] = order[:n_tr].tolist()
        va, te = order[n_tr:n_tr + n_va].tolist(), order[n_tr + n_va:].tolist()
        users_tr = set(seq_user[split["train"]].tolist())
        keep = lambda ids: [i for i in ids if int(seq_user[i]) in users_tr]  # noqa: E731
        info["eval_seqs_dropped_cold_user"] = (len(va) - len(keep(va))) + (len(te) - len(keep(te)))
        split["val"], split["test"] = keep(va), keep(te)
    else:
        raise ValueError("split_mode phải là 'user' hoặc 'global_time'")
    return split, info


def prepare(df: pd.DataFrame, window: str = "24h", min_poi: int = 10, min_user: int = 10,
            min_seq_len: int = 3, min_user_seqs: int = 4, apply_filter: bool = True,
            ratios=(0.8, 0.1, 0.1), split_mode: str = "user", cat_sep="auto", max_cats: int = 6,
            min_cat_freq: int = 1, min_year: int = 1990, max_year: int | None = None,
            dedup: bool = True) -> Prepared:
    if not set(CANON_COLS) <= set(df.columns):
        cmap = resolve_columns(list(df.columns))
        df = df.rename(columns={v: k for k, v in cmap.items()})
    df = df[CANON_COLS].copy()

    df, vrep = validate_and_clean(df, min_year, max_year, dedup)   # <- thêm sec, hour
    df["category"], cat_info = canonicalize_categories(df["category"], cat_sep)
    df["day"] = pd.to_datetime(df["sec"], unit="s").dt.date.astype(str)
    n0 = len(df)

    def build_seq(d: pd.DataFrame) -> pd.DataFrame:
        d = d.sort_values(["user", "sec"], kind="stable").reset_index(drop=True)
        if window == "24h":
            d["seq"] = _window_ids(d["user"].to_numpy(), d["sec"].to_numpy(), 24 * 3600.0, None)
        elif window == "day":
            d["seq"] = _window_ids(d["user"].to_numpy(), d["sec"].to_numpy(), None, d["day"].to_numpy())
        else:
            raise ValueError("window phải là '24h' hoặc 'day'")
        return d

    df = build_seq(df)
    if apply_filter:
        for _ in range(10):
            before = len(df)
            vc = df["poi"].value_counts()
            df = df[df["poi"].isin(vc.index[vc >= min_poi])]
            vc = df["user"].value_counts()
            df = df[df["user"].isin(vc.index[vc >= min_user])]
            df = build_seq(df)
            sl = df.groupby("seq")["poi"].transform("size")
            df = df[sl >= min_seq_len]
            df = build_seq(df)
            ns = df.groupby("user")["seq"].nunique()
            df = df[df["user"].isin(ns.index[ns >= min_user_seqs])]
            if len(df) == before:
                break
        df = build_seq(df)
    if len(df) == 0:
        raise ValueError("Không còn dữ liệu sau khi lọc. Hạ ngưỡng lọc hoặc kiểm tra dữ liệu.")

    # mã hoá id
    u_codes, user_ids = pd.factorize(df["user"])
    p_codes, poi_ids = pd.factorize(df["poi"])   # giữ lại bảng đổi mã để dùng lúc dự đoán
    df["u"], df["p"] = u_codes, p_codes
    n_users, n_pois = int(u_codes.max()) + 1, int(p_codes.max()) + 1
    g = df.groupby("p").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    poi_lat = np.zeros(n_pois, dtype="float64")
    poi_lon = np.zeros(n_pois, dtype="float64")
    poi_lat[g.index.values] = g["lat"].values
    poi_lon[g.index.values] = g["lon"].values
    poi_cats, cat_vocab, cinfo = build_poi_categories(df, n_pois, max_cats, min_cat_freq)
    if cinfo["pois_inconsistent_category"]:
        vrep["warnings"].append(f"{cinfo['pois_inconsistent_category']:,} POI có category khác nhau giữa các dòng "
                                f"(dùng giá trị xuất hiện nhiều nhất).")

    # tách thành các chuỗi (df đã sắp theo seq)
    seq_arr = df["seq"].to_numpy()
    bounds = np.flatnonzero(np.diff(seq_arr)) + 1
    first = np.r_[0, bounds]
    last = np.r_[bounds - 1, len(df) - 1]
    poi_chunks = np.split(p_codes.astype("int64"), bounds)
    hour_chunks = np.split(df["hour"].to_numpy().astype("int64"), bounds)
    seq_user = u_codes[first].astype("int64")
    sec_arr = df["sec"].to_numpy()
    seq_start, seq_end = sec_arr[first], sec_arr[last]
    seqs = [dict(user=int(seq_user[i]), poi=poi_chunks[i], hour=hour_chunks[i]) for i in range(len(first))]

    split, sinfo = make_split(seq_user, seq_start, split_mode, ratios)

    stats = dict(rows_raw=vrep["rows_in"], rows_clean=n0, rows_kept=len(df), n_users=n_users, n_pois=n_pois,
                 n_cats=cinfo["n_cats"], n_seqs=len(seqs), n_train_seq=len(split["train"]),
                 n_val_seq=len(split["val"]), n_test_seq=len(split["test"]), window=window,
                 split_mode=split_mode, eval_seqs_dropped_cold_user=sinfo["eval_seqs_dropped_cold_user"],
                 category=dict(cat_info, **cinfo))
    return Prepared(n_users=n_users, n_pois=n_pois, n_cats=cinfo["n_cats"], poi_lat=poi_lat, poi_lon=poi_lon,
                    poi_cats=poi_cats, cat_vocab=cat_vocab, seqs=seqs, split=split, seq_user=seq_user,
                    seq_start=seq_start, seq_end=seq_end, stats=stats, report=vrep,
                    user_ids=list(user_ids), poi_ids=list(poi_ids))


# ----------------------------------------------------------------------------------------------
# Đồ thị + đặc trưng ngữ cảnh (chỉ từ chuỗi train)
# ----------------------------------------------------------------------------------------------
def build_graph(prep: Prepared, train_seq_ids, dist_edges_km=None, self_loops: bool = True,
                max_neighbors: int | None = None) -> dict:
    """Trả về dict numpy:
       edge_src, edge_dst : cạnh chuyển tiếp src -> dst (duy nhất), có thêm self-loop
       d_out [P, B]       : phân phối khoảng cách các chuyển tiếp ĐI RA từ POI (chuẩn hoá tổng = 1)
       d_in  [P, B]       : phân phối khoảng cách các chuyển tiếp ĐI VÀO POI
       t_freq [P, 24]     : tần suất check-in theo giờ (chuẩn hoá tổng = 1), chỉ từ train
       cat_ids [P, m]     : id các nhãn category của POI (padding = n_cats)
    max_neighbors: nếu đặt, mỗi POI đích chỉ giữ tối đa k POI nguồn có số lần chuyển tiếp nhiều nhất
                   (giảm RAM/thời gian trên dữ liệu lớn; chỉ cắt cạnh GAT, d_out/d_in/t_freq vẫn tính từ mọi chuyển tiếp train).
    """
    edges = list(dist_edges_km or DEFAULT_DIST_EDGES_KM)
    n_bins = len(edges) + 1
    P = prep.n_pois
    src_l, dst_l, hr_poi, hr_hour = [], [], [], []
    for sid in train_seq_ids:
        s = prep.seqs[sid]
        p = s["poi"]
        if len(p) >= 2:
            src_l.append(p[:-1])
            dst_l.append(p[1:])
        hr_poi.append(p)
        hr_hour.append(s["hour"])
    if not src_l:
        raise ValueError("Tập train không có chuyển tiếp nào.")
    src = np.concatenate(src_l)
    dst = np.concatenate(dst_l)

    dist = haversine_km(prep.poi_lat[src], prep.poi_lon[src], prep.poi_lat[dst], prep.poi_lon[dst])
    bins = np.digitize(dist, edges)  # 0..len(edges)
    d_out = np.zeros((P, n_bins), dtype="float32")
    d_in = np.zeros((P, n_bins), dtype="float32")
    np.add.at(d_out, (src, bins), 1.0)
    np.add.at(d_in, (dst, bins), 1.0)
    for m in (d_out, d_in):
        s = m.sum(1, keepdims=True)
        np.divide(m, s, out=m, where=s > 0)

    hp = np.concatenate(hr_poi)
    hh = np.concatenate(hr_hour)
    t_freq = np.zeros((P, 24), dtype="float32")
    np.add.at(t_freq, (hp, hh), 1.0)
    s = t_freq.sum(1, keepdims=True)
    np.divide(t_freq, s, out=t_freq, where=s > 0)

    # cạnh duy nhất (+ self-loop)
    key, cnt = np.unique(src.astype("int64") * P + dst.astype("int64"), return_counts=True)
    not_self = (key // P) != (key % P)       # self-loop được thêm riêng ở dưới, không chiếm chỗ của hàng xóm thật
    key, cnt = key[not_self], cnt[not_self]
    if max_neighbors is not None:
        if max_neighbors < 1:
            raise ValueError("max_neighbors phải >= 1")
        k_dst = key % P
        order = np.lexsort((-cnt, k_dst))          # theo dst, trong mỗi dst: số lần giảm dần
        k_sorted = k_dst[order]
        first = np.r_[0, np.flatnonzero(np.diff(k_sorted)) + 1]
        rank = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)]))
        key = key[order[rank < max_neighbors]]
    if self_loops:
        key = np.unique(np.concatenate([key, np.arange(P, dtype="int64") * P + np.arange(P, dtype="int64")]))
    e_src, e_dst = key // P, key % P
    return dict(edge_src=e_src.astype("int64"), edge_dst=e_dst.astype("int64"), d_out=d_out, d_in=d_in,
                t_freq=t_freq, cat_ids=prep.poi_cats.astype("int64"), n_dist_bins=n_bins,
                dist_edges_km=edges, max_neighbors=max_neighbors)


def audit_leakage(prep: Prepared, graph: dict, raise_on_fail: bool = True) -> dict:
    """Kiểm tra rò rỉ. Mục 'hard' phải đều True, nếu không raise AssertionError.
    Đồ thị/đặc trưng được DỰNG LẠI từ chuỗi train bằng đường code khác (vòng lặp Python + bincount) rồi đối chiếu."""
    hard: dict = {}
    soft: dict = {}
    sp = {k: np.asarray(v, dtype=np.int64) for k, v in prep.split.items()}
    S = {k: set(v.tolist()) for k, v in sp.items()}
    st = prep.seq_start
    hard["splits_disjoint"] = not (S["train"] & S["val"] or S["train"] & S["test"] or S["val"] & S["test"])

    mode = prep.stats.get("split_mode", "user")
    if mode == "user":
        by: dict = {}
        for k in ("train", "val", "test"):
            for sid in sp[k]:
                by.setdefault(int(prep.seq_user[sid]), {"train": [], "val": [], "test": []})[k].append(st[sid])
        ok = True
        for d in by.values():
            for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
                if d[a] and d[b] and not max(d[a]) < min(d[b]):
                    ok = False
        hard["per_user_chronological"] = ok
        if len(sp["train"]) and (len(sp["val"]) + len(sp["test"])):
            ev = np.concatenate([sp["val"], sp["test"]])
            soft["eval_seqs_earlier_than_latest_train_of_any_user_pct"] = float(
                100 * np.mean(st[ev] < st[sp["train"]].max()))
    else:
        tr_max = st[sp["train"]].max()
        va, te = st[sp["val"]], st[sp["test"]]
        hard["global_chronological"] = bool((len(va) == 0 or tr_max <= va.min()) and
                                            (len(te) == 0 or tr_max <= te.min()) and
                                            (len(va) == 0 or len(te) == 0 or va.max() <= te.min()))

    users_tr = set(prep.seq_user[sp["train"]].tolist())
    hard["eval_users_have_train_data"] = all(int(prep.seq_user[s]) in users_tr
                                             for k in ("val", "test") for s in sp[k])
    if prep.stats.get("window") == "24h":
        hard["window_24h_span"] = bool(((prep.seq_end - prep.seq_start) < 86400).all())

    # --- dựng lại độc lập từ train ---
    P = prep.n_pois
    ta, tb, hp, hh = [], [], [], []
    for sid in sp["train"]:
        s = prep.seqs[sid]
        p, h = s["poi"].tolist(), s["hour"].tolist()
        ta.extend(p[:-1])
        tb.extend(p[1:])
        hp.extend(p)
        hh.extend(h)
    ref = {(a, b) for a, b in zip(ta, tb) if a != b}
    ge = {(a, b) for a, b in zip(graph["edge_src"].tolist(), graph["edge_dst"].tolist()) if a != b}
    # nếu đã cắt bớt hàng xóm (max_neighbors) thì cạnh chỉ cần là TẬP CON của cạnh train; không được có cạnh lạ
    hard["graph_edges_only_from_train"] = (ge <= ref) if graph.get("max_neighbors") else (ge == ref)
    soft["graph_extra_edges"] = len(ge - ref)
    soft["graph_missing_edges"] = len(ref - ge)

    cnt = np.bincount(np.asarray(hp) * 24 + np.asarray(hh), minlength=P * 24).reshape(P, 24).astype("float64")
    s = cnt.sum(1, keepdims=True)
    ref_t = np.divide(cnt, s, out=np.zeros_like(cnt), where=s > 0)
    hard["t_freq_only_from_train"] = bool(np.allclose(ref_t, graph["t_freq"], atol=1e-6))

    ta_a, tb_a = np.asarray(ta, dtype=np.int64), np.asarray(tb, dtype=np.int64)
    edges = graph.get("dist_edges_km", DEFAULT_DIST_EDGES_KM)
    nb = len(edges) + 1
    bins = np.digitize(haversine_km(prep.poi_lat[ta_a], prep.poi_lon[ta_a], prep.poi_lat[tb_a], prep.poi_lon[tb_a]),
                       edges)
    for name, idx in (("d_out_only_from_train", ta_a), ("d_in_only_from_train", tb_a)):
        c = np.bincount(idx * nb + bins, minlength=P * nb).reshape(P, nb).astype("float64")
        ss = c.sum(1, keepdims=True)
        r = np.divide(c, ss, out=np.zeros_like(c), where=ss > 0)
        hard[name] = bool(np.allclose(r, graph["d_out" if "out" in name else "d_in"], atol=1e-6))

    # --- thông tin mềm ---
    seen = np.zeros(P, bool)
    seen[np.asarray(hp, dtype=np.int64)] = True
    for k in ("val", "test"):
        if len(sp[k]):
            tg = np.array([prep.seqs[s]["poi"][-1] for s in sp[k]])
            soft[f"{k}_target_unseen_in_train_pct"] = float(100 * (~seen[tg]).mean())
    ev_pois = set()
    for k in ("val", "test"):
        for s in sp[k]:
            ev_pois.update(prep.seqs[s]["poi"].tolist())
    soft["pois_only_in_val_test"] = int(sum(1 for p in ev_pois if not seen[p]))
    soft["note"] = ("min_poi/min_user được đếm trên toàn bộ dữ liệu (kể cả val/test) - cách làm chuẩn; "
                    "toạ độ/category POI là thuộc tính tĩnh lấy từ mọi dòng.")

    rep = {"ok": bool(all(hard.values())), "hard": hard, "soft": soft}
    if raise_on_fail and not rep["ok"]:
        bad = [k for k, v in hard.items() if not v]
        raise AssertionError(f"Audit rò rỉ THẤT BẠI: {bad}")
    return rep


# ----------------------------------------------------------------------------------------------
# Mẫu huấn luyện / đánh giá
# ----------------------------------------------------------------------------------------------
class SeqSamples:
    """Mỗi mẫu = (tiền tố của chuỗi, POI kế tiếp).
       train : mọi tiền tố độ dài >= 1  (dự đoán POI thứ t+1 từ POI 1..t)
       eval  : chỉ tiền tố đầy đủ (dự đoán POI cuối từ phần còn lại của chuỗi)  (giống CFPRec/CLSPRec)
    """

    def __init__(self, prep: Prepared, seq_ids, mode: str, max_len: int = 50):
        self.prep, self.max_len = prep, max_len
        items = []
        for sid in seq_ids:
            k = len(prep.seqs[sid]["poi"])
            if mode == "train":
                items += [(sid, e) for e in range(1, k)]
            else:
                items.append((sid, k - 1))
        self.items = np.array(items, dtype="int64").reshape(-1, 2)

    def __len__(self):
        return len(self.items)

    def collate(self, idx):
        import torch
        rows = self.items[idx]
        B = len(rows)
        L = min(self.max_len, int(rows[:, 1].max()))
        poi = np.zeros((B, L), dtype="int64")
        hour = np.zeros((B, L), dtype="int64")
        length = np.zeros(B, dtype="int64")
        user = np.zeros(B, dtype="int64")
        target = np.zeros(B, dtype="int64")
        for b, (sid, e) in enumerate(rows):
            s = self.prep.seqs[sid]
            lo = max(0, e - self.max_len)
            n = e - lo
            poi[b, :n] = s["poi"][lo:e]
            hour[b, :n] = s["hour"][lo:e]
            length[b] = n
            user[b] = s["user"]
            target[b] = s["poi"][e]
        return dict(poi=torch.from_numpy(poi), hour=torch.from_numpy(hour), length=torch.from_numpy(length),
                    user=torch.from_numpy(user), target=torch.from_numpy(target))


# ----------------------------------------------------------------------------------------------
# Cache (kèm meta để không dùng nhầm cache cũ khi đổi tham số dữ liệu / split)
# ----------------------------------------------------------------------------------------------
def save_prepared(prep: Prepared, graph: dict, path: str, meta: dict | None = None):
    with open(path, "wb") as f:
        pickle.dump(dict(version=CACHE_VERSION, meta=meta or {}, prep=prep, graph=graph), f)


def load_prepared(path: str, meta: dict | None = None):
    """Trả về (prep, graph) hoặc (None, reason) nếu cache không dùng được."""
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
    except Exception as e:  # noqa: BLE001
        return None, f"không đọc được cache ({e})"
    if not isinstance(obj, dict) or obj.get("version") != CACHE_VERSION:
        return None, "cache phiên bản cũ"
    if meta is not None and obj.get("meta") != meta:
        diff = sorted(k for k in set(meta) | set(obj.get("meta", {})) if meta.get(k) != obj.get("meta", {}).get(k))
        return None, f"tham số dữ liệu đã đổi so với lúc tạo cache: {diff}"
    return (obj["prep"], obj["graph"]), None
