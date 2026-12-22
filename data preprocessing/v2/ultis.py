import numpy as np
import json
import logging
import re
from collections import Counter, defaultdict
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from cycler import cycler
import seaborn as sns
import itertools

WINDOW = pd.Timedelta(hours=24)
DEFAULT_COLS = ["user_id", "business_id", "date", "text"]

# ========================= CREATE ========================= 

def create_checkin(review: pd.DataFrame, tip: pd.DataFrame, cols: list = None):
    cols = list(cols) if cols is not None else list(DEFAULT_COLS)

    required = {"user_id", "business_id", "date"}
    if not required.issubset(cols):
        raise ValueError(f"`cols` phải chứa tối thiểu {sorted(required)}")
    absent = [c for c in cols if c not in review.columns or c not in tip.columns]
    if absent:
        raise KeyError(f"Cột {absent} không có đủ ở cả review và tip")

    check_in = pd.concat([review[cols], tip[cols]], ignore_index=True)
    check_in["date"] = pd.to_datetime(check_in["date"])
    return check_in


def split_window(ts, window: pd.Timedelta = WINDOW):
    """Chia chuỗi thời gian (đã sort) thành các cửa sổ `window` bắt đầu từ checkin đầu mỗi cửa sổ."""
    t = ts.values
    w = np.timedelta64(int(window.total_seconds()), "s")
    labels = np.empty(len(t), dtype=np.int64)
    s, k = 0, 0
    while s < len(t):
        e = np.searchsorted(t, t[s] + w, side="right")       # checkin cuối cùng nằm trong [t[s], t[s]+window]
        labels[s:e] = k
        k += 1
        s = e
    return labels


def create_sequences(poi: pd.DataFrame, checkin: pd.DataFrame, MODE, MERGE_CONSECUTIVE, window: pd.Timedelta = WINDOW): 
    if MODE not in ("gap", "window"):
        raise ValueError(f"MODE phải là 'gap' hoặc 'window', nhận được {MODE!r}")

    for c in ("user_id", "business_id", "date", "text"):
        if c not in checkin.columns:
            raise KeyError(f"checkin thiếu cột '{c}' (xem create_checkin / DEFAULT_COLS)")

    # Hòa thời gian (cùng user, cùng date) -> giữ thứ tự dòng đầu vào (_ord). Với create_checkin, review đứng trước
    # tip nên khi review và tip của cùng POI trùng date, merge_consecutive giữ lại review.
    check_in = (checkin.assign(_ord=np.arange(len(checkin)))
                .sort_values(["user_id", "date", "_ord"])
                .drop(columns="_ord")
                .reset_index(drop=True))

    # ----- Gán chỉ số chuỗi (seq_idx) cho từng checkin của mỗi user -----
    if MODE == "gap":
        new_seq = check_in.groupby("user_id")["date"].diff() > window      # dòng đầu của user là NaT -> False
        check_in["seq_idx"] = new_seq.groupby(check_in["user_id"]).cumsum().astype(int)
    else:
        check_in["seq_idx"] = check_in.groupby("user_id")["date"].transform(lambda s: split_window(s, window))

    # ----- Gom thành các chuỗi checkin -----
    sequences = (
        check_in.groupby(["user_id", "seq_idx"], sort=True)
        .agg(business_ids=("business_id", list),
            dates=("date", list),
            texts=("text", list),
            n=("business_id", "size"),
            start=("date", "min"),
            end=("date", "max"))
        .reset_index()
    )
    sequences_raw = sequences.copy()

    # ----- Gộp các poi liên tiếp trong chuỗi checkin -----
    def merge_consecutive(bids, dates, texts):
        """Với mỗi cụm POI liên tiếp giống nhau, giữ checkin đầu tiên (sớm nhất) cùng date, text của nó."""
        keep = [0] + [i for i in range(1, len(bids)) if bids[i] != bids[i - 1]]
        return [bids[i] for i in keep], [dates[i] for i in keep], [texts[i] for i in keep]

    if MERGE_CONSECUTIVE:
        res = [merge_consecutive(b, d, t)
            for b, d, t in zip(sequences_raw["business_ids"], sequences_raw["dates"], sequences_raw["texts"])]
        sequences["business_ids"] = [r[0] for r in res]
        sequences["dates"]        = [r[1] for r in res]
        sequences["texts"]        = [r[2] for r in res]

    sequences["n_raw"] = sequences_raw["n"]
    sequences["n"]     = sequences["business_ids"].map(len)
    sequences["start"] = sequences["dates"].map(lambda d: d[0])
    sequences["end"]   = sequences["dates"].map(lambda d: d[-1])

    return sequences


def create_trajectory(sequences: pd.DataFrame, col: str = "texts"):
    # ----- Gom thành Trajectory = tập các chuỗi checkin của mỗi user -----
    # {user_id: [ [(business_id, date, text), ...],   <- chuỗi 1
    #             [(business_id, date, text), ...],   <- chuỗi 2
    #             ... ]}
    trajectory_u = {
        u: [list(zip(b, d, t)) for b, d, t in zip(g["business_ids"], g["dates"], g[col])]
        for u, g in sequences.groupby("user_id", sort=True)
    }

    trajectory_poi = {u: [[c[0] for c in seq] for seq in seqs] for u, seqs in trajectory_u.items()}

    return trajectory_u, trajectory_poi


# ========================= EXPORT ========================= 
_WRITERS = {
    "csv":     lambda df, out, **kw: df.to_csv(out, index=False, **kw),
    "tsv":     lambda df, out, **kw: df.to_csv(out, sep="\t", index=False, **kw),
    "parquet": lambda df, out, **kw: df.to_parquet(out, index=False, **kw),
    "xlsx":    lambda df, out, **kw: df.to_excel(out, index=False, **kw),
    "json":    lambda df, out, **kw: df.to_json(out, orient="records", force_ascii=False, **kw),
    "feather": lambda df, out, **kw: df.to_feather(out, **kw),
    "pkl":     lambda df, out, **kw: df.to_pickle(out, **kw),
}

_READERS = {
    "csv":     lambda p, **kw: pd.read_csv(p, **kw),
    "tsv":     lambda p, **kw: pd.read_csv(p, sep="\t", **kw),
    "parquet": lambda p, **kw: pd.read_parquet(p, **kw),
    "xlsx":    lambda p, **kw: pd.read_excel(p, **kw),
    "json":    lambda p, **kw: pd.read_json(p, orient="records", **kw),
    "feather": lambda p, **kw: pd.read_feather(p, **kw),
    "pkl":     lambda p, **kw: pd.read_pickle(p, **kw),
}


def _norm_type(file_type: str) -> str:
    ft = file_type.lower().lstrip(".")
    if ft not in _WRITERS:
        raise ValueError(f"Định dạng '{ft}' chưa hỗ trợ. Chọn: {list(_WRITERS)}")
    return ft


def export_df(df: pd.DataFrame, path: str, file_type: str = "parquet", **kwargs) -> Path:
    file_type = _norm_type(file_type)
    out = Path(path).with_suffix(f".{file_type}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _WRITERS[file_type](df, out, **kwargs)
    return out


def export_trajectory(trajectory: dict, path: str, file_type: str = "parquet",
                    seq_name: str = "sequences", checkpoint_name: str = "checkpoints.json",
                    value_col: str = "text", **kwargs) -> Path:    
    """Mỗi một user là một folder riêng lưu tất cả chuỗi checkin theo thời gian trong một file parquet, lưu các checkpoint đầu chuỗi trong một file json"""
    file_type = _norm_type(file_type)
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)

    for user_id, seqs in trajectory.items():
        uid = str(user_id)
        if any(ch in uid for ch in '/\\:*?"<>|') or uid in ("", ".", ".."):
            raise ValueError(f"user_id không hợp lệ làm tên thư mục: {uid!r}")

        seqs = [s for s in seqs if len(s) > 0]
        if not seqs:
            continue
        for s in seqs:
            if len(s[0]) != 3:
                raise ValueError("Mỗi checkin phải là tuple (business_id, date, text) - hãy truyền trajectory_u, "
                                 "không phải trajectory_poi")
        seqs = sorted(seqs, key=lambda s: s[0][1])            # chuỗi theo thời gian bắt đầu

        rows = [(k, b, d, t) for k, seq in enumerate(seqs) for (b, d, t) in seq]
        df = pd.DataFrame(rows, columns=["seq_idx", "business_id", "date", value_col])
        df["date"] = pd.to_datetime(df["date"])

        user_dir = root / uid
        user_dir.mkdir(parents=True, exist_ok=True)
        _WRITERS[file_type](df, user_dir / f"{seq_name}.{file_type}", **kwargs)

        checkpoints = [
            {"seq_idx": k,
             "business_id": seq[0][0],
             "date": pd.Timestamp(seq[0][1]).isoformat(),
             "n_checkin": len(seq)}
            for k, seq in enumerate(seqs)
        ]
        with open(user_dir / checkpoint_name, "w", encoding="utf-8") as f:
            json.dump({"user_id": uid, "n_sequence": len(seqs), "checkpoints": checkpoints},
                      f, ensure_ascii=False, indent=2)

    return root


def load_trajectory(path: str, file_type: str = "parquet", seq_name: str = "sequences",
                    value_col: str = "text", **kwargs) -> dict:
    """Đọc lại thư mục do export_trajectory tạo -> trajectory_u cùng cấu trúc ban đầu."""
    file_type = _norm_type(file_type)
    trajectory = {}
    for user_dir in sorted(p for p in Path(path).iterdir() if p.is_dir()):
        df = _READERS[file_type](user_dir / f"{seq_name}.{file_type}", **kwargs)
        df["date"] = pd.to_datetime(df["date"])
        trajectory[user_dir.name] = [
            list(zip(g["business_id"], g["date"], g[value_col]))
            for _, g in df.groupby("seq_idx", sort=True)
        ]
    return trajectory


# ========================= ANALYSIS ========================= 
def is_missing(value):
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, np.ndarray)):
        return len(value) == 0
    return pd.isna(value)


def create_summary(df):
    """Missing / unique cho MỌI cột (kể cả string). Cột list-like không hash được -> unique = '-'."""
    summary = pd.DataFrame(index=df.columns)
    summary["dtype"] = df.dtypes

    missing, unique = {}, {}
    for c in df.columns:
        s = df[c]
        is_na = s.isnull()
        first = s.dropna().iloc[:1]
        if len(first) and isinstance(first.iloc[0], str):            # chuỗi rỗng cũng tính là missing
            is_na = is_na | s.str.strip().eq("").fillna(False)
        missing[c] = int(is_na.sum())
        try:
            unique[c] = int(s[~is_na].nunique())
        except TypeError:                                            # list / ndarray -> unhashable
            unique[c] = "-"

    summary["missing"] = pd.Series(missing)
    summary["missing_%"] = (summary["missing"] / max(len(df), 1) * 100).round(2)
    summary["unique"] = pd.Series(unique)
    summary[["missing", "missing_%", "unique"]] = summary[["missing", "missing_%", "unique"]].astype(object)
    return summary


def print_stats(tag, poi, ck):
    print(f"{tag:7s} | poi: {len(poi):>8,} | checkin: {len(ck):>9,} | user: {ck['user_id'].nunique():>8,}")


def to_cats(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, str):
        return [c.strip() for c in x.split(",") if c.strip()]
    return [str(c).strip() for c in x if str(c).strip()]


def statistics(trajectory_u: dict, trajectory_poi: dict, poi: pd.DataFrame, checkin: pd.DataFrame, cat_column: str = "categories", more_info: bool = True):
    n_user = len(trajectory_u)
    n_seq  = sum(len(seqs) for seqs in trajectory_u.values())
    n_ck   = sum(len(s) for seqs in trajectory_u.values() for s in seqs)

    poi_set = {p for seqs in trajectory_poi.values() for s in seqs for p in s}
    n_poi  = len(poi_set)

    pdf = poi if "business_id" in poi.columns else poi.reset_index()
    pdf = pdf[pdf["business_id"].isin(poi_set)]

    cat_set = set()
    for x in pdf[cat_column]:
        cat_set.update(to_cats(x))
    n_cat = len(cat_set)

    n_poi_no_info = len(poi_set - set(pdf["business_id"]))

    print(f"{'user':>10s} | {'poi':>10s} | {'category':>10s} | {'check-in':>10s} | {'sequence':>10s}")
    print(f"{n_user:>10,} | {n_poi:>10,} | {n_cat:>10,} | {n_ck:>10,} | {n_seq:>10,}")
    if more_info:
        print(f"\nPOI không có trong bảng POI (không có category): {n_poi_no_info:,}")
        print(f"POI có category rỗng: {sum(len(to_cats(x)) == 0 for x in pdf[cat_column]):,}")


# ========================= PROCESSING ========================= 
# 1) Chuẩn hóa 'category': categories = [nhánh chính, nhánh phụ]
def _clean_cat(s):
    """Đổi dấu nháy ’ -> ', gộp khoảng trắng, bỏ khoảng trắng hai đầu."""
    return re.sub(r"\s+", " ", str(s).replace("’", "'")).strip()


def _norm_cat(s):
    """Khóa so khớp tên category: không phân biệt hoa thường."""
    return _clean_cat(s).casefold()


def load_category_tree(path="category.txt") -> dict:
    """Đọc từ điển category của Yelp: dòng "k. <tên>" là nhánh chính, các dòng bên dưới là nhánh phụ của nhánh đó.
    Một nhánh phụ có thể thuộc nhiều nhánh (vd Hotels thuộc Event Planning & Services và Hotels & Travel)."""
    roots, label_roots, canon, file_order = [], {}, {}, {}
    current = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name = _clean_cat(line)
        if not name:
            continue
        m = re.match(r"^\d+\.\s*(.+)$", name)
        if m:
            current = m.group(1)
            roots.append(current)
            canon[_norm_cat(current)] = current
            continue
        if current is None:
            raise ValueError(f"Nhánh phụ '{name}' nằm trước nhánh chính đầu tiên trong {path}")
        name = canon.setdefault(_norm_cat(name), name)            # chính tả chuẩn theo từ điển
        file_order.setdefault(name, len(file_order))
        label_roots.setdefault(name, [])
        if current not in label_roots[name]:
            label_roots[name].append(current)

    root_set = set(roots)
    assert not root_set & set(label_roots), "Tên nhánh chính trùng tên nhánh phụ"

    # Tên có dấu phẩy (vd "Beer, Wine & Spirits") bị tách vụn trong categories_list -> lưu sẵn các mảnh để ghép lại
    comma_names = {tuple(_norm_cat(p) for p in n.split(",")): n for n in canon.values() if "," in n}
    return {"roots": roots, "root_set": root_set, "root_rank": {r: i for i, r in enumerate(roots)},
            "label_roots": label_roots, "canon": canon, "file_order": file_order,
            "comma_names": comma_names, "max_parts": max(map(len, comma_names), default=1)}


def parse_category_labels(items, tree: dict) -> list:
    """Chuẩn hóa nhãn của 1 business: ghép tên bị tách ở dấu phẩy, đưa về chính tả của từ điển
    (không phân biệt hoa thường, dấu ’), bỏ trùng và giữ thứ tự."""
    items = [str(x) for x in items]
    comma_names, canon = tree["comma_names"], tree["canon"]
    out, i = [], 0
    while i < len(items):
        for k in range(min(tree["max_parts"], len(items) - i), 1, -1):    # thử ghép k mảnh, dài trước
            key = tuple(_norm_cat(x) for x in items[i:i + k])
            if key in comma_names:
                out.append(comma_names[key])
                i += k
                break
        else:
            out.append(canon.get(_norm_cat(items[i]), _clean_cat(items[i])))
            i += 1
    return list(dict.fromkeys(x for x in out if x))


def build_category_stats(labels, tree: dict, min_cooc_share: float = 0.5) -> dict:
    """Thống kê trên toàn bộ business (labels: Series/list các list nhãn đã chuẩn hóa):
    - popularity: số business mang mỗi nhãn
    - learned: nhãn ngoài từ điển -> nhánh có nhãn gốc đi kèm nó nhiều nhất (cần >= min_cooc_share số business
      mang nhãn; hòa -> thuộc nhiều nhánh), ignored: nhãn ngoài từ điển không đạt ngưỡng
    - label_roots_all: từ điển + learned
    - branch_size: số business có ít nhất 1 nhãn (gốc hoặc phụ) thuộc nhánh"""
    roots, root_set, label_roots = tree["roots"], tree["root_set"], tree["label_roots"]

    popularity = Counter(x for ls in labels for x in ls)
    unknown = [x for x in popularity if x not in root_set and x not in label_roots]

    # Yelp luôn gắn kèm nhãn gốc cấp 1 của nhãn con -> nhánh của nhãn lạ = nhãn gốc đi kèm nó nhiều nhất
    cooc = {x: Counter() for x in unknown}
    for ls in labels:
        explicit_roots = [x for x in ls if x in root_set]
        for x in ls:
            if x in cooc:
                cooc[x].update(explicit_roots)

    learned, cooc_share = {}, {}
    for x in unknown:
        if cooc[x]:
            top = max(cooc[x].values())
            if top / popularity[x] >= min_cooc_share:
                learned[x] = [r for r in roots if cooc[x][r] == top]
                cooc_share[x] = top / popularity[x]
    ignored = [x for x in unknown if x not in learned]
    label_roots_all = {**label_roots, **learned}

    branch_size = Counter(r for ls in labels
                          for r in {r for x in ls for r in ([x] if x in root_set else label_roots_all.get(x, []))})

    return {"popularity": popularity, "unknown": unknown, "learned": learned, "cooc_share": cooc_share,
            "ignored": ignored, "label_roots_all": label_roots_all, "branch_size": branch_size}


def choose_category(labels: list, tree: dict, stats: dict) -> tuple:
    """Chọn (nhánh chính, category phụ, cách chọn, số phiếu) cho 1 business.
    - Bỏ phiếu: nhãn gốc 1 phiếu cho nhánh đó; nhãn phụ 1 phiếu chia đều cho các nhánh chứa nó.
    - Hòa phiếu: nhánh có nhãn phụ -> nhánh mà nhãn phụ mạnh nhất tiêu biểu nhất (popularity / branch_size)
      -> nhánh lớn hơn -> thứ tự trong file.
    - Category phụ: nhãn phụ phổ biến nhất của business trong nhánh chính (hòa -> thứ tự file);
      không có nhãn phụ -> category phụ = nhánh chính ("fallback")."""
    root_set, root_rank, file_order = tree["root_set"], tree["root_rank"], tree["file_order"]
    label_roots_all, popularity, branch_size = stats["label_roots_all"], stats["popularity"], stats["branch_size"]

    score, subs = defaultdict(float), defaultdict(list)
    for x in labels:
        if x in root_set:                                     # nhãn gốc: 1 phiếu cho nhánh đó
            score[x] += 1
        elif x in label_roots_all:                            # nhãn phụ: 1 phiếu chia đều cho các nhánh chứa nó
            rs = label_roots_all[x]
            for r in rs:
                score[r] += 1 / len(rs)
                subs[r].append(x)
    if not score:
        return None, None, "unresolved", 0.0

    def rank_key(r):
        typicality = max((popularity[x] / branch_size[r] for x in subs[r]), default=0.0)
        return (round(score[r], 9), bool(subs[r]), typicality, branch_size[r], -root_rank[r])

    ranked = sorted(score, key=rank_key, reverse=True)
    main = ranked[0]
    if not subs[main]:                                        # chỉ có nhãn gốc -> category phụ = chính nhánh đó
        return main, main, "fallback", score[main]
    sub = max(subs[main], key=lambda x: (popularity[x], -file_order.get(x, len(file_order))))
    tie = len(ranked) > 1 and round(score[ranked[1]], 9) == round(score[main], 9)
    return main, sub, ("tie-break" if tie else "vote"), score[main]


def assign_categories(business: pd.DataFrame, review: pd.DataFrame, tip: pd.DataFrame,
                      path="category.txt", min_cooc_share: float = 0.5):
    """Chạy toàn bộ thuật toán 1.11, không sửa DataFrame đầu vào.
    Trả về (business, review, tip, category_mapping, info):
    - business: categories = [nhánh chính, category phụ], đã xóa cột categories_list và business không nhận diện
      được nhãn nào (unresolved) cùng review, tip của chúng
    - category_mapping: categories gốc -> (chính, phụ, cách chọn, số phiếu), giữ cả business unresolved
    - info: tree, stats, labels, chosen, n_comma_fixed, unresolved_ids để thống kê / kiểm tra"""
    assert "categories_list" in business.columns, \
        "1.11 đã chạy rồi (categories đã là [chính, phụ]) -> chạy lại notebook từ đầu"

    tree = load_category_tree(path)
    labels = business["categories_list"].map(lambda items: parse_category_labels(items, tree))
    n_comma_fixed = int(sum(len(ls) < len(raw) for ls, raw in zip(labels, business["categories_list"])))

    stats = build_category_stats(labels, tree, min_cooc_share)
    chosen = pd.DataFrame([choose_category(ls, tree, stats) for ls in labels], index=business.index,
                          columns=["category_main", "category_sub", "rule", "main_score"])

    category_mapping = pd.concat(
        [business[["business_id", "categories"]].rename(columns={"categories": "categories_original"}), chosen], axis=1)

    # Business không nhận diện được nhãn nào (kỳ vọng 0) -> xóa cùng review, tip
    unresolved = chosen["category_main"].isna()
    unresolved_ids = set(business.loc[unresolved, "business_id"])
    business = business.loc[~unresolved].copy()
    if unresolved_ids:
        review = review.loc[~review["business_id"].isin(unresolved_ids)].copy()
        tip = tip.loc[~tip["business_id"].isin(unresolved_ids)].copy()
    chosen = chosen.loc[~unresolved]

    business["categories"] = pd.Series([[m, s] for m, s in zip(chosen["category_main"], chosen["category_sub"])],
                                       index=business.index, dtype=object)
    business = business.drop(columns=["categories_list"])

    info = {"tree": tree, "stats": stats, "labels": labels, "chosen": chosen,
            "n_comma_fixed": n_comma_fixed, "unresolved_ids": unresolved_ids}
    return business, review, tip, category_mapping, info


def check_categories(business: pd.DataFrame, info: dict):
    """Kiểm tra kết quả 1.11, sai ở đâu sẽ raise AssertionError ở đó."""
    chosen, labels = info["chosen"], info["labels"]
    root_set, label_roots_all = info["tree"]["root_set"], info["stats"]["label_roots_all"]
    main_s, sub_s = chosen["category_main"], chosen["category_sub"]

    assert "categories_list" not in business.columns, "Chưa xóa cột categories_list"
    assert business.index.equals(chosen.index), "business và chosen lệch dòng"
    assert business["categories"].map(len).eq(2).all(), "Có business không đúng 2 category"
    assert main_s.isin(root_set).all(), "Có nhánh chính không thuộc các nhánh của từ điển"
    assert all(s == m if r == "fallback" else (s in own and m in label_roots_all[s])
               for m, s, r, own in zip(main_s, sub_s, chosen["rule"], labels.loc[chosen.index])), \
        "Có category phụ không phải nhãn của business hoặc không thuộc nhánh chính"


def category_tables(info: dict):
    """Trả về (learned_df, main_summary):
    - learned_df: nhãn ngoài từ điển đã học được nhánh (số business, nhánh, tỷ lệ đồng xuất hiện với nhãn gốc)
    - main_summary: mỗi nhánh chính: số business, %, số category phụ, top 3 category phụ"""
    stats, chosen = info["stats"], info["chosen"]
    learned = stats["learned"]
    learned_df = (pd.DataFrame({"label": list(learned),
                                "n_business": [stats["popularity"][x] for x in learned],
                                "branches": [", ".join(learned[x]) for x in learned],
                                "share": [stats["cooc_share"][x] for x in learned]})
                  .sort_values("n_business", ascending=False, ignore_index=True))

    main_summary = (chosen.groupby("category_main")["category_sub"]
                    .agg(n_business="size", n_sub="nunique",
                         top_sub=lambda s: ", ".join(f"{k} ({v:,})" for k, v in s.value_counts().head(3).items()))
                    .sort_values("n_business", ascending=False))
    main_summary.insert(1, "%", (main_summary["n_business"] / max(len(chosen), 1) * 100).round(2))
    return learned_df, main_summary


# 2) Loại bỏ POI < 10 checkin
def eliminate_poi(poi: pd.DataFrame, checkin: pd.DataFrame, threshold: int = 10):
    poi_cnt = checkin.groupby("business_id").size()
    # Chỉ giữ POI vừa đủ ngưỡng vừa có trong bảng POI -> checkin không trỏ tới POI không tồn tại
    poi_keep = poi_cnt[poi_cnt >= threshold].index.intersection(poi["business_id"])

    poi_new = poi[poi["business_id"].isin(poi_keep)].copy()
    checkin_new  = checkin[checkin["business_id"].isin(poi_keep)].copy()

    return poi_new, checkin_new


# 3) Loại bỏ user < 10 checkin
def eliminate_user_checkin(checkin: pd.DataFrame, threshold: int = 10):
    user_cnt  = checkin.groupby("user_id").size()
    user_keep = user_cnt[user_cnt >= threshold].index

    checkin_new = checkin[checkin["user_id"].isin(user_keep)].copy()
    return checkin_new


# 4) Loại bỏ chuỗi checkin (sequence) < 3 POI
def eliminate_sequence(sequences, threshold: int = 3, is_poi_unique: bool = False):
    """Giữ sequence có >= threshold POI.

    is_poi_unique=False (mặc định): đếm số checkin `n` SAU khi đã gộp POI liên tiếp giống nhau
    (create_sequences(..., MERGE_CONSECUTIVE=True)) -> A-B-C, A-B-A, A-B-A-C hợp lệ; A-A-B (-> A-B) không hợp lệ.
    is_poi_unique=True: đếm số POI khác nhau -> A-B-A chỉ tính là 2.
    """
    sequences = sequences.copy()
    sequences["n_unique"] = sequences["business_ids"].map(lambda b: len(set(b)))
    cnt_col = "n_unique" if is_poi_unique else "n"

    sequences_result = sequences[sequences[cnt_col] >= threshold].reset_index(drop=True)

    return sequences_result


# 5) Loại bỏ user < 4 sequence
def eliminate_user_sequence(sequences, threshold: int = 4):
    seq_per_user = sequences.groupby("user_id")["seq_idx"].transform("size")
    sequences_result  = sequences[seq_per_user >= threshold].reset_index(drop=True)

    return sequences_result


# ========================= ĐỒNG BỘ POI - CHECKIN - SEQUENCE =========================
# Nguồn chuẩn: sequences  ->  checkins = bung từng phần tử của sequences  ->  pois = POI có trong checkins
LIST_TO_ITEM = {"business_ids": "business_id", "dates": "date", "texts": "text", "sentiments": "sentiment"}


def sync_poi(poi: pd.DataFrame, checkin: pd.DataFrame) -> pd.DataFrame:
    """Lọc lại POI theo checkin (checkin làm mốc): chỉ giữ POI có xuất hiện trong checkin."""
    return poi[poi["business_id"].isin(checkin["business_id"].unique())].reset_index(drop=True)


def finalize_sequences(sequences: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa sequences sau khi lọc xong:
    - sắp theo (user_id, start); đánh số lại seq_idx liên tục 0..k-1 cho từng user (theo thời gian bắt đầu)
    - thêm sequence_id duy nhất toàn cục (0..N-1)
    - tính lại n, start, end từ danh sách dates; bỏ cột phụ n_unique."""
    seq = sequences.drop(columns=["n_unique"], errors="ignore")
    seq = seq.sort_values(["user_id", "start"], kind="stable").reset_index(drop=True)
    seq["seq_idx"] = seq.groupby("user_id").cumcount()
    seq["n"] = seq["business_ids"].map(len)
    seq["start"] = seq["dates"].map(lambda d: d[0])
    seq["end"] = seq["dates"].map(lambda d: d[-1])
    seq.insert(0, "sequence_id", np.arange(len(seq), dtype="int64"))
    return seq


def sequences_to_checkins(sequences: pd.DataFrame) -> pd.DataFrame:
    """Bung sequences thành bảng checkin: 1 dòng = 1 phần tử của 1 sequence (đã gộp POI liên tiếp).
    Cột: sequence_id, user_id, seq_idx, pos (vị trí trong sequence), business_id, date, [text], [sentiment]."""
    list_cols = [c for c in LIST_TO_ITEM if c in sequences.columns]
    ck = (sequences[["sequence_id", "user_id", "seq_idx", *list_cols]]
          .explode(list_cols, ignore_index=True)
          .rename(columns={c: LIST_TO_ITEM[c] for c in list_cols}))
    ck.insert(3, "pos", ck.groupby("sequence_id").cumcount().astype("int64"))
    ck["date"] = pd.to_datetime(ck["date"])
    if "sentiment" in ck.columns:
        ck["sentiment"] = ck["sentiment"].astype("int64")
    return ck


def check_sync(poi: pd.DataFrame, checkin: pd.DataFrame, sequences: pd.DataFrame,
               min_seq_len: int = 3, min_seq_per_user: int = 4) -> dict:
    """Kiểm tra poi / checkins / sequences khớp nhau hoàn toàn. Sai ở đâu sẽ raise AssertionError ở đó."""
    seq_pois = {b for bs in sequences["business_ids"] for b in bs}

    # --- Khóa ---
    assert poi["business_id"].is_unique, "poi: business_id bị trùng"
    assert sequences["sequence_id"].is_unique, "sequences: sequence_id bị trùng"
    assert not sequences.duplicated(["user_id", "seq_idx"]).any(), "sequences: (user_id, seq_idx) bị trùng"
    assert not checkin.duplicated(["sequence_id", "pos"]).any(), "checkins: (sequence_id, pos) bị trùng"

    # --- Tập POI, user, sequence giống nhau ở cả 3 bảng ---
    assert set(poi["business_id"]) == set(checkin["business_id"]) == seq_pois, "Tập POI giữa 3 bảng không khớp"
    assert set(checkin["user_id"]) == set(sequences["user_id"]), "Tập user giữa checkins và sequences không khớp"
    assert set(checkin["sequence_id"]) == set(sequences["sequence_id"]), "Tập sequence_id không khớp"

    # --- Số dòng & nội dung từng sequence dựng lại từ checkins phải trùng khớp ---
    assert sequences["n"].equals(sequences["business_ids"].map(len)), "sequences: n != len(business_ids)"
    assert len(checkin) == int(sequences["n"].sum()), "Số checkin != tổng n của sequences"
    rebuilt = (checkin.sort_values(["sequence_id", "pos"])
               .groupby("sequence_id")
               .agg(user_id=("user_id", "first"), seq_idx=("seq_idx", "first"),
                    business_ids=("business_id", list), dates=("date", list)))
    s = sequences.set_index("sequence_id").loc[rebuilt.index]
    assert (rebuilt["user_id"] == s["user_id"]).all() and (rebuilt["seq_idx"] == s["seq_idx"]).all(), \
        "user_id / seq_idx của checkins khác sequences"
    assert all(list(a) == list(b) for a, b in zip(rebuilt["business_ids"], s["business_ids"])), \
        "Danh sách POI dựng lại từ checkins khác sequences"
    assert all([pd.Timestamp(x) for x in a] == [pd.Timestamp(x) for x in b]
               for a, b in zip(rebuilt["dates"], s["dates"])), "Danh sách date dựng lại từ checkins khác sequences"

    # --- Tính hợp lệ bên trong sequences ---
    assert (sequences["start"] == sequences["dates"].map(lambda d: d[0])).all(), "start != dates[0]"
    assert (sequences["end"] == sequences["dates"].map(lambda d: d[-1])).all(), "end != dates[-1]"
    assert sequences["dates"].map(lambda d: all(d[i] <= d[i + 1] for i in range(len(d) - 1))).all(), \
        "dates trong sequence không tăng dần"
    assert sequences["business_ids"].map(lambda b: all(b[i] != b[i + 1] for i in range(len(b) - 1))).all(), \
        "Còn 2 POI liên tiếp giống nhau trong sequence"
    seq_sorted = sequences.sort_values(["user_id", "seq_idx"])
    assert (seq_sorted.groupby("user_id").cumcount() == seq_sorted["seq_idx"]).all(), \
        "seq_idx không liên tục 0..k-1 trong từng user"
    assert (seq_sorted.groupby("user_id")["start"].diff().dropna() >= pd.Timedelta(0)).all(), \
        "seq_idx không theo thứ tự thời gian bắt đầu"
    assert (sequences["n"] >= min_seq_len).all(), f"Có sequence < {min_seq_len} POI"
    assert (sequences.groupby("user_id").size() >= min_seq_per_user).all(), f"Có user < {min_seq_per_user} sequence"

    return {"poi": len(poi), "checkin": len(checkin), "sequence": len(sequences),
            "user": sequences["user_id"].nunique(),
            "min_checkin_per_poi": int(checkin.groupby("business_id").size().min())}


# ========================= VISUALIZATION =========================
cool_palette = [
    "#0A4D68",  # Deep Ocean Blue
    "#088395",  # Teal
    "#05BFDB",  # Cyan
    "#00FFCA",  # Bright Aqua
    "#7BD3EA",  # Soft Sky
    "#A1C2BD",  # Muted Sage
    "#5C8374",  # Deep Teal Green
    "#183D3D",  # Dark Forest
    "#93B1A6",  # Soft Mint
    "#40A2E3",  # Bright Blue
]

PRIMARY      = cool_palette[0]   # Deep Ocean
SECONDARY    = cool_palette[1]   # Teal
ACCENT       = cool_palette[2]   # Cyan
HIGHLIGHT    = cool_palette[3]   # Bright Aqua
BACKGROUND   = "#F7FBFC"         # Nền rất nhạt
TEXT_COLOR   = "#0A4D68"


def set_plot_style():
    """Áp dụng theme chung cho toàn bộ biểu đồ của notebook."""
    sns.set_theme(
        style="whitegrid",
        palette=cool_palette,
        font_scale=1.1,
        rc={
            "figure.figsize": (11, 6),
            "figure.dpi": 120,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.labelweight": "medium",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "axes.prop_cycle": cycler(color=cool_palette),
            "grid.color": "#D0E8F2",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.edgecolor": "#0A4D68",
            "axes.linewidth": 1.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    plt.rcParams.update({
        "text.color": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
    })
    # DejaVu Sans không có weight "medium" (axes.labelweight) -> matplotlib tự dùng 400, tắt cảnh báo lặp lại
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


CA_PROVINCES = {"AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT"}
US_STATES = {"AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY",
             "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND",
             "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
             "DC", "PR", "VI", "GU", "AS", "MP"}                      # gồm thủ đô DC và các vùng lãnh thổ
COUNTRY_COLOR = {"Mỹ": PRIMARY, "Canada": ACCENT, "Khác": cool_palette[5]}

_thousands = mtick.FuncFormatter(lambda x, _: f"{x:,.0f}")


def _compact_num(x, _=None):
    """1,500,000 -> 1.5M | 25,000 -> 25K | 800 -> 800 (nhãn trục gọn, không chồng nhau)."""
    for div, unit in ((1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:,.1f}".rstrip("0").rstrip(".") + unit
    return f"{x:,.0f}"


_compact = mtick.FuncFormatter(_compact_num)


def _pct(part, total):
    p = part / total if total else 0.0
    return "<0.1%" if 0 < p < 0.001 else f"{p:.1%}"


def _country(code):
    if code in CA_PROVINCES:
        return "Canada"
    if code in US_STATES:
        return "Mỹ"
    return "Khác"


def _bar_labels(ax, bars, values, total):
    """Ghi 'số lượng (tỷ lệ %)' ở cuối mỗi thanh ngang, chừa chỗ bên phải cho nhãn."""
    xmax = max(values) if len(values) else 1
    for b, v in zip(bars, values):
        ax.text(b.get_width() + xmax * 0.01, b.get_y() + b.get_height() / 2, f"{v:,} ({_pct(v, total)})",
                va="center", ha="left", fontsize=9, color=TEXT_COLOR)
    ax.set_xlim(0, xmax * 1.22)
    ax.xaxis.set_major_formatter(_compact)
    ax.xaxis.set_major_locator(mtick.MaxNLocator(6))


def poi_region_table(pois: pd.DataFrame, business: pd.DataFrame) -> pd.DataFrame:
    """Số POI theo bang / tỉnh (cột `state` của business): state, country, n_poi, %."""
    df = pois[["business_id"]].merge(business[["business_id", "state"]], on="business_id", how="left")
    counts = (df["state"].fillna("Không rõ").value_counts()
              .rename_axis("state").reset_index(name="n_poi"))
    counts["country"] = counts["state"].map(_country)
    counts["%"] = (counts["n_poi"] / counts["n_poi"].sum() * 100).round(2)
    return counts


# Ranh giới bang / tỉnh: Natural Earth 1:50m admin-1 (public domain), tải 1 lần rồi dùng bản lưu ở máy
NE_ADMIN1_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
                 "ne_50m_admin_1_states_provinces.geojson")
MAP_CRS = "ESRI:102008"           # North America Albers Equal Area Conic: giữ đúng tỉ lệ diện tích -> mật độ so sánh được
POI_DENSITY_CMAP = LinearSegmentedColormap.from_list(  # 1 tông màu, nhạt -> đậm = thưa -> dày
    "poi_density", ["#7BD3EA", "#05BFDB", "#088395", "#0A4D68"])


def load_us_canada_boundaries(path, url: str = NE_ADMIN1_URL):
    """GeoDataFrame các bang (Mỹ) / tỉnh (Canada) ở hệ tọa độ MAP_CRS. Chưa có file ở `path` thì tải từ `url`."""
    import geopandas as gpd
    import urllib.request

    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    g = gpd.read_file(path)
    return g.loc[g["adm0_a3"].isin(["USA", "CAN"]), ["adm0_a3", "postal", "name", "geometry"]].to_crs(MAP_CRS)


def _grid_density(x, y, cell_m: float, smooth_m: float):
    """Mật độ điểm (điểm / km²) tại vị trí từng điểm: đếm theo lưới ô vuông cạnh cell_m (mét)
    rồi làm mịn Gauss bán kính smooth_m -> tương đương KDE nhưng chạy nhanh với ~100K điểm."""
    from scipy.ndimage import gaussian_filter

    ix = ((x - x.min()) // cell_m).astype(int)
    iy = ((y - y.min()) // cell_m).astype(int)
    grid = np.zeros((ix.max() + 1, iy.max() + 1))
    np.add.at(grid, (ix, iy), 1)
    grid = gaussian_filter(grid, sigma=smooth_m / cell_m, mode="constant")
    return grid[ix, iy] / (cell_m / 1000) ** 2


def plot_poi_map(pois: pd.DataFrame, business: pd.DataFrame, boundary_path, cell_km: float = 2.0,
                 smooth_km: float = 5.0, label_cell_km: float = 150.0, label_min_share: float = 0.01,
                 show_hawaii: bool = False) -> pd.DataFrame:
    """Bản đồ Mỹ và Canada, mỗi chấm là 1 POI, màu = mật độ POI quanh điểm đó (POI / km², thang log).
    - Chấm dày hơn được vẽ sau (nằm trên) để vùng dày đặc không bị chấm thưa che.
    - Ghi tên thành phố phổ biến nhất của mỗi cụm POI chiếm >= label_min_share tổng số POI
      (cụm = ô lưới label_cell_km; 2 nhãn gần nhau hơn 1 ô thì giữ nhãn của cụm lớn hơn).
    - Khung bản đồ: toàn bộ Mỹ và Canada, trừ Hawaii (show_hawaii=False), POI ngoài khung được ghi chú.
    Trả về bảng số POI theo bang / tỉnh (poi_region_table)."""
    import matplotlib.patheffects as pe

    regions = load_us_canada_boundaries(boundary_path)
    if not show_hawaii:
        regions = regions[regions["postal"] != "HI"]

    df = _poi_points(pois, business, cell_km, smooth_km)
    xmin, ymin, xmax, ymax = regions.total_bounds
    inside = df["x"].between(xmin, xmax) & df["y"].between(ymin, ymax)
    shown = df[inside].sort_values("density")                 # chấm dày vẽ sau -> nằm trên

    fig, ax = plt.subplots(figsize=(14, 10))
    regions.plot(ax=ax, color=BACKGROUND, edgecolor=cool_palette[5], linewidth=0.4)
    regions.dissolve("adm0_a3").boundary.plot(ax=ax, color=cool_palette[6], linewidth=0.9)
    sc = ax.scatter(shown["x"], shown["y"], c=shown["density"], s=4, cmap=POI_DENSITY_CMAP,
                    norm=_density_norm(df["density"]), linewidths=0, rasterized=True)
    _density_colorbar(fig, sc, ax, smooth_km, shrink=0.55)

    # ----- Nhãn cụm POI: thành phố phổ biến nhất của cụm -----
    for c in _poi_clusters(df[inside], label_cell_km, label_min_share).itertuples():
        ax.annotate(f"{c.city} ({_compact_num(c.n)})", (c.x, c.y), xytext=(7, 5), textcoords="offset points",
                    fontsize=9, color=TEXT_COLOR, fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    n_out = int((~inside).sum())
    note = f"{len(df):,} POI" + (f" | {n_out:,} POI nằm ngoài khung bản đồ (vd Hawaii)" if n_out else "")
    ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=9, color=TEXT_COLOR)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_axis_off()
    ax.set_title("Phân bố POI tại Mỹ và Canada (màu theo mật độ POI)")
    plt.tight_layout()
    plt.show()
    return poi_region_table(pois, business)


def plot_poi_clusters(pois: pd.DataFrame, business: pd.DataFrame, boundary_path, window_km: float = 100.0,
                      cell_km: float = 2.0, smooth_km: float = 5.0, label_cell_km: float = 150.0,
                      label_min_share: float = 0.01, ncols: int = 4, scalebar_km: float = 20.0) -> pd.DataFrame:
    """Phóng to từng cụm POI của bản đồ (cùng cụm, cùng cách tính mật độ và cùng thang màu với plot_poi_map).
    - Mỗi khung là hình vuông cạnh window_km, đặt tâm tại điểm có mật độ POI cao nhất của cụm, cùng tỉ lệ
      giữa các khung nên so sánh trực tiếp được độ rộng và độ dày của các đô thị.
    Trả về bảng các cụm: city, state, n_poi (trong khung), max_density (POI / km²)."""
    import matplotlib.patheffects as pe

    regions = load_us_canada_boundaries(boundary_path)
    df = _poi_points(pois, business, cell_km, smooth_km).sort_values("density")
    norm = _density_norm(df["density"])
    clusters = _poi_clusters(df, label_cell_km, label_min_share)
    if clusters.empty:
        print(f"Không có cụm nào chiếm >= {label_min_share:.0%} tổng số POI")
        return pd.DataFrame(columns=["city", "state", "n_poi", "max_density"])

    nrows = int(np.ceil(len(clusters) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.4 * nrows), squeeze=False, layout="constrained")
    half, rows = window_km * 1000 / 2, []
    for ax, c in zip(axes.flat, clusters.itertuples()):
        x0, x1, y0, y1 = c.peak_x - half, c.peak_x + half, c.peak_y - half, c.peak_y + half
        win = df[df["x"].between(x0, x1) & df["y"].between(y0, y1)]

        regions.plot(ax=ax, color=BACKGROUND, edgecolor=cool_palette[5], linewidth=0.8)
        sc = ax.scatter(win["x"], win["y"], c=win["density"], s=2.5, cmap=POI_DENSITY_CMAP, norm=norm,
                        linewidths=0, rasterized=True)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")                                     # geopandas tự ghi "Easting / Northing [metre]"
        ax.set_ylabel("")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(cool_palette[5])
        ax.set_title(f"{c.city}, {c.state}\n{len(win):,} POI | tối đa {win['density'].max():,.1f} POI/km²",
                     fontsize=11)

        # Thước tỉ lệ góc dưới trái (viền trắng để không lẫn vào chấm POI)
        halo = [pe.withStroke(linewidth=4, foreground="white")]
        sx, sy = x0 + 0.05 * (x1 - x0), y0 + 0.06 * (y1 - y0)
        ax.plot([sx, sx + scalebar_km * 1000], [sy, sy], color=TEXT_COLOR, lw=2, solid_capstyle="butt",
                path_effects=halo, zorder=5)
        ax.text(sx + scalebar_km * 500, sy + 0.02 * (y1 - y0), f"{scalebar_km:g} km",
                ha="center", va="bottom", fontsize=8, color=TEXT_COLOR, path_effects=halo, zorder=5)
        rows.append((c.city, c.state, len(win), round(float(win["density"].max()), 2)))
    for ax in axes.flat[len(clusters):]:
        ax.set_visible(False)

    _density_colorbar(fig, sc, axes, smooth_km, shrink=0.5)
    fig.suptitle(f"Phóng to các cụm POI (mỗi khung {window_km:g} × {window_km:g} km, cùng thang màu với bản đồ)",
                 fontsize=15, fontweight="bold", color=TEXT_COLOR)
    plt.show()
    return pd.DataFrame(rows, columns=["city", "state", "n_poi", "max_density"])


def _poi_points(pois: pd.DataFrame, business: pd.DataFrame, cell_km: float, smooth_km: float) -> pd.DataFrame:
    """POI kèm city, state, tọa độ chiếu (x, y mét, MAP_CRS) và mật độ POI quanh điểm (POI / km²)."""
    import geopandas as gpd

    df = pois[["business_id", "longitude", "latitude"]].merge(
        business[["business_id", "city", "state"]], on="business_id", how="left")
    pts = gpd.GeoSeries(gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326").to_crs(MAP_CRS)
    df["x"], df["y"] = pts.x.to_numpy(), pts.y.to_numpy()
    df["density"] = _grid_density(df["x"].to_numpy(), df["y"].to_numpy(), cell_km * 1000, smooth_km * 1000)
    return df


def _density_norm(density) -> LogNorm:
    """Thang màu log chung cho bản đồ và các khung phóng to: phân vị 1% -> 99.5% của mật độ."""
    vmin, vmax = np.percentile(density, [1, 99.5])
    return LogNorm(vmin=max(vmin, 1e-3), vmax=vmax)


def _density_colorbar(fig, mappable, ax, smooth_km: float, shrink: float):
    cbar = fig.colorbar(mappable, ax=ax, shrink=shrink, pad=0.01, extend="both")
    cbar.set_label(f"Mật độ POI (POI / km², làm mịn bán kính ~{smooth_km:g} km)")
    cbar.ax.yaxis.set_major_locator(mtick.LogLocator(subs=(1, 2, 5)))
    cbar.ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:g}"))
    cbar.ax.yaxis.set_minor_formatter(mtick.NullFormatter())
    return cbar


def _poi_clusters(df: pd.DataFrame, cell_km: float, min_share: float) -> pd.DataFrame:
    """Cụm POI = ô lưới cạnh cell_km có >= min_share tổng số POI. Hai cụm cách nhau < 1 ô thì chỉ giữ cụm lớn hơn.
    Mỗi cụm: n, (x, y) trung vị (vị trí nhãn), (peak_x, peak_y) điểm mật độ cao nhất (tâm khung phóng to),
    city / state phổ biến nhất."""
    cell = cell_km * 1000
    d = df.assign(city=df["city"].fillna("?"), state=df["state"].fillna("?"),
                  key=list(zip((df["x"] // cell).astype(int), (df["y"] // cell).astype(int))))
    peak = d.loc[d.groupby("key")["density"].idxmax(), ["key", "x", "y"]].rename(columns={"x": "peak_x", "y": "peak_y"})
    clusters = (d.groupby("key")
                .agg(n=("x", "size"), x=("x", "median"), y=("y", "median"),
                     city=("city", lambda s: s.mode().iat[0]), state=("state", lambda s: s.mode().iat[0]))
                .reset_index().merge(peak, on="key"))
    clusters = clusters[clusters["n"] >= min_share * len(d)].sort_values("n", ascending=False)

    keep, placed = [], []
    for i, c in clusters.iterrows():
        if all(np.hypot(c["x"] - px, c["y"] - py) > cell for px, py in placed):
            keep.append(i)
            placed.append((c["x"], c["y"]))
    return clusters.loc[keep].reset_index(drop=True)


def plot_poi_by_region(pois: pd.DataFrame, business: pd.DataFrame) -> pd.DataFrame:
    """Biểu đồ thanh ngang: số POI theo bang / tỉnh (cột `state` của business), tô màu theo quốc gia.
    Trả về bảng state, country, n_poi, %."""
    counts = poi_region_table(pois, business)

    fig, ax = plt.subplots(figsize=(11, max(5, 0.38 * len(counts) + 1.5)))
    bars = ax.barh(counts["state"], counts["n_poi"], color=counts["country"].map(COUNTRY_COLOR), height=0.7)
    ax.invert_yaxis()                                                 # nhiều nhất ở trên cùng
    _bar_labels(ax, bars, counts["n_poi"].tolist(), counts["n_poi"].sum())

    by_country = counts.groupby("country")["n_poi"].sum().sort_values(ascending=False)
    ax.legend(handles=[Patch(color=COUNTRY_COLOR[c], label=f"{c}: {n:,} POI ({_pct(n, by_country.sum())})")
                       for c, n in by_country.items()],
              title="Quốc gia", loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set(title="Số lượng POI theo bang / tỉnh (Mỹ và Canada)", xlabel="Số POI", ylabel="Bang / tỉnh")
    plt.tight_layout()
    plt.show()
    return counts


def plot_checkin_per_poi(checkins: pd.DataFrame, bins: int = 60, clip_q: float = 0.99) -> pd.Series:
    """Histogram số checkin của mỗi POI, kèm đường trung vị và trung bình.
    Phân phối đuôi dài -> trục x chỉ vẽ tới phân vị `clip_q`, số POI vượt ngưỡng được ghi chú trên biểu đồ.
    Bin có độ rộng là số nguyên cố định (mỗi bin chứa cùng số giá trị nguyên) để chiều cao cột không bị răng cưa.
    Trả về thống kê mô tả của số checkin / POI."""
    cnt = checkins.groupby("business_id").size()
    lo, clip = int(cnt.min()), int(np.ceil(cnt.quantile(clip_q)))
    width = max(1, int(np.ceil((clip - lo + 1) / bins)))
    edges = np.arange(lo - 0.5, clip + width + 0.5, width)
    n_hidden = int((cnt > edges[-1]).sum())

    fig, ax = plt.subplots()
    ax.hist(cnt[cnt <= edges[-1]], bins=edges, color=PRIMARY, edgecolor="white", linewidth=0.8)
    ax.axvline(cnt.median(), color=ACCENT, lw=2, ls="--", label=f"Trung vị = {cnt.median():,.0f}")
    ax.axvline(cnt.mean(), color=cool_palette[6], lw=2, ls=":", label=f"Trung bình = {cnt.mean():,.1f}")
    ax.legend(loc="upper right")
    if n_hidden:
        ax.text(0.98, 0.78, f"Không hiển thị {n_hidden:,} POI ({_pct(n_hidden, len(cnt))}) có > {edges[-1]:,.0f} checkin\n"
                            f"(nhiều nhất: {cnt.max():,} checkin)",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT_COLOR)
    ax.xaxis.set_major_formatter(_thousands)
    ax.yaxis.set_major_formatter(_thousands)
    ax.set_xlim(lo - width, edges[-1] + width)
    ax.grid(axis="x", visible=False)
    ax.set(title="Phân phối số lượng checkin theo từng POI",
           xlabel=f"Số checkin của một POI (mỗi cột = {width} giá trị)", ylabel="Số POI")
    plt.tight_layout()
    plt.show()
    return cnt.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]).rename("checkin / POI")


def plot_checkin_by_category(checkins: pd.DataFrame, pois: pd.DataFrame, top_sub: int = 15):
    """Hai biểu đồ thanh ngang: số checkin theo nhánh chính (categories[0]) và top `top_sub` category phụ
    (categories[1], ghi kèm nhánh chính). Trả về (by_main, by_sub)."""
    cat = pois.set_index("business_id")["categories"]
    df = pd.DataFrame({"category_main": checkins["business_id"].map(cat.map(lambda c: c[0])),
                       "category_sub": checkins["business_id"].map(cat.map(lambda c: c[1]))}).dropna()
    total = len(df)

    by_main = df["category_main"].value_counts().rename_axis("category_main").reset_index(name="n_checkin")
    n_poi = cat.map(lambda c: c[0]).value_counts()
    by_main["n_poi"] = by_main["category_main"].map(n_poi).fillna(0).astype(int)
    by_main["%"] = (by_main["n_checkin"] / total * 100).round(2)

    by_sub = df.value_counts().head(top_sub).reset_index(name="n_checkin")
    by_sub["%"] = (by_sub["n_checkin"] / total * 100).round(2)
    sub_labels = [s if s == m else f"{s} ({m})" for m, s in zip(by_sub["category_main"], by_sub["category_sub"])]

    n_rows = max(len(by_main), len(by_sub))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, max(6, 0.38 * n_rows + 1.5)))
    for ax, labels, values, color, title, ylabel in (
            (ax1, by_main["category_main"], by_main["n_checkin"], PRIMARY, "Theo nhánh chính", "Nhánh chính"),
            (ax2, sub_labels, by_sub["n_checkin"], SECONDARY, f"Top {len(by_sub)} category phụ",
             "Category phụ (nhánh chính)")):
        bars = ax.barh(labels, values, color=color, height=0.7)
        ax.invert_yaxis()
        _bar_labels(ax, bars, values.tolist(), total)
        ax.grid(axis="y", visible=False)
        ax.set(title=title, xlabel="Số checkin", ylabel=ylabel)
    fig.suptitle("Phân phối số lượng checkin theo category", fontsize=16, fontweight="bold", color=TEXT_COLOR)
    plt.tight_layout()
    plt.show()
    return by_main, by_sub
