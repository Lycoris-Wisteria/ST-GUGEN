"""Chia checkin thành train / val / test theo mục 3.1 của kịch bản thực nghiệm.

- Đơn vị chia là chuỗi (quỹ đạo 24 giờ): cả chuỗi thuộc đúng một tập.
- Chia riêng cho từng user theo thứ tự thời gian bắt đầu của chuỗi: chuỗi sớm nhất -> train,
  tiếp theo -> val, muộn nhất -> test.
- Tỉ lệ 80/10/10 theo CLAUDE.md mục 5.3. User có m chuỗi:
      n_train = floor(0.8 m);  rest = m - n_train;  n_test = ceil(rest / 2);  n_val = rest - n_test
  Mọi user đều có train và test; user ít chuỗi có thể không có val (m = 4 -> 3/0/1, m = 5 -> 4/0/1).
- Kiểm tra thứ tự thời gian: trong từng user, mọi checkin train < mọi checkin val < mọi checkin test
  (so sánh chặt). Nếu vi phạm, script dừng và không ghi file.
  Không đảm bảo thứ tự thời gian giữa các user khác nhau (giới hạn của cách chia theo user, CLAUDE.md mục 12).
- Không ngẫu nhiên: cùng dữ liệu luôn cho cùng phép chia, dùng chung cho mọi seed và cho cả hai bản có/không cảm xúc.
- Giữ nguyên checkin ở POI chưa xuất hiện trong train (chỉ thống kê tỷ lệ).

Đầu vào: data/processed/final/checkins.parquet và data/processed/final/poi.parquet.
Đầu ra: data/{train,val,test}/checkins.parquet, mỗi dòng một checkin, sắp theo user_id, date, seq_idx, pos.
(sequence_id, pos) là khoá duy nhất của một checkin, dùng để ghép nhãn sentiment về sau.
Lưu ý khi dùng: đồ thị, độ phổ biến POI, bảng mã id chỉ được dựng từ train (hoặc train + val ở bước 5.2.2),
và không dùng sentiment của chính checkin cần dự đoán làm đầu vào.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CHECKINS_PATH = DATA_DIR / "processed" / "final" / "PA" / "checkins.parquet"
POI_PATH = DATA_DIR / "processed" / "final" / "PA" / "poi.parquet"

TRAIN_RATIO = 0.8
SPLITS = ["train", "val", "test"]
COLUMNS = ["user_id", "sequence_id", "seq_idx", "pos", "business_id", "categories",
           "longitude", "latitude", "date", "text"]


def load():
    checkins = pd.read_parquet(CHECKINS_PATH)
    if checkins.duplicated(["sequence_id", "pos"]).any():
        raise ValueError("(sequence_id, pos) không duy nhất trong checkins.parquet")

    poi = pd.read_parquet(POI_PATH, columns=["business_id", "categories", "longitude", "latitude"])
    checkins = checkins.merge(poi, on="business_id", how="left", validate="many_to_one")
    if checkins["longitude"].isna().any():
        raise ValueError("Có business_id trong checkins không tìm thấy trong poi.parquet")
    return checkins


def sequence_table(checkins):
    """Mỗi chuỗi một dòng: user, seq_idx, thời điểm bắt đầu và kết thúc."""
    return (checkins.groupby("sequence_id")
            .agg(user_id=("user_id", "first"), seq_idx=("seq_idx", "first"),
                 n_user=("user_id", "nunique"), start=("date", "min"), end=("date", "max"))
            .reset_index())


def assign_split(checkins):
    """Trả về Series sequence_id -> train/val/test."""
    seqs = sequence_table(checkins)
    if (seqs["n_user"] > 1).any():
        raise ValueError("Có chuỗi chứa checkin của nhiều user")

    # Sắp theo thời điểm bắt đầu; seq_idx chỉ dùng để phá hoà
    seqs = seqs.sort_values(["user_id", "start", "seq_idx"], kind="mergesort")
    order = seqs.groupby("user_id").cumcount()
    m = seqs.groupby("user_id")["sequence_id"].transform("size")
    if (m < 2).any():
        raise ValueError("Có user ít hơn 2 chuỗi, không đủ có cả train và test")

    n_train = np.floor(TRAIN_RATIO * m).astype(int)
    n_test = np.ceil((m - n_train) / 2).astype(int)
    split = np.select([order >= m - n_test, order >= n_train], ["test", "val"], "train")
    return pd.Series(split, index=seqs["sequence_id"].to_numpy())


def check_split(checkins):
    """Dừng nếu phép chia vi phạm một trong các điều kiện chống rò rỉ."""
    n_user = checkins["user_id"].nunique()

    # 1. Mỗi chuỗi nằm trọn trong một tập, và ba tập phủ hết dữ liệu
    if checkins["split"].isna().any():
        raise AssertionError("Có checkin không được gán tập")
    if not checkins.groupby("sequence_id")["split"].nunique().eq(1).all():
        raise AssertionError("Có chuỗi bị chia ra nhiều tập")

    # 2. Mọi user có train và test
    users = checkins.groupby("split")["user_id"].nunique()
    if users.get("train", 0) != n_user or users.get("test", 0) != n_user:
        raise AssertionError("Có user thiếu train hoặc test")

    # 3. Thời gian tăng dần train -> val -> test trong từng user (so sánh chặt).
    #    Với user không có val, kiểm tra trực tiếp train -> test.
    span = checkins.groupby(["user_id", "split"])["date"].agg(["min", "max"]).unstack("split")
    pairs = [("train", "val"), ("val", "test"), ("train", "test")]
    for a, b in pairs:
        both = span[("max", a)].notna() & span[("min", b)].notna()
        bad = both & (span[("max", a)] >= span[("min", b)])
        if bad.any():
            raise AssertionError(f"{bad.sum()} user có checkin {a} không sớm hơn checkin {b}, "
                                 f"vd user {bad[bad].index[0]}")

    # 4. Không có bản ghi (user, poi, date) xuất hiện ở hai tập
    dup = checkins.groupby(["user_id", "business_id", "date"])["split"].nunique()
    if (dup > 1).any():
        raise AssertionError(f"{(dup > 1).sum()} bản ghi (user, poi, date) xuất hiện ở nhiều tập")

    no_val = n_user - users.get("val", 0)
    gap_tv = (span[("min", "val")] - span[("max", "train")]).min()
    gap_vt = (span[("min", "test")] - span[("max", "val")]).min()
    print(f"Kiểm tra phép chia: đạt. User không có val: {no_val:,}/{n_user:,}. "
          f"Khoảng cách nhỏ nhất train->val: {gap_tv}, val->test: {gap_vt}.")


def summarize(checkins):
    train_poi = set(checkins.loc[checkins["split"] == "train", "business_id"])
    rows = {}
    for name in SPLITS:
        part = checkins[checkins["split"] == name]
        rows[name] = {
            "user": part["user_id"].nunique(),
            "poi": part["business_id"].nunique(),
            "check-in": len(part),
            "sequence": part["sequence_id"].nunique(),
            "% sequence": part["sequence_id"].nunique() / checkins["sequence_id"].nunique(),
            "% POI chưa có trong train": (~part["business_id"].isin(train_poi)).mean(),
        }
    table = pd.DataFrame(rows).T
    for col in table.columns[:4]:
        table[col] = table[col].astype(int).map("{:,}".format)
    for col in table.columns[4:]:
        table[col] = table[col].astype(float).map("{:.1%}".format)
    return table


def main():
    checkins = load()
    checkins["split"] = checkins["sequence_id"].map(assign_split(checkins))

    check_split(checkins)

    for name in SPLITS:
        out_dir = DATA_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        part = checkins[checkins["split"] == name].sort_values(["user_id", "date", "seq_idx", "pos"])
        part[COLUMNS].to_parquet(out_dir / "checkins.parquet", index=False)
        print(f"{name}: {len(part):,} checkin -> {out_dir / 'checkins.parquet'}")

    print()
    print(summarize(checkins).to_string())


if __name__ == "__main__":
    main()
