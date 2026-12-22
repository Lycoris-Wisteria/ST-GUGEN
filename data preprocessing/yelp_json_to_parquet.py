#!/usr/bin/env python3
"""
Chuyển Yelp Open Dataset (JSON Lines) sang Parquet theo từ điển dữ liệu.

Đầu vào  : yelp_academic_dataset_{business,checkin,review,tip,user}.json
Đầu ra   : business.parquet, checkin_events.parquet, review.parquet,tip.parquet, user.parquet

Quyết định thiết kế (bám theo từ điển dữ liệu):
  * Đọc streaming theo chunk -> RAM thấp, review.json (vài GB) vẫn chạy được.
  * Schema khai báo tường minh, không để pandas tự suy kiểu
    (tránh postal_code "02134" bị ép thành số, date bị tự parse sai).
  * business.attributes / business.hours -> map<string,string> (khóa thưa, thay đổi theo
    từng doanh nghiệp). Giá trị giữ nguyên là chuỗi; dict-string kiểu Python literal
    (Ambience, BusinessParking...) được giữ thô, parse sau bằng ast.literal_eval.
  * business.categories giữ chuỗi gốc + thêm cột categories_list (list<string>).
  * checkin: mỗi dòng gốc chứa NHIỀU mốc thời gian -> bung thành dạng dài
    (business_id, checkin_time), 1 dòng / 1 lần check-in.
  * user.friends: chuỗi 'None' (chữ) -> danh sách rỗng; còn lại tách thành list<string>.
  * user.name là dữ liệu cá nhân chưa ẩn danh -> mặc định BỎ; dùng --keep-user-name để giữ.
  * Thời gian lưu dạng timestamp[ms] không múi giờ (Yelp không cung cấp tz).
  * Đối chiếu số dòng với con số nêu trong từ điển và cảnh báo nếu lệch.

Dùng:
    python yelp_json_to_parquet.py.py --input-dir "Thêm path vào đây" --output-dir "Thêm path vào đây"
    python yelp_json_to_parquet.py.py --input-dir "Thêm path vào đây" --output-dir "Thêm path vào đây" --tables business review   
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:  # orjson nhanh hơn ~3-5 lần nếu có cài
    import orjson

    _loads = orjson.loads
except ImportError:  # pragma: no cover
    import json

    _loads = json.loads

TS_FORMAT = "%Y-%m-%d %H:%M:%S"
TS_TYPE = pa.timestamp("ms")
STR_MAP = pa.map_(pa.string(), pa.string())

EXPECTED_ROWS = {
    "business": 150_346,
    "checkin": 131_930,
    "review": 6_990_280,
    "tip": 908_915,
    "user": 1_987_897,
}


# --------------------------------------------------------------------------- #
# Tiện ích đọc / chuyển kiểu
# --------------------------------------------------------------------------- #
def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, "rb") as f:
        for line in f:
            line = line.strip()
            if line:
                yield _loads(line)


def chunked(it: Iterable, n: int) -> Iterator[list]:
    it = iter(it)
    while True:
        block = list(itertools.islice(it, n))
        if not block:
            return
        yield block


def to_timestamp(values: list) -> pa.Array:
    """list[str 'YYYY-MM-DD HH:MM:SS'] -> timestamp[ms]. Lỗi định dạng sẽ raise."""
    arr = pa.array(values, type=pa.string())
    return pc.strptime(arr, format=TS_FORMAT, unit="ms")


def to_map(d: dict | None) -> list[tuple[str, str]] | None:
    """dict -> list tuple để pyarrow dựng map<string,string>; null giữ null."""
    if d is None:
        return None
    return [(str(k), None if v is None else str(v)) for k, v in d.items()]


def to_int(v, lo: int | None = None, hi: int | None = None, field: str = ""):
    """Ép số nguyên; chấp nhận 5.0 nhưng từ chối 4.5 (review.stars phải là số nguyên)."""
    if v is None:
        return None
    if isinstance(v, float):
        if not v.is_integer():
            raise ValueError(f"{field}: giá trị không nguyên {v!r}")
        v = int(v)
    if lo is not None and v < lo or hi is not None and v > hi:
        raise ValueError(f"{field}: giá trị ngoài miền [{lo},{hi}]: {v!r}")
    return v


def col(rows: list[dict], key: str) -> list:
    return [r.get(key) for r in rows]


# --------------------------------------------------------------------------- #
# Schema + hàm chuyển cho từng bảng
# --------------------------------------------------------------------------- #
BUSINESS_SCHEMA = pa.schema(
    [
        ("business_id", pa.string()),
        ("name", pa.string()),
        ("address", pa.string()),
        ("city", pa.string()),
        ("state", pa.string()),
        ("postal_code", pa.string()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("stars", pa.float64()),
        ("review_count", pa.int32()),
        ("is_open", pa.int8()),
        ("attributes", STR_MAP),
        ("categories", pa.string()),
        ("categories_list", pa.list_(pa.string())),
        ("hours", STR_MAP),
    ]
)


def split_categories(s: str | None) -> list[str] | None:
    if s is None:
        return None
    return [c.strip() for c in s.split(",") if c.strip()]


def build_business(rows: list[dict]) -> pa.Table:
    cats = col(rows, "categories")
    data = {
        "business_id": col(rows, "business_id"),
        "name": col(rows, "name"),
        "address": col(rows, "address"),
        "city": col(rows, "city"),
        "state": col(rows, "state"),
        "postal_code": [None if v is None else str(v) for v in col(rows, "postal_code")],
        "latitude": col(rows, "latitude"),
        "longitude": col(rows, "longitude"),
        "stars": col(rows, "stars"),
        "review_count": col(rows, "review_count"),
        "is_open": col(rows, "is_open"),
        "attributes": [to_map(v) for v in col(rows, "attributes")],
        "categories": cats,
        "categories_list": [split_categories(c) for c in cats],
        "hours": [to_map(v) for v in col(rows, "hours")],
    }
    return pa.table(data, schema=BUSINESS_SCHEMA)


CHECKIN_SCHEMA = pa.schema([("business_id", pa.string()), ("checkin_time", TS_TYPE)])


def build_checkin(rows: list[dict]) -> pa.Table:
    """Bung 'date' (danh sách mốc thời gian phân tách bằng ', ') thành 1 dòng / lần check-in."""
    bids: list[str] = []
    stamps: list[str] = []
    for r in rows:
        raw = r.get("date")
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        bids.extend([r["business_id"]] * len(parts))
        stamps.extend(parts)
    return pa.table(
        {"business_id": pa.array(bids, pa.string()), "checkin_time": to_timestamp(stamps)},
        schema=CHECKIN_SCHEMA,
    )


REVIEW_SCHEMA = pa.schema(
    [
        ("review_id", pa.string()),
        ("user_id", pa.string()),
        ("business_id", pa.string()),
        ("stars", pa.int8()),
        ("useful", pa.int32()),
        ("funny", pa.int32()),
        ("cool", pa.int32()),
        ("text", pa.string()),
        ("date", TS_TYPE),
    ]
)


def build_review(rows: list[dict]) -> pa.Table:
    return pa.table(
        {
            "review_id": col(rows, "review_id"),
            "user_id": col(rows, "user_id"),
            "business_id": col(rows, "business_id"),
            "stars": [to_int(v, 1, 5, "review.stars") for v in col(rows, "stars")],
            "useful": col(rows, "useful"),
            "funny": col(rows, "funny"),
            "cool": col(rows, "cool"),
            "text": col(rows, "text"),
            "date": to_timestamp(col(rows, "date")),
        },
        schema=REVIEW_SCHEMA,
    )


TIP_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("business_id", pa.string()),
        ("text", pa.string()),
        ("date", TS_TYPE),
        ("compliment_count", pa.int32()),
    ]
)


def build_tip(rows: list[dict]) -> pa.Table:
    return pa.table(
        {
            "user_id": col(rows, "user_id"),
            "business_id": col(rows, "business_id"),
            "text": col(rows, "text"),
            "date": to_timestamp(col(rows, "date")),
            "compliment_count": col(rows, "compliment_count"),
        },
        schema=TIP_SCHEMA,
    )


COMPLIMENT_FIELDS = [
    "compliment_hot", "compliment_more", "compliment_profile", "compliment_cute",
    "compliment_list", "compliment_note", "compliment_plain", "compliment_cool",
    "compliment_funny", "compliment_writer", "compliment_photos",
]


def user_schema(keep_name: bool) -> pa.Schema:
    fields = [("user_id", pa.string())]
    if keep_name:
        fields.append(("name", pa.string()))
    fields += [
        ("review_count", pa.int32()),
        ("yelping_since", TS_TYPE),
        ("useful", pa.int32()),
        ("funny", pa.int32()),
        ("cool", pa.int32()),
        ("elite", pa.string()),
        ("friends", pa.list_(pa.string())),
        ("fans", pa.int32()),
        ("average_stars", pa.float64()),
    ]
    fields += [(c, pa.int32()) for c in COMPLIMENT_FIELDS]
    return pa.schema(fields)


def parse_friends(s: str | None) -> list[str]:
    if s is None or s == "None" or s.strip() == "":
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def make_build_user(keep_name: bool) -> Callable[[list[dict]], pa.Table]:
    schema = user_schema(keep_name)

    def build_user(rows: list[dict]) -> pa.Table:
        data = {"user_id": col(rows, "user_id")}
        if keep_name:
            data["name"] = col(rows, "name")
        data.update(
            {
                "review_count": col(rows, "review_count"),
                "yelping_since": to_timestamp(col(rows, "yelping_since")),
                "useful": col(rows, "useful"),
                "funny": col(rows, "funny"),
                "cool": col(rows, "cool"),
                "elite": col(rows, "elite"),
                "friends": [parse_friends(v) for v in col(rows, "friends")],
                "fans": col(rows, "fans"),
                "average_stars": col(rows, "average_stars"),
            }
        )
        for c in COMPLIMENT_FIELDS:
            data[c] = col(rows, c)
        return pa.table(data, schema=schema)

    return build_user


# --------------------------------------------------------------------------- #
# Chạy chuyển đổi
# --------------------------------------------------------------------------- #
def convert(
    name: str,
    src: Path,
    dst: Path,
    schema: pa.Schema,
    builder: Callable[[list[dict]], pa.Table],
    chunk_size: int,
    compression: str,
) -> tuple[int, int]:
    """Trả về (số dòng nguồn, số dòng ghi ra)."""
    n_src = n_out = 0
    t0 = time.perf_counter()
    tmp = dst.with_suffix(".parquet.tmp")
    try:
        with pq.ParquetWriter(tmp, schema, compression=compression) as writer:
            for rows in chunked(iter_jsonl(src), chunk_size):
                table = builder(rows)
                writer.write_table(table)
                n_src += len(rows)
                n_out += table.num_rows
                print(f"\r  [{name}] {n_src:>10,} dòng nguồn", end="", file=sys.stderr, flush=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dst)
    dt = time.perf_counter() - t0
    print(
        f"\r  [{name}] {n_src:,} dòng nguồn -> {n_out:,} dòng, "
        f"{dst.stat().st_size / 1e6:,.1f} MB, {dt:,.0f}s" + " " * 10,
        file=sys.stderr,
    )
    return n_src, n_out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input-dir", required=True, type=Path, help="Thư mục chứa các file *.json của Yelp")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument(
        "--tables", nargs="+", default=["business", "checkin", "review", "tip", "user"],
        choices=["business", "checkin", "review", "tip", "user"],
    )
    ap.add_argument("--chunk-size", type=int, default=100_000, help="Số dòng JSON mỗi lượt xử lý")
    ap.add_argument("--compression", default="zstd", choices=["zstd", "snappy", "gzip", "none"])
    ap.add_argument("--keep-user-name", action="store_true", help="Giữ cột user.name (dữ liệu cá nhân)")
    ap.add_argument("--prefix", default="yelp_academic_dataset_", help="Tiền tố tên file nguồn")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comp = None if args.compression == "none" else args.compression

    jobs = {
        "business": ("business.parquet", BUSINESS_SCHEMA, build_business),
        "checkin": ("checkin_events.parquet", CHECKIN_SCHEMA, build_checkin),
        "review": ("review.parquet", REVIEW_SCHEMA, build_review),
        "tip": ("tip.parquet", TIP_SCHEMA, build_tip),
        "user": (
            "user.parquet",
            user_schema(args.keep_user_name),
            make_build_user(args.keep_user_name),
        ),
    }

    warnings: list[str] = []
    for name in args.tables:
        src = args.input_dir / f"{args.prefix}{name}.json"
        if not src.exists():
            print(f"  [{name}] BỎ QUA: không thấy {src}", file=sys.stderr)
            continue
        out_name, schema, builder = jobs[name]
        n_src, _ = convert(name, src, args.output_dir / out_name, schema, builder, args.chunk_size, comp)
        exp = EXPECTED_ROWS[name]
        if n_src != exp:
            warnings.append(f"{name}: có {n_src:,} dòng, từ điển ghi {exp:,}")

    if warnings:
        print("\nCẢNH BÁO số dòng lệch so với từ điển dữ liệu:", file=sys.stderr)
        for w in warnings:
            print(f"  - {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
