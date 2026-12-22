"""Sinh lại toàn bộ du_lieu/ theo ĐÚNG phép chia mà ST-GUGEN đã học và đo, để mẫu chấm lại và 40 khách mẫu khớp với mô hình.
Seed cố định nên chạy lại ra đúng số cũ. Đứng ở thư mục demo:

    python mo_hinh/chuan_bi_du_lieu_st_gugen.py <bộ dữ liệu> <sentiment.parquet> <poi.parquet> <business.parquet>

bộ dữ liệu  thư mục có train/, val/, test/checkins.parquet    ../models/data/Yelp-PA-Processed
sentiment   user_id, business_id, date, sentiment              ../data/demo/demo_data.parquet
poi         business_id, categories, longitude, latitude       ../data/processed/final/PA/poi.parquet
business    business_id, name, city, is_open                   ../data/processed/parquet/business.parquet

Khác chuan_bi_du_lieu.py (bản dựng cho CAGNN):
  - không tự lọc và chia lại, dùng nguyên train/val/test của bộ dữ liệu;
  - tập học là train + val, đúng tập mà checkpoint ST-GUGEN giai đoạn 2 đã học;
  - mau_kiem_thu.parquet là đủ mọi chuỗi của test, có thêm cột ngay (ST-GUGEN cần thứ trong tuần) và cam_xuc.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")        # để Windows in được tiếng Việt
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from nhom_loai_hinh import NGOAI, nhan_cu_the, nhom

SEED, SO_KHACH = 2026, 40
OUT = HERE.parent / "du_lieu"; OUT.mkdir(exist_ok=True)
if len(sys.argv) < 5:
    sys.exit(__doc__)
goc, K = pathlib.Path(sys.argv[1]), ["user_id", "business_id", "date"]
ck = pd.concat([pd.read_parquet(goc / s / "checkins.parquet", columns=["user_id", "sequence_id", "pos", "business_id", "date"]).assign(split=s)
                for s in ("train", "val", "test")], ignore_index=True)
cx = pd.read_parquet(sys.argv[2], columns=K + ["sentiment"])
ck = ck.merge(cx.assign(date=cx.date.astype(ck.date.dtype)), on=K, how="left", validate="one_to_one")
poi = pd.read_parquet(sys.argv[3])
poi = poi[poi.business_id.isin(ck.business_id)]
ten = pd.read_parquet(sys.argv[4], columns=["business_id", "name", "city", "is_open"]).drop_duplicates("business_id")
ck["start"] = ck.groupby("sequence_id").date.transform("min")
ck = ck.sort_values(["user_id", "start", "sequence_id", "pos"], kind="stable").reset_index(drop=True)   # như Graph/common.load_checkins
hoc, test = ck[ck.split.ne("test")], ck[ck.split.eq("test")]
print(f"check-in: học {len(hoc):,}, test {len(test):,} | thiếu nhãn cảm xúc: {int(ck.sentiment.isna().sum())}")

# ---- địa điểm: mọi POI của bộ dữ liệu, lượt ghé đếm trên tập học
poi = poi.merge(ten, on="business_id", how="left").sort_values("business_id").reset_index(drop=True)
poi["nhom"] = poi.categories.map(nhom); poi["loai"] = poi.categories.map(nhan_cu_the)
poi["con_mo"] = poi.is_open.eq(1)
poi["luot"] = poi.business_id.map(hoc.business_id.value_counts()).fillna(0).astype(int)
poi = poi[["business_id", "name", "city", "nhom", "loai", "latitude", "longitude", "con_mo", "luot"]]
poi.to_parquet(OUT / "dia_diem.parquet", compression="zstd", index=False)

# ---- từ điểm A khách đi tiếp sang điểm B: chỉ đếm trên tập học để không lộ đáp án
h = hoc.sort_values(["sequence_id", "pos"], kind="stable")
a, b = h.iloc[:-1], h.iloc[1:]
m = (a.sequence_id.to_numpy() == b.sequence_id.to_numpy()) & (a.business_id.to_numpy() != b.business_id.to_numpy())
e = (pd.DataFrame({"tu": a.business_id.to_numpy()[m], "den": b.business_id.to_numpy()[m], "u": a.user_id.to_numpy()[m]})
     .groupby(["tu", "den"]).u.nunique().rename("so_khach").reset_index())
e.to_parquet(OUT / "di_tiep.parquet", compression="zstd", index=False)

# ---- lịch sử mỗi khách: tập học, luôn nằm trước tập test của chính khách đó (chia theo thời gian từng khách)
ls = hoc.merge(poi[["business_id", "nhom"]], on="business_id")
ls[["user_id", "business_id", "nhom", "sentiment"]].to_parquet(OUT / "lich_su.parquet", compression="zstd", index=False)

# ---- mẫu kiểm thử: mỗi chuỗi test một mẫu, đáp án là check-in cuối, giống cách models/ đánh giá
g = test.groupby("sequence_id", sort=False)
t = pd.DataFrame({"user_id": g.user_id.first(), "poi": g.business_id.agg(list), "gio": g.date.agg(lambda s: s.dt.hour.tolist()),
                  "ngay": g.date.agg(list), "cam_xuc": g.sentiment.agg(list), "batdau": g.start.first()}).reset_index()
t["dap_an"] = t.poi.str[-1]
for c in ("poi", "gio", "ngay", "cam_xuc"):
    t[c] = t[c].str[:-1]
t[["user_id", "poi", "gio", "ngay", "cam_xuc", "dap_an"]].to_parquet(OUT / "mau_kiem_thu.parquet", compression="zstd", index=False)

# ---- 40 khách mẫu: chọn NGẪU NHIÊN trong tập test (không chọn theo kết quả mô hình), giấu điểm cuối
last = t.sort_values("batdau").groupby("user_id").tail(1)
last = last[last.poi.map(len).between(2, 12)]
pick = last.sample(SO_KHACH, random_state=SEED)
rows, ans = [], []
for r in pick.itertuples():
    u = ck[ck.user_id.eq(r.user_id)]
    cur = u[u.sequence_id.eq(r.sequence_id)]
    rows.append(pd.concat([u[u.start < r.batdau].tail(12), cur.iloc[:-1]]))
    ans.append((r.user_id, cur.business_id.iloc[-1])); assert cur.business_id.iloc[-1] == r.dap_an
kh = pd.concat(rows)[["user_id", "business_id", "date", "sentiment"]]
kh.to_csv(OUT / "khach_mau_40.csv", index=False)
pd.DataFrame(ans, columns=["user_id", "business_id"]).to_parquet(OUT / "dap_an.parquet", index=False)
# tệp cố ý có lỗi để thử bước kiểm tra
bad = kh[kh.user_id.isin(pick.user_id.head(8))].copy().reset_index(drop=True)
bad = pd.concat([bad, bad.iloc[[3, 9, 15]], bad.iloc[[20]].assign(date=None),
                 bad.iloc[[5, 11, 17, 23]].assign(business_id=["ma_sai_1", "ma_sai_2", "ma_sai_3", "ma_sai_4"]),
                 bad.iloc[:4].assign(user_id="khach_moi_chua_co_lich_su")])
bad.to_csv(OUT / "khach_mau_co_loi.csv", index=False)

# ---- gói tour GIẢ LẬP, ghép từ các điểm có thật, còn mở cửa, đông khách nhất theo chủ đề và khu (giống chuan_bi_du_lieu.py)
def quanh(lat, lon, km):
    d = np.hypot((poi.latitude - lat) * 111, (poi.longitude - lon) * 85); return d <= km
TT = (39.9510, -75.1580)
G = [("Food tour trung tâm", ["Nhà hàng"], TT, 2.0, 1.15), ("Đêm Philadelphia", ["Bar & đêm"], TT, 2.5, 1.3),
     ("Cà phê và tiệm bánh", ["Cà phê & đồ ngọt"], TT, 2.5, .75), ("Bảo tàng và di tích", ["Văn hoá & giải trí"], TT, 4, 1.4),
     ("Phố cổ một ngày", ["Nhà hàng", "Văn hoá & giải trí", "Cà phê & đồ ngọt"], (39.9500, -75.1450), 1.0, 1.6),
     ("South Philly ẩm thực", ["Nhà hàng", "Cà phê & đồ ngọt"], (39.9330, -75.1590), 1.6, 1.2),
     ("Fishtown cuối tuần", ["Nhà hàng", "Bar & đêm", "Cà phê & đồ ngọt"], (39.9720, -75.1340), 1.6, 1.25),
     ("University City", ["Nhà hàng", "Cà phê & đồ ngọt", "Văn hoá & giải trí"], (39.9540, -75.1980), 1.8, .95),
     ("Mua sắm King of Prussia", ["Mua sắm", "Nhà hàng"], (40.0890, -75.3930), 3.5, .9),
     ("Ngoại ô xanh", ["Ngoài trời"], (40.0400, -75.2500), 18, 1.1)]
tour = [dict(goi=n, gia_trieu=g, business_ids=poi[poi.con_mo & poi.nhom.isin(ns) & quanh(*c, km)].nlargest(12, "luot").business_id.tolist())
        for n, ns, c, km, g in G]
json.dump(tour, open(OUT / "goi_tour_gia_lap.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("địa điểm", len(poi), "| khách mẫu", len(pick), "dòng", len(kh), "| kiểm thử", len(t), "| đi tiếp", len(e),
      "| lịch sử", len(ls), "| tour", [len(x["business_ids"]) for x in tour])
print(poi.nhom.value_counts().to_string())
