"""Sinh toàn bộ tệp trong du_lieu/ từ ba tệp gốc của nhóm. Seed cố định nên chạy lại ra đúng số cũ.

    python mo_hinh/chuan_bi_du_lieu.py <checkins.parquet> <PA/poi.parquet> <business.parquet> [bang_huan_luyen.parquet]

checkins  sequence_id, user_id, business_id, date, sentiment      data/final-sentiment/checkins.parquet
poi       business_id, categories, longitude, latitude            data/final/PA/poi.parquet
business  business_id, name, city, is_open                        archive/business.parquet (bộ gốc của Yelp)
Tham số thứ tư là nơi ghi bảng huấn luyện, chỉ cần khi muốn huấn luyện lại CAGNN.
"""
import json, pathlib, sys, tempfile
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")        # để Windows in được tiếng Việt
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE / "cagnn")]
from data import load_table, prepare
from nhom_loai_hinh import NGOAI, nhan_cu_the, nhom

SEED, SO_KHACH = 2026, 40
OUT = HERE.parent / "du_lieu"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
if len(sys.argv) < 4:
    sys.exit(__doc__)
ck, poi = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])
ten = pd.read_parquet(sys.argv[3], columns=["business_id", "name", "city", "is_open"])

# ---- lọc như nhóm: chỉ điểm ở PA, chuỗi từ 3 điểm, khách từ 4 chuỗi
ck = ck[ck.business_id.isin(poi.business_id)]
ck = ck[ck.groupby("sequence_id").sequence_id.transform("size") >= 3]
ck = ck[ck.groupby("user_id").sequence_id.transform("nunique") >= 4]
raw = ck.merge(poi.assign(category=poi.categories.map(", ".join)), on="business_id").rename(
    columns=dict(user_id="user", business_id="poi", date="time"))[["user", "poi", "category", "longitude", "latitude", "time", "sentiment"]]
raw = raw.sort_values(["user", "time"], kind="stable").reset_index(drop=True)
bang = sys.argv[4] if len(sys.argv) > 4 else tempfile.mktemp(suffix=".parquet")
raw.to_parquet(bang, index=False)
prep = prepare(load_table(bang, {}, None, None, 1), min_poi=1, min_user=1, min_seq_len=3, min_user_seqs=4)
U, P = np.array(prep.user_ids), np.array(prep.poi_ids)

# ---- địa điểm
poi = poi.merge(ten, on="business_id", how="left").sort_values("business_id").reset_index(drop=True)
poi["nhom"] = poi.categories.map(nhom); poi["loai"] = poi.categories.map(nhan_cu_the)
poi["con_mo"] = poi.is_open.eq(1)
cnt = np.zeros(prep.n_pois)
for s in prep.split["train"]:
    np.add.at(cnt, prep.seqs[s]["poi"], 1)
poi = poi.merge(pd.DataFrame({"business_id": P, "luot": cnt.astype(int)}), "left", "business_id")
poi["luot"] = poi.luot.fillna(0).astype(int)
poi = poi[["business_id", "name", "city", "nhom", "loai", "latitude", "longitude", "con_mo", "luot"]]
poi.to_parquet(OUT / "dia_diem.parquet", compression="zstd", index=False)

# ---- từ điểm A khách đi tiếp sang điểm B: chỉ đếm trên tập huấn luyện để không lộ đáp án
e = [(P[a], P[b], u) for s in prep.split["train"] for u in [prep.seqs[s]["user"]]
     for a, b in zip(prep.seqs[s]["poi"][:-1], prep.seqs[s]["poi"][1:]) if a != b]
e = pd.DataFrame(e, columns=["tu", "den", "u"]).groupby(["tu", "den"]).u.nunique().rename("so_khach").reset_index()
e.to_parquet(OUT / "di_tiep.parquet", compression="zstd", index=False)

# ---- lịch sử mỗi khách, bỏ các chuỗi thuộc tập kiểm thử
raw["time"] = pd.to_datetime(raw.time)
test_start = {}
for s in prep.split["test"]:
    u = prep.seq_user[s]; test_start[u] = min(test_start.get(u, 9e18), prep.seq_start[s])
cut = pd.Series({U[u]: pd.Timestamp(t, unit="s") for u, t in test_start.items()})
h = raw[raw.user.isin(cut.index)]
h = h[h.time < h.user.map(cut)]
ls = h.merge(poi[["business_id", "nhom"]], left_on="poi", right_on="business_id")
ls[["user", "business_id", "nhom", "sentiment"]].rename(columns={"user": "user_id"}).to_parquet(
    OUT / "lich_su.parquet", compression="zstd", index=False)

# ---- mẫu kiểm thử đầy đủ để chấm lại trên lớp
t = pd.DataFrame([dict(user_id=U[prep.seqs[s]["user"]], poi=[P[i] for i in prep.seqs[s]["poi"][:-1]],
                       gio=prep.seqs[s]["hour"][:-1].tolist(), dap_an=P[prep.seqs[s]["poi"][-1]], batdau=prep.seq_start[s])
                  for s in prep.split["test"]])
t.drop(columns="batdau").to_parquet(OUT / "mau_kiem_thu.parquet", compression="zstd", index=False)

# ---- 40 khách mẫu: chọn NGẪU NHIÊN trong tập kiểm thử (không chọn theo kết quả mô hình), giấu điểm cuối
last = t.sort_values("batdau").groupby("user_id").tail(1)
last = last[last.poi.map(len).between(2, 12)]
pick = last.sample(SO_KHACH, random_state=SEED)
rows, ans = [], []
for r in pick.itertuples():
    g = raw[raw.user.eq(r.user_id)].sort_values("time")
    st = pd.Timestamp(r.batdau, unit="s")
    cur = g[(g.time >= st) & (g.time < st + pd.Timedelta("24h"))]
    rows.append(pd.concat([g[g.time < st].tail(12), cur.iloc[:-1]]))
    ans.append((r.user_id, cur.iloc[-1].poi)); assert cur.iloc[-1].poi == r.dap_an
kh = pd.concat(rows)[["user", "poi", "time", "sentiment"]].rename(columns={"user": "user_id", "poi": "business_id", "time": "date"})
kh.to_csv(OUT / "khach_mau_40.csv", index=False)
pd.DataFrame(ans, columns=["user_id", "business_id"]).to_parquet(OUT / "dap_an.parquet", index=False)
# tệp cố ý có lỗi để thử bước kiểm tra
bad = kh[kh.user_id.isin(pick.user_id.head(8))].copy().reset_index(drop=True)
bad = pd.concat([bad, bad.iloc[[3, 9, 15]], bad.iloc[[20]].assign(date=None),
                 bad.iloc[[5, 11, 17, 23]].assign(business_id=["ma_sai_1", "ma_sai_2", "ma_sai_3", "ma_sai_4"]),
                 bad.iloc[:4].assign(user_id="khach_moi_chua_co_lich_su")])
bad.to_csv(OUT / "khach_mau_co_loi.csv", index=False)

# ---- gói tour GIẢ LẬP, ghép từ các điểm có thật, còn mở cửa, đông khách nhất theo chủ đề và khu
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
print("khách mẫu", len(pick), "dòng", len(kh), "| kiểm thử", len(t), "| đi tiếp", len(e), "| tour", [len(x["business_ids"]) for x in tour])
print(poi.nhom.value_counts().to_string()); print(poi[poi.nhom.eq(NGOAI)].loai.value_counts().head(14).to_string())
print(poi.nlargest(8, "luot")[["name", "nhom", "loai", "con_mo", "luot"]].to_string())
