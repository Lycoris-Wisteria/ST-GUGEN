"""Nối xong dữ liệu hay mô hình thì chạy:  python kiem_tra.py
Mỗi dòng là một mục: ok, để trống (chưa nối, app vẫn chạy), hoặc LỖI kèm chỗ cần sửa."""
import json, logging, pathlib, sys, time
import numpy as np, pandas as pd
logging.disable(logging.CRITICAL)
sys.stdout.reconfigure(encoding="utf-8")        # để Windows in được tiếng Việt
GOC = pathlib.Path(__file__).parent
TEP, DL = GOC / "tep_mo_hinh", GOC / "du_lieu"
DO = ["ACC@5", "ACC@10", "ACC@20", "MAP@5", "MAP@10", "MAP@20", "MRR"]
loi = 0


def ghi(muc, van_de=None, ghi_chu="", trong=False):
    global loi
    loi += bool(van_de)
    print(f"{'LỖI' if van_de else 'để trống' if trong else 'ok':<9} {muc}{': ' + str(van_de or ghi_chu) if van_de or ghi_chu else ''}")


def thieu_cot(d, can):
    t = [c for c in can if c not in d.columns]
    return f"thiếu cột {', '.join(t)}" if t else None


# ---------------------------------------------------------------- 1. số của các mô hình
print("\n1. tep_mo_hinh/metrics.csv")
m = pd.read_csv(TEP / "metrics.csv")
if (v := thieu_cot(m, ["mo_hinh", "ghi_chu", *DO])):
    ghi("cột", v)
else:
    for r in m.to_dict("records"):
        s = pd.to_numeric(pd.Series({c: r[c] for c in DO}), errors="coerce")
        sai = [c for c in DO if pd.isna(s[c]) and not pd.isna(r[c])]
        if sai:
            ghi(r["mo_hinh"], f"{', '.join(sai)} không đọc được, số thập phân phải dùng dấu chấm (0.1234)")
        elif s.isna().all():
            ghi(r["mo_hinh"], trong=True)
        elif s.isna().any():
            ghi(r["mo_hinh"], f"còn thiếu {', '.join(s.index[s.isna()])}")
        elif not s.between(0, 1).all():
            ghi(r["mo_hinh"], "có số ngoài khoảng 0 tới 1, có thể đang ghi theo phần trăm")
        elif not (s["ACC@5"] <= s["ACC@10"] <= s["ACC@20"]):
            ghi(r["mo_hinh"], "ACC phải tăng dần theo K")
        # với MAP@K = trung bình 1/hạng thì luôn có ACC@K / K <= MAP@K <= ACC@K
        elif any(s[f"MAP@{k}"] < s[f"ACC@{k}"] / k - 1e-4 for k in (5, 10, 20)):
            ghi(r["mo_hinh"], "MAP@K nhỏ hơn mức thấp nhất có thể, thường do công thức chia thêm cho K")
        elif any(s[f"MAP@{k}"] > min(s[f"ACC@{k}"], s["MRR"]) + 1e-4 for k in (5, 10, 20)):
            ghi(r["mo_hinh"], "MAP@K không thể lớn hơn ACC@K hoặc MRR")
        else:
            ghi(r["mo_hinh"])

# ---------------------------------------------------------------- 2. dữ liệu của trang Gợi ý
print("\n2. du_lieu/")
CAN = {"dia_diem.parquet": ["business_id", "name", "city", "nhom", "loai", "latitude", "longitude", "con_mo", "luot"],
       "di_tiep.parquet": ["tu", "den", "so_khach"], "lich_su.parquet": ["user_id", "business_id", "nhom", "sentiment"],
       "mau_kiem_thu.parquet": ["user_id", "poi", "gio", "dap_an"], "dap_an.parquet": ["user_id", "business_id"],
       "khach_mau_40.csv": ["user_id", "business_id", "date", "sentiment"]}
bang = {}
for ten, cot in CAN.items():
    if not (DL / ten).exists():
        ghi(ten, "không thấy tệp, chạy lại mo_hinh/chuan_bi_du_lieu.py")
        continue
    bang[ten] = pd.read_parquet(DL / ten) if ten.endswith("parquet") else pd.read_csv(DL / ten)
    ghi(ten, thieu_cot(bang[ten], cot), f"{len(bang[ten]):,} dòng".replace(",", "."))
for g in json.load(open(DL / "goi_tour_gia_lap.json", encoding="utf-8")):
    la = set(g["business_ids"]) - set(bang["dia_diem.parquet"].business_id)
    if la:
        ghi(f"gói {g['goi']}", f"{len(la)} mã địa điểm không có trong dia_diem.parquet")

# ---------------------------------------------------------------- 3. mô hình
print("\n3. Mô hình")
st = TEP / "st_gugen"
co = [f for f in ("weights.pt", "maps.json", "info.json") if (st / f).exists()]
if not co:
    ghi("ST-GUGEN", trong=True, ghi_chu="app đang chạy bằng mô hình tạm")
elif co == ["maps.json", "info.json"]:
    from mo_hinh.cong import TAI_ST_GUGEN
    ghi("ST-GUGEN", f"chưa tải weights.pt (224 MB) về tep_mo_hinh/st_gugen/, tải ở {TAI_ST_GUGEN}")
elif len(co) < 3:
    ghi("ST-GUGEN", "còn thiếu " + ", ".join({"weights.pt", "maps.json", "info.json"} - set(co)))
try:
    from mo_hinh.cong import nap_mo_hinh
    mh = nap_mo_hinh()
    ghi(f"nạp {mh.ten}", ghi_chu=f"{len(mh.so_khach)} khách, {len(mh.poi_ids)} điểm")
    t = mh.info.get("test", {})
    v = [k for k in ("n", *DO) if k not in t]
    ghi("info.json", f"khối test thiếu {', '.join(v)}" if v else None if {"seed", "epoch"} <= set(mh.info) else "thiếu seed hoặc epoch")
    k = bang["mau_kiem_thu.parquet"]
    la_k, la_d = set(k.user_id) - set(mh.so_khach), (set(k.dap_an) | {p for x in k.poi for p in x}) - set(mh.so_diem)
    ghi("tập kiểm thử khớp mã với mô hình", f"{len(la_k)} khách và {len(la_d)} điểm mô hình không biết, dữ liệu demo và tệp huấn "
        "luyện đang là hai bản khác nhau" if la_k or la_d else None)
    ghi("số mẫu kiểm thử", f"info.json ghi {t.get('n')}, mau_kiem_thu.parquet có {len(k)}" if t.get("n") != len(k) else None, f"{len(k)}")
    la = set(bang["dia_diem.parquet"].business_id)
    v = [p for p in mh.poi_ids if p not in la]
    ghi("địa điểm có đủ tên", f"{len(v)} điểm của mô hình không có trong dia_diem.parquet" if v else None)
    if not (la_k or la_d):
        bd = time.perf_counter()
        xs = np.asarray(mh.du_doan(k.head(20).drop(columns="dap_an").to_dict("records")))
        g = time.perf_counter() - bd
        ghi("du_doan()", f"phải trả về ma trận [20, {len(mh.poi_ids)}], đang là {list(xs.shape)}" if xs.shape != (20, len(mh.poi_ids)) else
            "có giá trị NaN hoặc âm" if not (np.isfinite(xs).all() and (xs >= 0).all()) else
            "mỗi dòng phải cộng lại bằng 1, cần qua softmax" if abs(xs.sum(1) - 1).max() > .01 else None, f"20 khách mất {g:.2f} giây")
except Exception as e:
    ghi("nạp mô hình", f"{type(e).__name__}: {e}")

# ---------------------------------------------------------------- 4. ba trang dashboard
print("\n4. data.py")
import data
c = data.customers()
u, s = c.customer_id.iloc[0], c.sales.iloc[0]
HAM = [("customers", (), "customer_id name sales status last_contact need_contact reason n_visits like_rate"),
       ("category_profile", (u,), "category n_visits"), ("recommendations", (u,), "rank poi_name category lat lon distance_km reason"),
       ("waiting_queue", (), "customer_id name sales days_waiting note n_visits"), ("top_groups", (), "category n_customers"),
       ("tour_packages", (), "package price_m n_points n_hot_points coverage"),
       ("sales_performance", (), "sales n_customers n_advised n_sold close_rate revenue_m"),
       ("monthly_trend", (), "month close_rate revenue_m"), ("sales_monthly", (s,), "month n_sold close_rate"),
       ("suggestion_effect", (), "group n_offers n_booked close_rate")]
for ten, a, cot in HAM:
    try:
        d = getattr(data, ten)(*a)
        ghi(f"{ten}()", thieu_cot(d, cot.split()) or ("bảng rỗng" if d.empty else None))
    except Exception as e:
        ghi(f"{ten}()", f"{type(e).__name__}: {e}")
la = set(c.status) - set(data.STATUSES)
ghi("tình trạng khách", f"có giá trị lạ: {', '.join(map(str, la))}" if la else None)
vt = data.vi_tri(u)
ghi("vi_tri()", None if len(vt) == 2 and -90 <= vt[0] <= 90 and -180 <= vt[1] <= 180 else f"phải là (vĩ độ, kinh độ), đang là {vt}")
p = data.sales_performance()
v = p[p.n_customers.ne(p.sales.map(c.sales.value_counts()))]
ghi("số khách mỗi Sales khớp giữa hai trang", f"lệch ở {', '.join(v.sales)}" if len(v) else None)

print(f"\n{'Còn ' + str(loi) + ' lỗi cần sửa.' if loi else 'Không có lỗi. Mở app: streamlit run app.py'}")
sys.exit(bool(loi))
