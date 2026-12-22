"""Đổi kết quả mô hình sang ngôn ngữ của Sales. Mọi lý do đều đếm từ dữ liệu thật, không phải mô hình tự giải thích."""
from __future__ import annotations
import json, pathlib
import numpy as np, pandas as pd
DL = pathlib.Path(__file__).parent.parent / "du_lieu"
NGOAI = "Ngoài du lịch"


def nap_du_lieu():
    d = pd.read_parquet(DL / "dia_diem.parquet").set_index("business_id")
    dt = pd.read_parquet(DL / "di_tiep.parquet")
    di_tiep = {k: dict(zip(g.den, g.so_khach)) for k, g in dt.groupby("tu")}
    ls = pd.read_parquet(DL / "lich_su.parquet")
    tour = json.load(open(DL / "goi_tour_gia_lap.json", encoding="utf-8"))
    return dict(diem=d, di_tiep=di_tiep, lich_su=ls, tour=tour)


def km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def so(x, n=1):
    return f"{x:.{n}f}".replace(".", ",")


def goi_y(xs: np.ndarray, chuoi: dict, bang: pd.DataFrame, mh, dl, k: int, loc: bool):
    """Top-K cho một khách kèm lý do. loc=True: bỏ điểm đã đóng cửa và điểm không phải du lịch."""
    d, cuoi, vua_ghe = dl["diem"], chuoi["poi"][-1], set(chuoi["poi"])
    c = dl["diem"].loc[cuoi]
    ls = dl["lich_su"]
    cu = ls[ls.user_id.eq(chuoi["user_id"])][["business_id", "nhom", "sentiment"]]
    moi = bang[bang.user_id.eq(chuoi["user_id"])][["business_id", "sentiment"]].copy()
    moi["nhom"] = d.nhom.reindex(moi.business_id).to_numpy()
    het = pd.concat([cu, moi]).drop_duplicates(["business_id", "sentiment"])
    thich = het[het.sentiment.eq(1)].drop_duplicates("business_id").nhom.value_counts()
    da_ghe = set(het.business_id)
    tiep = dl["di_tiep"].get(cuoi, {})
    hang, an, ra = np.argsort(-xs, kind="stable"), 0, []
    for h, i in enumerate(hang):
        b = mh.poi_ids[i]; r = d.loc[b]
        if b in vua_ghe:         # vừa ghé trong chuyến này rồi, gợi ý lại không có ích
            continue
        if loc and (r.nhom == NGOAI or not r.con_mo):
            an += 1
            continue
        kc, ly = float(km(c.latitude, c.longitude, r.latitude, r.longitude)), []
        if b in da_ghe:
            ly.append("khách từng ghé")
        if tiep.get(b, 0) >= 2:
            ly.append(f"{tiep[b]} khách khác đi tiếp tới đây")
        if thich.get(r.nhom, 0) >= 2 and r.nhom != NGOAI:
            ly.append(f"đã thích {thich[r.nhom]} nơi cùng nhóm")
        if r.luot >= 100 and len(ly) < 2:
            ly.append("đông khách")
        ra.append(dict(rank=len(ra) + 1, business_id=b, poi_name=r["name"], category=r.nhom, loai=r.loai, p=float(xs[i]),
                       distance_km=round(kc, 1), ly_do=ly[:2], reason=", ".join(ly[:2]) or "mô hình chấm điểm cao",
                       lat=float(r.latitude), lon=float(r.longitude)))
        if len(ra) == k:
            break
    bang_ra = pd.DataFrame(ra)
    # gói tour khớp nhiều điểm gợi ý nhất; ngang nhau thì chọn gói có nhiều điểm thuộc nhóm khách hay thích
    gu = thich.drop(NGOAI, errors="ignore").index[:1]
    co = [(len(set(t["business_ids"]) & set(bang_ra.business_id)), int(d.nhom.loc[t["business_ids"]].isin(gu).sum()), t["goi"])
          for t in dl["tour"]]
    n_khop, _, goi = max(co, key=lambda x: x[:2])
    trong = next(set(t["business_ids"]) for t in dl["tour"] if t["goi"] == goi)
    return dict(user_id=chuoi["user_id"], bang=bang_ra, an=an, cuoi=c, thich=thich.drop(NGOAI, errors="ignore"),
                goi=goi if n_khop else None, n_khop=n_khop, trong_goi=[x for x in bang_ra.business_id if x in trong],
                chac=float(np.sort(xs)[-5:].sum()), do_dai=len(chuoi["poi"]))


def xep_uu_tien(kq: list[dict], so_goi: int = 8) -> list[dict]:
    """Ai có nhiều điểm gợi ý khớp gói tour sẵn có thì lên trước, ngang nhau thì xét ai được mô hình dự đoán chắc hơn.
    so_goi: số cuộc Sales gọi kịp hôm nay."""
    ra = sorted(kq, key=lambda x: (-x["n_khop"], -x["chac"]))
    for i, x in enumerate(ra):
        x["thu_tu"] = i + 1
        if x["n_khop"]:
            x["viec"], x["mau"] = ("Gọi hôm nay", "alert") if i < so_goi else ("Trong tuần", "")
            x["vi_sao"] = f"{x['n_khop']} điểm gợi ý nằm trong gói {x['goi']}"
        else:
            x["viec"], x["mau"], x["vi_sao"] = "Theo dõi", "flat", "Chưa có gói tour nào khớp, nên hỏi thêm sở thích"
    return ra


def loi_mo_dau(x: dict) -> str:
    ten = x["bang"].set_index("business_id").poi_name
    cau = []
    if len(x["thich"]):
        cau.append(f"Khách hay thích {x['thich'].index[0].lower()} ({x['thich'].iloc[0]} nơi), lần gần nhất ghé {x['cuoi']['name']}.")
    else:
        cau.append(f"Lần gần nhất khách ghé {x['cuoi']['name']}.")
    if x["goi"]:
        cau.append(f"Mở lời bằng gói <b>{x['goi']}</b>, có {', '.join(ten[b] for b in x['trong_goi'][:2])}.")
    else:
        cau.append(f"Chưa có gói sẵn. Hỏi khách có muốn ghé {ten.iloc[0]} hoặc {ten.iloc[1]} không.")
    return " ".join(cau)
