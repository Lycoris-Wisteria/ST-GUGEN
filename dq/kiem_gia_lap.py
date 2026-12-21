"""Kiểm tra code bằng dữ liệu giả lập có lỗi: tạo dữ liệu giả có lỗi biết trước, chạy cùng bộ quy tắc, so số đếm được với số lỗi đã tạo."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .do_luong import BAD, GOOD, WARN, do_tat_ca, md
from .giam_sat import compare_runs, history_rows, quality_gate


FMT = "%Y-%m-%d %H:%M:%S"


UNKNOWN_B = "B" + "9" * 21


UNKNOWN_U = "U" + "9" * 21


def bid(i): return "B" + str(i).zfill(21)


def uid(i): return "U" + str(i).zfill(21)


def rid(i): return "R" + str(i).zfill(21)


def make_synthetic(out_dir: Path, seed: int = 7):
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp: dict[tuple, int] = {}
    aux: dict = {}

    def e(table, rule, v=1): exp[(table, rule)] = exp.get((table, rule), 0) + v

    n_u = 80
    ys = pd.Series(pd.Timestamp("2008-01-01") + pd.to_timedelta(rng.integers(0, 2800, n_u), unit="D") + pd.to_timedelta(rng.integers(0, 86000, n_u), unit="s"))
    users = pd.DataFrame({
        "user_id": [uid(i) for i in range(n_u)], "name": [f"User{i}" for i in range(n_u)],
        "review_count": [8 if i < 50 else 5 for i in range(n_u)], "yelping_since": ys.dt.strftime(FMT),
        "useful": 3, "funny": 2, "cool": 1, "fans": 0,
        "average_stars": [((2 * i) % 5 + 1) * 1.0 if i < 50 else 3.5 for i in range(n_u)],
    })
    users["elite"] = [f"{ys[i].year + 1},{ys[i].year + 2}" if i < 20 else "" for i in range(n_u)]
    def _fr(i):
        a, b = uid((i + 1) % 50), uid((i + 2) % 50)
        return ["None", "[]", f"['{a}', '{b}']", f"{a}, {b}"][i % 4]
    users["friends"] = [_fr(i) for i in range(n_u)]
    for c in ["hot", "more", "profile", "cute", "list", "note", "plain", "cool", "funny", "writer", "photos"]:
        users[f"compliment_{c}"] = 1
    users.loc[0, "average_stars"] = 2.8;  e("user", "S8")
    users.loc[1, "review_count"] = 3
    users.loc[2, "review_count"] = 20
    users.loc[50, "yelping_since"] = "2003-05-01 00:00:00"; e("user", "T2")
    users.loc[51, "yelping_since"] = "not a date";          e("user", "V6")
    users.loc[52, "yelping_since"] = "2023-02-01 00:00:00"; e("user", "T2")
    users.loc[53, ["yelping_since", "elite"]] = ["2010-03-03 10:00:00", "2019,2025"]; e("user", "S4")
    users.loc[54, ["yelping_since", "elite"]] = ["2010-03-03 10:00:00", "2005,2012"]; e("user", "S4")
    users.loc[56, "elite"] = "abc";                         e("user", "V9")
    users.loc[57, "average_stars"] = 7.0;                   e("user", "V7")
    users.loc[58, "compliment_hot"] = -1;                   e("user", "V4")
    users.loc[59, "name"] = None
    users.loc[60, "friends"] = None; users.loc[61, "friends"] = None
    users.loc[62, "user_id"] = "short";                     e("user", "V1")
    users.loc[63, "friends"] = f"['{uid(1)}', 'bad_id']";   e("user", "V11")
    users.loc[55, "yelping_since"] = "2004-10-12 08:46:11"
    users = pd.concat([users, users.iloc[[3, 4]]], ignore_index=True); e("user", "U1", 2)
    miss_elite = int((users["elite"].isna() | users["elite"].astype(str).str.strip().eq("")).sum())
    miss_friends = int((users["friends"].isna() | users["friends"].astype(str).str.strip().isin(["None", "[]"])).sum())
    e("user", "C7", miss_elite + miss_friends)

    n_b = 62
    az = np.arange(n_b) < 50
    biz = pd.DataFrame({
        "business_id": [bid(i) for i in range(n_b)], "name": [f"Biz{i}" for i in range(n_b)], "address": "1 Main St",
        "city": np.where(az, "Phoenix", "Philadelphia"), "state": np.where(az, "AZ", "PA"), "postal_code": np.where(az, "85001", "19019"),
        "latitude": np.where(az, rng.uniform(32.8, 33.6, n_b), rng.uniform(39.9, 40.1, n_b)),
        "longitude": np.where(az, rng.uniform(-112.5, -111.5, n_b), rng.uniform(-75.3, -75.0, n_b)),
        "stars": [((2 * i) % 5 + 1) * 1.0 if i < 40 else 3.0 for i in range(n_b)],
        "review_count": [10 if i < 40 else 0 for i in range(n_b)], "is_open": 1,
        "attributes": '{"RestaurantsTakeOut": "True"}', "categories": "Food, Restaurants", "hours": '{"Monday": "10:0-21:0"}',
    })
    biz.loc[0, "review_count"] = 30
    biz.loc[2, "stars"] = 1.0;            e("business", "S7")
    biz.loc[3, "state"] = "az";           e("business", "V8")
    biz.loc[7, "longitude"] = -73.2;      e("business", "V2")
    biz.loc[8, "latitude"] = 99.0;        e("business", "V2")
    biz.loc[9, "stars"] = 4.3;            e("business", "V3")
    biz.loc[10, "is_open"] = 2;           e("business", "V5")
    biz.loc[11, "review_count"] = -4;     e("business", "V4")
    biz.loc[[13, 14, 15], "postal_code"] = None; e("business", "C2", 3)
    biz.loc[16, "name"] = None;           e("business", "C1")
    biz.loc[[17, 18], "address"] = None;  e("business", "C7", 2)
    biz.loc[[19, 20, 21, 22, 23], "hours"] = None; e("business", "C7", 5)
    biz.loc[20, "city"] = "phoenix ";     e("business", "S5a")
    biz.loc[21, "city"] = "PHOENIX";      e("business", "S5a")
    biz.loc[22, "state"] = "PA";          e("business", "S5b")
    biz.loc[25, "attributes"] = "{bad";   e("business", "V12b")
    biz.loc[26, "hours"] = '{"Monday": "10-21"}'; e("business", "V10")
    biz.loc[27, "hours"] = '{"Monday": "0:0-0:0"}'
    biz.loc[45, "business_id"] = "x";     e("business", "V1")
    biz = pd.concat([biz, biz.iloc[[5, 6]]], ignore_index=True); e("business", "U1", 2); e("business", "U3", 2)
    aux["flagged_hours"] = 1
    aux["biz_sum_review_count"] = int(biz.drop_duplicates("business_id")["review_count"].sum())

    n_r = 400
    i_ = np.arange(n_r)
    u_idx, b_idx = i_ % 50, i_ % 40
    ys_dt = pd.to_datetime(users["yelping_since"].iloc[:50])
    date = ys_dt.to_numpy()[u_idx] + pd.to_timedelta(30 + (i_ * 37) % 2000, unit="D") + pd.to_timedelta((i_ * 911) % 86000, unit="s")
    rev = pd.DataFrame({
        "review_id": [rid(i) for i in i_], "user_id": [uid(u) for u in u_idx], "business_id": [bid(b) for b in b_idx],
        "stars": ((i_ * 7) % 5 + 1).astype(float), "useful": 1, "funny": 0, "cool": 0,
        "text": [f"review text {i}" for i in i_], "date": pd.Series(date).dt.strftime(FMT),
    })
    rev.loc[20:21, "business_id"] = UNKNOWN_B;  e("review", "S1", 2)
    rev.loc[30:33, "user_id"] = UNKNOWN_U;      e("review", "S1", 4)
    rev.loc[40:44, "date"] = "2023-03-01 10:00:00"; e("review", "T1", 5)
    rev.loc[50:51, "date"] = "2003-01-01 00:00:00"; e("review", "T1", 2); e("review", "S2", 2)
    for k in (60, 61, 62):
        rev.loc[k, "date"] = (pd.Timestamp(users.loc[k % 50, "yelping_since"]) - pd.Timedelta(days=400)).strftime(FMT); e("review", "S2")
    for k in (72, 77, 82):
        rev.loc[k, "stars"] = 6.0; e("review", "V3")
    rev.loc[90:91, "date"] = "garbage"; e("review", "V6", 2)
    rev.loc[[100, 101], "useful"] = -1; e("review", "V4", 2)
    rev.loc[[110, 111, 112, 113], "text"] = None; e("review", "C3", 4)
    rev.loc[120, "review_id"] = "short"; e("review", "V1")
    rev = pd.concat([rev, rev.iloc[[10, 11, 12]]], ignore_index=True); e("review", "U1", 3); e("review", "U4", 3)

    n_t = 100
    j = np.arange(n_t)
    tdate = ys_dt.to_numpy()[(j * 3) % 50] + pd.to_timedelta(60 + j * 11, unit="D")
    tip = pd.DataFrame({"user_id": [uid((k * 3) % 50) for k in j], "business_id": [bid(k % 40) for k in j],
                        "text": [f"tip {k}" for k in j], "date": pd.Series(tdate).dt.strftime(FMT), "compliment_count": 0})
    tip.loc[[10, 11], "date"] = "2022-08-01 00:00:00"; e("tip", "T1", 2)
    tip.loc[12, "business_id"] = UNKNOWN_B; e("tip", "S1")
    tip.loc[13, "user_id"] = UNKNOWN_U;    e("tip", "S1")
    for k in (14, 15):
        tip.loc[k, "date"] = (pd.Timestamp(users.loc[(k * 3) % 50, "yelping_since"]) - pd.Timedelta(days=100)).strftime(FMT); e("tip", "S2")
    tip.loc[16, "compliment_count"] = -1; e("tip", "V4")
    tip.loc[17, "date"] = "n/a"; e("tip", "V6")
    tip.loc[[20, 21, 22], "text"] = None; tip.loc[23, "text"] = "   "; e("tip", "C4", 4)
    tip = pd.concat([tip, tip.iloc[[30, 31]]], ignore_index=True); e("tip", "U2", 2)

    c_ = np.arange(500)
    ck = pd.DataFrame({"business_id": [bid(k % 40) for k in c_],
                       "checkin_time": (pd.Timestamp("2020-01-01") + pd.to_timedelta(c_ * 61, unit="min")).strftime(FMT)})
    ck.loc[10:11, "business_id"] = UNKNOWN_B; e("checkin", "S1", 2)
    ck.loc[100:103, "checkin_time"] = "2022-06-01 08:00:00"; e("checkin", "T3", 4)
    ck.loc[110, "checkin_time"] = "2001-01-01 00:00:00"
    ck.loc[111, "checkin_time"] = "xx"; e("checkin", "V6")
    ck.loc[[300, 301], "checkin_time"] = None; e("checkin", "C5", 2)
    ck = pd.concat([ck, ck.iloc[[200, 201, 202]]], ignore_index=True); e("checkin", "U1", 3)

    obs_u = rev.groupby("user_id").size()
    e("user", "S3", int((users["review_count"] < users["user_id"].map(obs_u).fillna(0)).sum()))
    obs_b = rev.groupby("business_id").size()
    e("business", "S6", int((biz["review_count"] != biz["business_id"].map(obs_b).fillna(0)).sum()))
    t_end = pd.Timestamp("2022-01-20")
    acts = pd.concat([rev[["business_id", "date"]].set_axis(["business_id", "t"], axis=1),
                      tip[["business_id", "date"]].set_axis(["business_id", "t"], axis=1),
                      ck[["business_id", "checkin_time"]].set_axis(["business_id", "t"], axis=1)])
    acts["t"] = pd.to_datetime(acts["t"], format=FMT, errors="coerce")
    last = acts[acts["t"].notna() & (acts["t"] < t_end)].groupby("business_id")["t"].max()
    opened = biz[pd.to_numeric(biz["is_open"]) == 1]
    recent = opened["business_id"].map(last) >= (t_end - pd.DateOffset(months=24))
    aux["T4_n"], aux["T4_violating"] = len(opened), int((~recent).sum())
    e("business", "T4", aux["T4_violating"])
    aux["n_reviews"] = len(rev)
    aux["coverage_num"] = 40
    aux["coverage_den"] = int(biz["business_id"].nunique())

    for name, df in [("business", biz), ("user", users), ("review", rev), ("tip", tip), ("checkin_events", ck)]:
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    aux["frames"] = {"business": biz, "user": users, "review": rev, "tip": tip, "checkin": ck}
    return exp, aux

def chay(cfg: dict) -> list[dict]:
    out = []
    add = lambda name, ok, detail="": out.append({"name": name, "ok": bool(ok), "detail": str(detail)[:300]})
    with tempfile.TemporaryDirectory() as d:
        exp, aux = make_synthetic(Path(d))
        c = copy.deepcopy(cfg)
        c["run"]["data_dir"] = d
        c["reference"]["T_ref"] = "2022-01-19"
        for r in c["tables"]["business"]["rules"]:
            if r["id"] == "S5b":
                r["share_min"] = 0.03
        kq, fr, _ = do_tat_ca(c)
    rl = fr["rules"].set_index(["table", "rule_id"])
    got = {k: int(v) for k, v in rl["n_violations"].items()}
    diff = {k: (v, got.get(k)) for k, v in exp.items() if got.get(k) != v}
    add("Số ô vi phạm của mọi quy tắc khớp số lỗi đã tạo", not diff, diff)
    fp = {k: v for k, v in got.items() if k not in exp and v}
    add("Không báo lỗi sai: quy tắc không có lỗi giả lập thì đếm được 0", not fp, fp)
    add("Mọi quy tắc trong quy_tac.yaml đều chạy được", not any(tr.warnings for tr in kq.values()),
        [w for tr in kq.values() for w in tr.warnings])

    n = kq["checkin"].n_rows
    c5, u1 = rl.loc[("checkin", "C5")], rl.loc[("checkin", "U1")]
    ok = c5["n_units"] == 2 * n and abs(c5["score"] - (1 - 2 / (2 * n))) < 1e-12 and u1["n_units"] == n - 2
    for _, a in fr["aspects"][fr["aspects"]["status"] == "Đo được"].iterrows():
        rr = fr["rules"][(fr["rules"]["table"] == a["table"]) & (fr["rules"]["aspect"] == a["aspect"])
                         & (fr["rules"]["level"] != "report") & (fr["rules"]["n_units"] > 0)]
        star_bad = ((rr["level"] == "star") & (rr["grade"] == BAD)).any()
        ok &= abs(a["score"] - rr["score"].mean()) < 1e-12 and bool(a["flag"]) == bool(star_bad)
    add("Điểm quy tắc = 1 − False/(True+False), ô N/A không xét; điểm khía cạnh = trung bình; cờ ⚑ đúng", ok)

    F = aux["frames"]
    rv, bz = F["review"], F["business"]
    lat, lon = pd.to_numeric(bz["latitude"]), pd.to_numeric(bz["longitude"])
    n_geo = int(rv["business_id"].isin(set(bz.loc[~lat.between(27, 54) | ~lon.between(-121, -74), "business_id"])).sum())
    n_orphan = int((~rv["business_id"].isin(set(bz["business_id"])) | ~rv["user_id"].isin(set(F["user"]["user_id"]))).sum())
    e = rl["n_exposed"]
    add("Độ phơi nhiễm khớp cách tính độc lập (POI sai tọa độ, review có business_id không tồn tại); cột mô hình không dùng không có đầu vào",
        (e[("business", "V2")], e[("review", "S1")]) == (n_geo, n_orphan) and rl.loc[("user", "S3"), "model_inputs"] == "",
        (e[("business", "V2")], e[("review", "S1")], n_geo, n_orphan))

    meta = {"run_id": "r2", "run_at": "t2", "T_ref": "2022-01-19", "version": "x", "config_sha256": "x"}
    cur = history_rows(fr, meta, {t: tr.profile for t, tr in kq.items()})
    same = compare_runs(c, cur, cur.assign(run_id="r1"))
    prev, cur2 = cur.copy(), cur.copy()
    k = (cur["kind"] == "rule") & (cur["table"] == "checkin") & (cur["item"] == "V1")
    prev.loc[k, ["value", "grade"]] = [1.0, GOOD]
    cur2.loc[k, ["value", "grade"]] = [0.985, WARN]
    kv = (cur2["kind"] == "volume") & (cur2["table"] == "tip")
    cur2.loc[kv, "value"] = cur2.loc[kv, "value"] * 0.5
    ks = (cur2["kind"] == "schema") & (cur2["table"] == "tip")
    cur2.loc[ks, "detail"] = "business_id;date;text;user_id"
    al = compare_runs(c, cur2, prev).set_index(["table", "kind", "item"])
    add("So với lần trước: đo lại y hệt thì không báo thay đổi; điểm giảm, số dòng giảm một nửa, mất cột thì WARNING",
        not same["reason"].str.contains("giảm|xấu đi|thay đổi|cột|lùi").any()
        and "giảm" in al.loc[("checkin", "rule", "V1"), "reason"]
        and al.loc[("tip", "volume", "n_rows"), "alert"] == "WARNING"
        and "compliment_count" in al.loc[("tip", "schema", "columns"), "reason"])
    passed, why = quality_gate(compare_runs(c, cur, cur.iloc[:0]))
    add("Cổng chất lượng chặn lỗi Tệ làm hỏng bản ghi mô hình (business.V2), bỏ qua lỗi Tệ không ảnh hưởng bản ghi nào (business.V1)",
        not passed and any(w.startswith("business.V2") for w in why) and not any(w.startswith("business.V1 ") for w in why), why)
    return out

def hien_ket_qua(res: list[dict]):
    md([f"**{sum(c['ok'] for c in res)}/{len(res)} kiểm tra đạt**", ""]
       + [f"- {'[ĐẠT]' if c['ok'] else '[KHÔNG ĐẠT]'} {c['name']}" + ("" if c["ok"] else f" - {c['detail']}") for c in res])
