"""Xuất một checkpoint ST-GUGEN của models/ sang tep_mo_hinh/st_gugen/ để app dùng.

Chạy bằng môi trường của models/ (cần torch_geometric để đọc đồ thị trong models/processed/), đứng ở thư mục demo:

    ..\\models\\.venv\\Scripts\\python.exe mo_hinh/xuat_st_gugen.py <file .model.pt> [thư mục models]

<file .model.pt> là file run_experiments.py lưu trong results/<bộ>/runs/, ví dụ ST-GUGEN_a0.4_gd2_seed44.model.pt.
Cần chạy python prepare_data.py trong models/ trước, để có đồ thị của đúng bộ dữ liệu đó.

Ghi ra 4 tệp:
    weights.pt  tham số mô hình (state_dict)
    do_thi.pt   đồ thị và bảng thuộc tính mà mô hình cần lúc dự đoán, chỉ gồm tensor nên app không cần torch_geometric
    maps.json   user_ids, poi_ids: vị trí i là id i + 1 của mô hình (id 0 là ô đệm)
    info.json   cấu hình, seed, epoch, độ đo trên tập kiểm thử
"""
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8")
if len(sys.argv) < 2:
    sys.exit(__doc__)
CKPT = Path(sys.argv[1]).resolve()
MODELS = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "models"
OUT = Path(__file__).resolve().parents[1] / "tep_mo_hinh" / "st_gugen"
sys.path[:0] = [str(MODELS / "ST-GUGEN" / "v2"), str(MODELS / "Graph")]
import data as v2  # noqa: E402
from common import load  # noqa: E402

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
s = ck["setup"]
if s["model"] != "ST-GUGEN":
    sys.exit(f"{CKPT.name} là {s['model']}, không phải ST-GUGEN")
d = v2.StageData(s["data"], s["stage"], torch.device("cpu"))
if (d.root / "nguon.txt").read_text() != s["nguon"]:
    sys.exit("Đồ thị trong models/processed/ dựng từ dữ liệu khác với dữ liệu đã huấn luyện checkpoint này")
g = d.graphs("ST-GUGEN", s["alpha"])

# Bảng mã: Graph/common.load_checkins đánh số user, POI theo thứ tự sắp xếp trên cả ba tập, bắt đầu từ 1
goc = MODELS / "data" / s["data"]
ck_all = pd.concat([pd.read_parquet(goc / p / "checkins.parquet", columns=["user_id", "business_id"]) for p in ("train", "val", "test")])
user_ids, poi_ids = sorted(ck_all.user_id.unique()), sorted(ck_all.business_id.unique())
assert (len(user_ids), len(poi_ids)) == (d.n_user, d.n_poi), "Bảng mã không khớp số user, POI của đồ thị"
# Đối chiếu bảng mã với checkin_train.csv mà models/ đã dựng
hoc = pd.read_parquet(goc / "train" / "checkins.parquet", columns=["user_id", "business_id"])
if s["stage"] == 2:
    hoc = pd.concat([hoc, pd.read_parquet(goc / "val" / "checkins.parquet", columns=["user_id", "business_id"])])
so_u, so_p = {u: i + 1 for i, u in enumerate(user_ids)}, {p: i + 1 for i, p in enumerate(poi_ids)}
a = pd.DataFrame({"user": hoc.user_id.map(so_u), "poi": hoc.business_id.map(so_p)}).value_counts().sort_index()
b = d.checkins[["user", "poi"]].value_counts().sort_index()
assert a.equals(b), "Bảng mã dựng lại không khớp checkin_train.csv"

hp = {k: s["hyper"][k] for k in v2.config.HYPER}
do_thi = dict(
    sizes=d.sizes, hp=hp, alpha=s["alpha"], n_poi=d.n_poi,
    edge_g=load(d.root / "global_graph_data.pkl").edge_index.long(), edge_d=d.g_d.edge_index.long(),
    attributes=g.attributes, freq_g=g.freq_g, freq_u=g.freq_u, near_ids=g.near_ids, near_dis=g.near_dis, n_ids=g.n_ids, n_dis=g.n_dis,
    node_count=d.node_count, node_start=d.node_start, edge_count=d.edge_count, edge_start=d.edge_start,
    node_attributes=d.node_attributes, edges=d.edges)
OUT.mkdir(parents=True, exist_ok=True)
torch.save({k: v.contiguous() for k, v in ck["model"].items()}, OUT / "weights.pt")
torch.save(do_thi, OUT / "do_thi.pt")
json.dump({"user_ids": user_ids, "poi_ids": poi_ids}, open(OUT / "maps.json", "w", encoding="utf-8"))
info = dict(model="ST-GUGEN", checkpoint=CKPT.name, seed=s["seed"], epoch=ck["epoch"], nguon=s["nguon"],
            config=dict(data=s["data"], stage=s["stage"], alpha=s["alpha"], hyper=s["hyper"], sizes=d.sizes),
            test=dict(n=s["n_eval"], **ck["metrics"]))
json.dump(info, open(OUT / "info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"Đã xuất {CKPT.name} -> {OUT}")
print(f"  {d.n_user} khách, {d.n_poi} điểm, alpha {s['alpha']}, seed {s['seed']}, epoch {ck['epoch']}")
print("  test:", {k: round(v, 4) for k, v in info["test"].items()})
