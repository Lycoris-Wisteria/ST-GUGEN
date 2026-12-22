"""Huấn luyện CAGNN (code của nhóm) trên Yelp-PA và lưu đủ thứ để app dự đoán được.

    python mo_hinh/huan_luyen_cagnn.py bang_huan_luyen.parquet tep_mo_hinh/cagnn --epochs 15

Khác train.py gốc đúng một điểm quan trọng: lưu kèm bảng đổi mã (maps.json).
"""
import argparse, json, pathlib, sys, time
import numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE / "cagnn"))
from data import SeqSamples, audit_leakage, build_graph, load_table, prepare
from metrics import ranks_from_logits, summarize
from model import CAGNN

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--patience", type=int, default=3); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--dropout", type=float, default=.1); ap.add_argument("--l2", type=float, default=1e-6)
a = ap.parse_args()
KS = (5, 10, 20)
torch.manual_seed(a.seed); np.random.seed(a.seed)
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

# lọc như nhóm: chuỗi từ 3 điểm, khách từ 4 chuỗi, không lọc điểm ở bước cuối
prep = prepare(load_table(a.data, {}, None, None, a.seed), min_poi=1, min_user=1, min_seq_len=3, min_user_seqs=4)
graph = build_graph(prep, prep.split["train"])
audit_leakage(prep, graph)
print(json.dumps({k: v for k, v in prep.stats.items() if k != "category"}), flush=True)
tr, va, te = (SeqSamples(prep, prep.split[s], m) for s, m in (("train", "train"), ("val", "eval"), ("test", "eval")))
print(f"mẫu train={len(tr)} val={len(va)} test={len(te)} cạnh={len(graph['edge_src'])}", flush=True)
cfg = dict(n_users=prep.n_users, n_pois=prep.n_pois, n_cats=prep.n_cats, dim=a.dim, max_len=50)
net = CAGNN(prep.n_users, prep.n_pois, prep.n_cats, graph, a.dim, dropout=a.dropout)
opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=2 * a.l2)


@torch.no_grad()
def score(s):
    net.eval(); r = []
    for i in range(0, len(s), 512):
        b = s.collate(np.arange(i, min(i + 512, len(s))))
        r.append(ranks_from_logits(net(b, with_graph=False)["logits"], b["target"]).numpy())
    return summarize(np.concatenate(r), KS, "standard")


cnt = np.zeros(prep.n_pois)
for s in prep.split["train"]:
    np.add.at(cnt, prep.seqs[s]["poi"], 1)
order = np.argsort(-cnt, kind="stable"); rank_of = np.empty(prep.n_pois); rank_of[order] = np.arange(1, prep.n_pois + 1)
pop = summarize(rank_of[[prep.seqs[s]["poi"][-1] for s in prep.split["test"]]], KS, "standard")
print("đông khách nhất:", json.dumps(pop), flush=True)
json.dump(dict(user_ids=prep.user_ids, poi_ids=prep.poi_ids), open(out / "maps.json", "w", encoding="utf-8"))

def lo_theo_do_dai():
    """Trộn ngẫu nhiên rồi xếp các chuỗi dài gần bằng nhau vào cùng lô: đỡ phải đệm số 0, chạy nhanh hơn."""
    perm = np.random.permutation(len(tr)); lo = []
    for i in range(0, len(perm), a.batch * 25):
        c = perm[i:i + a.batch * 25]; c = c[np.argsort(tr.items[c, 1], kind="stable")]
        lo += [c[j:j + a.batch] for j in range(0, len(c), a.batch)]
    return [lo[i] for i in np.random.permutation(len(lo))]


best, bad = -1, 0
for ep in range(1, a.epochs + 1):
    net.train(); t = time.time(); tot = 0
    for n, ids in enumerate(lo_theo_do_dai()):
        l = net(tr.collate(ids), beta_kl=.7)["loss"]
        opt.zero_grad(); l.backward(); opt.step(); tot += l.item()
    v = score(va)
    print(f"vòng {ep} loss {tot/(n+1):.3f} val ACC@10 {v['ACC@10']:.4f} MRR {v['MRR']:.4f} {time.time()-t:.0f}s", flush=True)
    if v["MRR"] > best:
        best, bad = v["MRR"], 0
        keep = {k: x for k, x in net.state_dict().items() if k.startswith(("U.", "V.", "T.", "encoder.", "out."))}
        torch.save(keep, out / "weights.pt")
        m = score(te)
        json.dump(dict(model="CAGNN", config=cfg, epoch=ep, seed=a.seed, test=m, popular=pop, stats=prep.stats,
                       trained_at=time.strftime("%Y-%m-%d %H:%M")), open(out / "info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    else:
        bad += 1
        if bad >= a.patience:
            break
print("xong", open(out / "info.json").read()[:900])
