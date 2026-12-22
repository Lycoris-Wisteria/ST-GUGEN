"""Ổ CẮM MÔ HÌNH. Màn hình chỉ biết hai thứ ở đây: nap_mo_hinh() và mh.du_doan(...).

App tự ưu tiên ST-GUGEN khi tep_mo_hinh/st_gugen/ có tệp weights.pt, không có thì chạy mô hình tạm CAGNN.
weights.pt quá 100 MB nên không nằm trong git: tải ở TAI_ST_GUGEN. Đổi checkpoint thì chạy mo_hinh/xuat_st_gugen.py.
"""
from __future__ import annotations
import json, pathlib
import numpy as np

GOC = pathlib.Path(__file__).parent.parent
TEP = GOC / "tep_mo_hinh"
TAI_ST_GUGEN = "https://github.com/Lycoris-Wisteria/ST-GUGEN/releases/download/st-gugen-weights-v1/weights.pt"


def thieu_weights_st_gugen():
    """Repo có đủ tệp ST-GUGEN trừ weights.pt, tức là người dùng chưa tải tệp đó về."""
    return (TEP / "st_gugen" / "info.json").exists() and not (TEP / "st_gugen" / "weights.pt").exists()


class CAGNN_:
    ten, tam_thoi = "CAGNN", True

    def __init__(self, thu_muc: pathlib.Path):
        import torch
        from mo_hinh.cagnn.model import CAGNN
        self.torch = torch
        self.info = json.load(open(thu_muc / "info.json", encoding="utf-8"))
        maps = json.load(open(thu_muc / "maps.json", encoding="utf-8"))
        self.poi_ids = np.array(maps["poi_ids"])
        self.so_diem = {p: i for i, p in enumerate(maps["poi_ids"])}
        self.so_khach = {u: i for i, u in enumerate(maps["user_ids"])}
        c = self.info["config"]
        # nhánh đồ thị chỉ dùng lúc huấn luyện (Eq.20 của bài báo), nên ở đây để đồ thị rỗng
        rong = dict(n_dist_bins=2, edge_src=[0], edge_dst=[0], cat_ids=np.zeros((1, 1)), d_out=np.zeros((1, 2)),
                    d_in=np.zeros((1, 2)), t_freq=np.zeros((1, 24)))
        self.net = CAGNN(c["n_users"], c["n_pois"], c["n_cats"], rong, c["dim"], max_len=c["max_len"])
        w = torch.load(thu_muc / "weights.pt", map_location="cpu", weights_only=True)
        thieu = [k for k in self.net.load_state_dict(w, strict=False).missing_keys
                 if k.startswith(("U.", "V.", "T.", "encoder.", "out."))]
        if thieu:
            raise ValueError(f"tệp mô hình thiếu tham số: {thieu[:3]}")
        self.net.eval()
        self.max_len = c["max_len"]

    def du_doan(self, chuoi: list[dict]) -> np.ndarray:
        """chuoi: [{user_id, poi: [business_id...], gio: [0..23...]}] -> ma trận xác suất [số khách, số điểm]."""
        torch = self.torch
        c = [(self.so_khach[x["user_id"]], [self.so_diem[p] for p in x["poi"]][-self.max_len:],
              list(x["gio"])[-self.max_len:]) for x in chuoi]
        L = max(len(p) for _, p, _ in c)
        poi, gio = np.zeros((len(c), L), "int64"), np.zeros((len(c), L), "int64")
        for i, (_, p, g) in enumerate(c):
            poi[i, :len(p)], gio[i, :len(g)] = p, g
        b = dict(poi=torch.from_numpy(poi), hour=torch.from_numpy(gio), length=torch.tensor([len(p) for _, p, _ in c]),
                 user=torch.tensor([u for u, _, _ in c]))
        with torch.no_grad():
            return torch.softmax(self.net(b, with_graph=False)["logits"], 1).numpy()


class STGUGEN:
    """ST-GUGEN (models/ST-GUGEN/v2). Tệp trong tep_mo_hinh/st_gugen/ do mo_hinh/xuat_st_gugen.py tạo ra.
    Mỗi chuỗi cần user_id, poi, gio và ngay (để biết thứ trong tuần). cam_xuc không cần lúc dự đoán:
    cảm xúc đã nằm sẵn trong tần suất ghé của các đồ thị, đếm từ tập huấn luyện.
    Hai đồ thị toàn cục không phụ thuộc khách nào, nên tính một lần trong __init__ rồi giữ lại."""
    ten, tam_thoi = "ST-GUGEN", False
    LO = 512        # số chuỗi mỗi lượt chạy, để bộ nhớ không phình khi nạp hàng nghìn khách

    def __init__(self, thu_muc: pathlib.Path):
        import sys, warnings
        from types import SimpleNamespace
        import torch
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")    # lớp đồ thị dùng ma trận thưa CSR
        code = str(pathlib.Path(__file__).parent / "st_gugen")
        sys.path.insert(0, code)            # model.py viết "from layers import ...", giữ nguyên như bản gốc
        try:
            from model import STGUGEN as Mang
            from layers import Adj
        finally:
            sys.path.remove(code)
        self.torch, self.Ns = torch, SimpleNamespace
        self.info = json.load(open(thu_muc / "info.json", encoding="utf-8"))
        maps = json.load(open(thu_muc / "maps.json", encoding="utf-8"))
        self.poi_ids = np.array(maps["poi_ids"])
        self.so_diem = {p: i for i, p in enumerate(maps["poi_ids"])}       # cột của ma trận trả về; id trong mô hình là i + 1
        self.so_khach = {u: i for i, u in enumerate(maps["user_ids"])}
        d = torch.load(thu_muc / "do_thi.pt", map_location="cpu", weights_only=True)
        self.net = Mang(d["sizes"], d["hp"])
        self.net.load_state_dict(torch.load(thu_muc / "weights.pt", map_location="cpu", weights_only=True))
        self.net.eval()
        n = d["n_poi"]
        self.g = SimpleNamespace(attributes=d["attributes"], adj_g=Adj(d["edge_g"], n), adj_d=Adj(d["edge_d"], n),
                                 **{k: d[k] for k in ("freq_g", "freq_u", "near_ids", "near_dis", "n_ids", "n_dis")})
        self.u = {k: d[k] for k in ("node_count", "node_start", "edge_count", "edge_start", "node_attributes", "edges")}
        self.Adj = Adj
        with torch.no_grad():
            self.chung = self.net.global_features(self.g)       # F_g, F_d: giống nhau cho mọi khách

    def _do_thi_khach(self, user):
        """Ghép đồ thị riêng G_u của các khách trong lượt thành một đồ thị, như StageData.users của models/"""
        torch, u = self.torch, self.u
        user, index = user.unique(return_inverse=True)
        n, m = u["node_count"][user], u["edge_count"][user]

        def day(start, count):
            off = count.cumsum(0) - count
            return torch.arange(int(count.sum())) + (start - off).repeat_interleave(count)
        nodes, first = day(u["node_start"][user], n), n.cumsum(0) - n
        edges = u["edges"][:, day(u["edge_start"][user], m)] + first.repeat_interleave(m)
        batch = torch.arange(len(user)).repeat_interleave(n)
        return self.Ns(attributes=u["node_attributes"][nodes], freq=self.g.freq_u[nodes], adj=self.Adj(edges, len(nodes)),
                       batch=batch, position=torch.arange(len(nodes)) - first[batch], index=index, n=len(user))

    def du_doan(self, chuoi: list[dict]) -> np.ndarray:
        """chuoi: [{user_id, poi: [business_id...], gio: [0..23...], ngay: [thời điểm...]}] -> ma trận xác suất [số khách, số điểm]."""
        import pandas as pd
        torch, ra = self.torch, []
        if chuoi and "ngay" not in chuoi[0]:
            raise ValueError("ST-GUGEN cần cột ngay (thời điểm ghé) trong mỗi chuỗi để biết thứ trong tuần")
        loai = self.g.attributes[:, 1].numpy()
        for i in range(0, len(chuoi), self.LO):
            lo = chuoi[i:i + self.LO]
            L = max(len(c["poi"]) for c in lo)
            x = np.zeros((len(lo), L, 5), "int64")          # [khách, điểm, category, giờ, thứ], đệm 0 bên phải
            for j, c in enumerate(lo):
                p = np.array([self.so_diem[b] + 1 for b in c["poi"]])
                x[j, :len(p)] = np.stack([np.full(len(p), self.so_khach[c["user_id"]] + 1), p, loai[p],
                                          np.asarray(c["gio"], "int64"), pd.to_datetime(np.asarray(c["ngay"])).dayofweek], 1)
            x = torch.from_numpy(x)
            chon = torch.zeros(x.shape[:2], dtype=torch.bool)
            chon[torch.arange(len(lo)), (x[:, :, 1] > 0).sum(1) - 1] = True      # dự đoán điểm sau check-in cuối
            with torch.no_grad():
                diem = self.net(x, chon, self._do_thi_khach(x[:, 0, 0]), self.g, self.chung)
                ra.append(torch.softmax(diem[:, 1:].double(), 1).float().numpy())      # bỏ cột 0 (ô đệm)
        return np.concatenate(ra) if ra else np.zeros((0, len(self.poi_ids)), "float32")


def nap_mo_hinh():
    if (TEP / "st_gugen" / "weights.pt").exists():
        return STGUGEN(TEP / "st_gugen")
    return CAGNN_(TEP / "cagnn")
