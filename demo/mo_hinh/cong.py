"""Ổ CẮM MÔ HÌNH. Màn hình chỉ biết hai thứ ở đây: nap_mo_hinh() và mh.du_doan(...).

Có ST-GUGEN thì làm đúng 2 việc, không phải sửa giao diện:
  1. chép tệp mô hình vào tep_mo_hinh/st_gugen/
  2. viết phần thân của lớp STGUGEN bên dưới
App tự ưu tiên ST-GUGEN khi thư mục đó có tệp weights.pt.
"""
from __future__ import annotations
import json, pathlib
import numpy as np

GOC = pathlib.Path(__file__).parent.parent
TEP = GOC / "tep_mo_hinh"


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
    """Chờ người làm mô hình bàn giao. Cần có đủ các thuộc tính và hàm giống CAGNN_:
    poi_ids, so_diem, so_khach, info (config + độ đo trên tập kiểm thử) và du_doan(chuoi).
    Mỗi chuỗi có sẵn user_id, poi, gio, ngay, cam_xuc (1 thích, 0 không thích, nan là không rõ).
    Khi chấm lại, chuỗi lấy từ du_lieu/mau_kiem_thu.parquet: mô hình cần thêm ngay, cam_xuc thì thêm hai cột đó vào tệp.
    Hai đồ thị toàn cục không phụ thuộc khách nào, nên tính một lần trong __init__ rồi giữ lại, du_doan sẽ nhanh."""
    ten, tam_thoi = "ST-GUGEN", False

    def __init__(self, thu_muc: pathlib.Path):
        raise NotImplementedError("Đã có tệp ST-GUGEN nhưng chưa viết phần nạp trong mo_hinh/cong.py")


def nap_mo_hinh():
    if (TEP / "st_gugen" / "weights.pt").exists():
        return STGUGEN(TEP / "st_gugen")
    return CAGNN_(TEP / "cagnn")
