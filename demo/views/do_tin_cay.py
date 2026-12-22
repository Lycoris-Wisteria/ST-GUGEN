"""Màn "Độ tin cậy mô hình": độ đo trên tập kiểm thử, so sánh mô hình, và chấm lại ngay tại chỗ."""
import time
import numpy as np, pandas as pd
import streamlit as st
import theme as T
from mo_hinh import dien_giai as D
from mo_hinh.cong import TEP
from mo_hinh.tien_xu_ly import vn
from views.goi_y import dau_trang, mo_hinh

COT = ["ACC@5", "ACC@10", "ACC@20", "MAP@5", "MAP@10", "MAP@20", "MRR"]


def do_do(hang):
    h = np.asarray(hang, float)
    r = {f"ACC@{k}": float((h <= k).mean()) for k in (5, 10, 20)}
    r |= {f"MAP@{k}": float(np.where(h <= k, 1 / h, 0).mean()) for k in (5, 10, 20)}
    return r | {"MRR": float((1 / h).mean())}


def bang_so_sanh():
    """metrics.csv là nguồn số chung của app và báo cáo. Thêm hay bớt mô hình chỉ cần thêm bớt dòng.
    Ô nào trống thì app hiện "chờ số", điền vào là bảng, thẻ và biểu đồ tự đổi theo."""
    m = pd.read_csv(TEP / "metrics.csv")
    m[COT] = m[COT].apply(pd.to_numeric, errors="coerce")
    return m.fillna({"ghi_chu": ""})


def cham_lai(mh, n):
    t = pd.read_parquet(D.DL / "mau_kiem_thu.parquet")
    if n < len(t):
        t = t.sample(n, random_state=int(time.time()))
    hang, bd = [], time.perf_counter()
    t = t.assign(L=t.poi.map(len)).sort_values("L")
    for i in range(0, len(t), 256):
        g = t.iloc[i:i + 256]
        xs = mh.du_doan(g.drop(columns=["dap_an", "L"]).to_dict("records"))      # cột nào có trong tệp thì mô hình nhận được
        dich = np.array([mh.so_diem[b] for b in g.dap_an])
        hang.append((xs > xs[np.arange(len(g)), dich][:, None]).sum(1) + 1)
    return do_do(np.concatenate(hang)), len(t), time.perf_counter() - bd


def _the(cot, ten, giai, m):
    """Một độ đo của mô hình đề xuất, kèm mức hơn kém so với mô hình tốt nhất còn lại."""
    v, khac = m[ten].iloc[0], m.iloc[1:].dropna(subset=[ten])
    if pd.isna(v):
        so, y = "<div class='v cho'>chờ số</div>", ""
    else:
        so = f"<div class='v'>{D.so(v, 4)}</div>"
        y = ""
        if len(khac):
            t = khac.loc[khac[ten].idxmax()]
            d = (v / t[ten] - 1) * 100
            y = (f"<span class='chip {'ok' if d > 0 else 'alert'}'>{'cao' if d > 0 else 'thấp'} hơn {t.mo_hinh} "
                 f"{D.so(abs(d))}%</span>")
    with T.box(cot):
        st.markdown(f"<div class='dolon'><b>{ten}</b>{so}</div><div class='giai'>{giai}</div>{y}", unsafe_allow_html=True)


def _xep_hang(m, cot):
    """Thanh ngang xếp từ cao xuống thấp. Bao nhiêu mô hình cũng chỉ dùng hai màu: của nhóm và phần còn lại."""
    chinh, d = m.mo_hinh.iloc[0], m.sort_values(cot, ascending=False, na_position="last", kind="stable")
    lon = d[cot].max()
    st.markdown("".join(
        f"<div class='xh {'me' if r.mo_hinh == chinh else ''}'><b>{r.mo_hinh}</b><div class='tr'>"
        + (f"<u style='width:{r[cot] / lon * 100:.1f}%'></u></div><div class='so'>{D.so(r[cot], 4)}</div></div>" if pd.notna(r[cot])
           else "</div><div class='so cho'>chờ số</div></div>") for _, r in d.iterrows()), unsafe_allow_html=True)


def render():
    mh, m = mo_hinh(), bang_so_sanh()
    n_test = mh.info["test"]["n"]
    co_so = bool(m[COT].notna().any(axis=None))
    dau_trang("Độ tin cậy của mô hình", "Đo trên tập kiểm thử, là các chuyến đi gần nhất của mỗi khách mà mô hình chưa từng thấy", mh)

    for c, (ten, giai) in zip(st.columns(3), [("ACC@10", "Tỷ lệ khách đi đúng một trong 10 điểm gợi ý"),
                                              ("MAP@10", "Điểm đúng càng gần đầu top 10, số càng lớn"),
                                              ("MRR", "Như MAP nhưng xét cả danh sách")]):
        _the(c, ten, giai, m)

    a, b = st.columns([8, 4])
    with T.box(a):
        T.head("So sánh các mô hình", "Số tốt nhất ở mỗi cột được in đậm" if co_so else "Chưa có số, bảng tự hiện khi nhóm điền kết quả")
        nhat = m[COT].max()
        st.markdown("<table class='bm'><tr><th>Mô hình</th>" + "".join(f"<th>{c}</th>" for c in COT) + "</tr>" + "".join(
            f"<tr class='{'me' if i == 0 else ''}'><td><b>{r.mo_hinh}</b><span>{r.ghi_chu}</span></td>" + "".join(
                f"<td class='{'nhat' if r[c] == nhat[c] else ''}'>{D.so(r[c], 4)}</td>" if pd.notna(r[c]) else "<td class='cho'>-</td>"
                for c in COT) + "</tr>" for i, r in m.iterrows()) + "</table>", unsafe_allow_html=True)
    with T.box(b):
        T.head("Xếp hạng theo")
        cot = st.segmented_control("Độ đo", ["ACC@10", "MAP@10", "MRR"], default="ACC@10", label_visibility="collapsed",
                                   width="stretch") or "ACC@10"
        _xep_hang(m, cot)

    with T.box():
        c1, c2, c3 = st.columns([5, 4, 2], vertical_alignment="center")
        with c1:
            T.head("Chấm lại ngay tại chỗ", "Chờ mô hình chính thức" if mh.tam_thoi else
                   f"Chạy {mh.ten} trên tập kiểm thử rồi so với số trong bảng")
        ca = f"Tất cả {vn(n_test)}"
        n = c2.segmented_control("Số mẫu", ["200 mẫu", "1.000 mẫu", ca], default=ca, label_visibility="collapsed",
                                 width="stretch", disabled=mh.tam_thoi) or ca
        if c3.button("Chấm lại", type="primary", width="stretch", disabled=mh.tam_thoi):
            with st.spinner("Đang chạy mô hình..."):
                st.session_state.cham = cham_lai(mh, {"200 mẫu": 200, "1.000 mẫu": 1000}.get(n, 10 ** 9))
        if "cham" in st.session_state and not mh.tam_thoi:
            r, sl, giay = st.session_state.cham
            luu = m[m.mo_hinh.eq(mh.ten)][COT].iloc[0] if m.mo_hinh.eq(mh.ten).any() else pd.Series(index=COT, dtype=float)
            luu = luu.where(luu.notna(), pd.Series(mh.info["test"]))
            du = sl == n_test
            khop = du and all(abs(r[c] - luu[c]) < 5.1e-5 for c in COT)
            st.markdown("<table class='bm'><tr><th></th>" + "".join(f"<th>{c}</th>" for c in COT) + "</tr>" + "".join(
                f"<tr><td>{ten}</td>" + "".join(f"<td>{D.so(d[c], 4)}</td>" for c in COT) + "</tr>"
                for ten, d in (("Số trong bảng", luu), ("Vừa chạy", r))) + "</table>", unsafe_allow_html=True)
            nhan = ("<span class='chip ok'>Khớp hoàn toàn</span>" if khop else
                    "<span class='chip alert'>Lệch, cần kiểm tra lại</span>" if du else
                    "<span class='chip flat'>Mẫu nhỏ nên số dao động, chọn Tất cả để khớp</span>")
            st.markdown(f"<div class='xong'>{nhan}<span>{vn(sl)} mẫu, {D.so(giay)} giây</span></div>", unsafe_allow_html=True)
    if not mh.tam_thoi:
        i = mh.info
        st.markdown(f"<div class='muted'>{mh.ten}, seed {i['seed']}, vòng huấn luyện tốt nhất {i['epoch']}. "
                    "MAP@K lấy 1/thứ hạng nếu điểm đúng nằm trong K, trung bình trên toàn bộ mẫu.</div>", unsafe_allow_html=True)
