"""Màn "Gợi ý điểm đến": nạp dữ liệu -> tiền xử lý -> chạy mô hình thật -> diễn giải cho Sales."""
import html, time
import numpy as np, pandas as pd
import streamlit as st
import theme as T
from mo_hinh import dien_giai as D
from mo_hinh.cong import TAI_ST_GUGEN, nap_mo_hinh, thieu_weights_st_gugen
from mo_hinh.tien_xu_ly import tien_xu_ly, vn

MAU = {"40 khách kiểm thử": "khach_mau_40.csv", "Tệp có lỗi": "khach_mau_co_loi.csv"}
CAO = 500          # chiều cao vùng cuộn của danh sách và phần gợi ý
TOI_DA = 100       # danh sách chỉ vẽ bấy nhiêu khách đầu, vẽ hàng nghìn thẻ làm trình duyệt treo. Tải csv vẫn đủ


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def mo_hinh():
    return nap_mo_hinh()


@st.cache_resource(show_spinner=False)
def du_lieu():
    return D.nap_du_lieu()


def ten_khach(mh, u):
    return f"Khách {mh.so_khach[u]:04d}" if u in mh.so_khach else "Khách mới"


def dau_trang(tieu_de, phu, mh):
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    a.markdown(f"<div class='h1'>{tieu_de}</div><div class='h1s'>{phu}</div>", unsafe_allow_html=True)
    if mh.tam_thoi:
        b.markdown("<div style='text-align:right'><span class='chip alert'>Mô hình tạm, chờ bản chính thức</span></div>",
                   unsafe_allow_html=True)
        if thieu_weights_st_gugen():
            st.info(f"Chưa có trọng số ST-GUGEN nên app đang chạy mô hình tạm. Tải [weights.pt]({TAI_ST_GUGEN}) (224 MB), "
                    "bỏ vào `demo/tep_mo_hinh/st_gugen/`, rồi tắt app và chạy lại.")


def _nhap_tay(mh, dl):
    a, b = st.columns(2)
    kh = a.selectbox("Khách", _khach_quen(tuple(mh.so_khach)[:1]), format_func=lambda u: ten_khach(mh, u))
    gio = b.number_input("Giờ ghé điểm đầu", 0, 23, 11)
    d = dl["diem"]
    ung_vien = d[d.index.isin(mh.so_diem) & d.nhom.ne(D.NGOAI)].nlargest(1500, "luot").index.tolist()
    chon = st.multiselect("Các điểm vừa ghé, theo thứ tự", ung_vien, default=ung_vien[:2],
                          format_func=lambda b: d.at[b, "name"], max_selections=10, placeholder="Chọn ít nhất một điểm")
    if not chon:
        return None
    bd = pd.Timestamp("2022-01-20") + pd.Timedelta(hours=gio)
    return pd.DataFrame(dict(user_id=kh, business_id=chon, date=[bd + pd.Timedelta(hours=i) for i in range(len(chon))],
                             sentiment=1))


@st.cache_data(show_spinner=False)
def _khach_quen(_):
    return pd.read_csv(D.DL / "khach_mau_40.csv").user_id.drop_duplicates().tolist()


def _nap(mh, dl):
    T.head("1. Nạp dữ liệu")
    nguon = st.segmented_control("Nguồn", ["Khách mẫu", "Tải tệp", "Nhập tay"], default="Khách mẫu",
                                 label_visibility="collapsed", width="stretch") or "Khách mẫu"
    if nguon == "Khách mẫu":
        m = st.selectbox("Tệp mẫu", list(MAU), help="40 khách lấy ngẫu nhiên từ tập kiểm thử, điểm ghé cuối đã được giấu. "
                                                    "Tệp có lỗi dùng để thử bước kiểm tra.")
        df, ma = pd.read_csv(D.DL / MAU[m]), m
    elif nguon == "Tải tệp":
        f = st.file_uploader("Tệp csv hoặc parquet", type=["csv", "parquet"],
                             help="Cần các cột user_id, business_id, date. Có thêm sentiment (0 hoặc 1) thì lý do gợi ý đầy đủ hơn.")
        df = None if f is None else (pd.read_parquet(f) if f.name.endswith("parquet") else pd.read_csv(f))
        ma = f and f"{f.name}-{f.size}"
    else:
        df = _nhap_tay(mh, dl)
        ma = None if df is None else "tay-" + str(hash(tuple(df.user_id) + tuple(df.business_id) + tuple(df.date)))
    return nguon, df, ma


def _buoc(nk):
    st.markdown("<div class='buocs'>" + "".join(
        f"<div class='buoc'><i class='{'cb' if c else ''}'>{'!' if c else '✓'}</i><b>{x}</b><span>{y}</span></div>"
        for x, y, c in nk) + "</div>", unsafe_allow_html=True)


def render():
    mh, dl, ss = mo_hinh(), du_lieu(), st.session_state
    dau_trang("Gợi ý điểm đến tiếp theo", "Nạp lịch sử ghé thăm, chạy mô hình, xem nên gọi khách nào trước", mh)

    # ---------------- hàng trên: nạp dữ liệu + tiền xử lý ----------------
    a, b = st.columns([4, 8])
    with T.box(a):
        nguon, df, ma = _nap(mh, dl)
        chay = st.button("Chạy mô hình", type="primary", width="stretch", disabled=df is None)
    with T.box(b):
        T.head("2. Tiền xử lý như lúc huấn luyện")
        chuoi = None
        if df is None:
            st.markdown("<div class='nhan'>Chọn dữ liệu ở khung bên trái, kết quả kiểm tra từng bước sẽ hiện ở đây.</div>",
                        unsafe_allow_html=True)
        else:
            try:
                bang, chuoi, nk = tien_xu_ly(df, mh)
            except ValueError as e:
                st.error(str(e))
            else:
                _buoc(nk)
                if chay and chuoi:
                    t = time.perf_counter()
                    xs = mh.du_doan(chuoi)
                    ss.kq = dict(ma=ma, xs=xs, chuoi=chuoi, bang=bang, giay=time.perf_counter() - t)
                    ss.pop("khach_chon", None)
                    ss.lan = ss.get("lan", 0) + 1       # mỗi lần chạy là một bộ nút xem mới, tránh giữ trạng thái cũ
                elif not chuoi:
                    st.warning("Không còn khách nào chạy được sau khi kiểm tra.")
        kq = ss.get("kq")
        kq = kq if kq and kq["ma"] == ma else None
        cho_ket_qua = st.empty()
    if not kq:
        st.markdown("<div class='trong'><b>Kết quả sẽ hiện ở đây</b><div>Danh sách khách nên gọi trước, các điểm gợi ý "
                    "cho từng khách, bản đồ và câu mở lời</div></div>", unsafe_allow_html=True)
        return

    # ---------------- hàng dưới: danh sách khách + gợi ý cho một khách ----------------
    a, b = st.columns([4, 8])
    trai, phai = T.box(a), T.box(b)
    with phai:
        c0, c2, c3 = st.columns([4.4, 2.5, 3.5], vertical_alignment="center")
        tieu_de = c0.empty()
        k = c2.selectbox("Số gợi ý", [5, 10, 20], index=1, format_func=lambda v: f"Top {v}", label_visibility="collapsed",
                         key=f"k{ss.lan}")
        kieu = c3.segmented_control("Xem dạng", ["Biểu đồ", "Bảng"], default="Biểu đồ", label_visibility="collapsed",
                                    width="stretch", key=f"kieu{ss.lan}") or "Biểu đồ"
    with trai:
        c1, c2 = st.columns([3, 2], vertical_alignment="center")
        c1.markdown("<div class='title'>3. Khách nên gọi trước</div>", unsafe_allow_html=True)
        nut_tai = c2.empty()
        c1, c2 = st.columns([3, 2], vertical_alignment="center")
        c1.markdown("<div class='nhan'>Số khách gọi kịp hôm nay</div>", unsafe_allow_html=True)
        n_goi = c2.number_input("Số khách gọi kịp hôm nay", 1, 100, 8, label_visibility="collapsed")
        loc = st.toggle("Chỉ gợi ý điểm du lịch", True, key=f"loc{ss.lan}",
                        help="Ẩn tiệm tóc, sửa xe, phòng khám... và nơi Yelp ghi đã đóng cửa. Thứ tự mô hình xếp giữ nguyên.")

    # diễn giải cho cả danh sách mất gần 1 giây, nên chỉ tính lại khi đổi số gợi ý, đổi bộ lọc hoặc chạy lại mô hình
    if ss.get("dg_cho") != (ss.lan, k, loc):
        with st.spinner(f"Đang viết lý do gợi ý cho {vn(len(kq['chuoi']))} khách..."):
            ss.dg = [D.goi_y(kq["xs"][i], c, kq["bang"], mh, dl, k, loc) for i, c in enumerate(kq["chuoi"])]
        ss.dg_cho = (ss.lan, k, loc)
    ds = D.xep_uu_tien(ss.dg, n_goi)
    hien = ds[:TOI_DA]
    if ss.get("khach_chon") not in {x["user_id"] for x in hien}:
        ss.khach_chon = ds[0]["user_id"]
    x = next(d for d in ds if d["user_id"] == ss.khach_chon)
    nut_tai.download_button("Tải csv", _xuat(ds, mh), "khach_nen_goi.csv", "text/csv", width="stretch")

    # đối chiếu với điểm khách đi thật: chỉ hiện khi đã có mô hình chính thức
    that = _dap_an() if nguon == "Khách mẫu" and not mh.tam_thoi else {}
    hang = {c["user_id"]: _hang(kq["xs"][i], mh, that[c["user_id"]]) for i, c in enumerate(kq["chuoi"]) if c["user_id"] in that}
    cho_ket_qua.markdown(
        f"<div class='xong'><span class='chip ok'>Đã chạy xong {len(kq['chuoi'])} khách</span><span>{D.so(kq['giay'], 2)} giây</span>"
        + (f"<span class='chip flat'>{sum(h <= k for h in hang.values())}/{len(hang)} khách đi đúng một trong {k} điểm gợi ý</span>"
           if hang else "") + "</div>", unsafe_allow_html=True)

    with trai:
        if len(ds) > len(hien):
            st.markdown(f"<div class='nhan'>Đang hiện {len(hien)} khách ưu tiên nhất trên {vn(len(ds))} khách. "
                        "Bấm Tải csv để xem đủ danh sách.</div>", unsafe_allow_html=True)
        with st.container(height=CAO - 80, border=False):
            nhom = None
            for d in hien:
                if d["viec"] != nhom:
                    nhom = d["viec"]
                    st.markdown(f"<div class='nhom'><span class='chip {d['mau']}'>{nhom}</span>"
                                f"{sum(y['viec'] == nhom for y in ds)} khách" + ("<em>gợi ý khớp gói tour</em>" if d is ds[0] else "") + "</div>", unsafe_allow_html=True)
                with st.container(key=f"khach{d['thu_tu']}"):
                    st.markdown(f"<div class='kh {'on' if d is x else ''}'><div class='so'>{d['thu_tu']}</div><div>"
                                f"<div class='ten'>{ten_khach(mh, d['user_id'])}</div><div class='vs'>{d['goi'] or 'chưa có gói hợp'}</div></div>"
                                f"<div class='kp'><b>{d['n_khop']}</b>/{k}</div></div>", unsafe_allow_html=True)
                    st.button(f"Xem {ten_khach(mh, d['user_id'])}", key=f"xem{d['thu_tu']}",
                              on_click=ss.__setitem__, args=("khach_chon", d["user_id"]))

    tieu_de.markdown(f"<div class='title mot'>Gợi ý cho {ten_khach(mh, x['user_id'])}</div><div class='sub mot'>"
                     f"Vừa ghé {html.escape(x['cuoi']['name'])}</div>", unsafe_allow_html=True)
    with phai:
        t = x["bang"]
        if kieu == "Bảng":
            v = t[["rank", "poi_name", "category", "p", "distance_km", "reason"]].assign(p=t.p * 100, reason=t.reason.str.split(", ").str[0])
            v.columns = ["Hạng", "Địa điểm", "Nhóm", "Xác suất", "Cách", "Dấu hiệu chính"]
            st.dataframe(v.style.format({"Xác suất": "{:.2f}%", "Cách": "{:.1f} km"}, decimal=","), hide_index=True,
                         width="stretch", height=min(CAO, 35 * (len(v) + 1) + 3), column_config={
                "Hạng": st.column_config.Column(width=50), "Địa điểm": st.column_config.Column(width=180),
                "Nhóm": st.column_config.Column(width=120), "Xác suất": st.column_config.Column(width=74),
                "Cách": st.column_config.Column(width=66), "Dấu hiệu chính": st.column_config.Column(width=200)})
            return
        l, r = st.columns([6, 5], gap="medium")
        with l.container(height=CAO, border=False):
            m = t.p.max()
            st.markdown("".join(
                f"<div class='dd'><div class='r'>{q.rank}</div><div><div class='n'>{html.escape(q.poi_name)}</div>"
                f"<div class='l'>{q.category}, cách {D.so(q.distance_km)} km</div>"
                f"<div class='l'><em>{html.escape(q.reason[0].upper() + q.reason[1:])}</em></div></div>"
                f"<div><div class='pt'>{D.so(q.p * 100, 2)}%</div><div class='b'><u style='width:{q.p / m * 100:.0f}%'></u></div></div></div>"
                for q in t.itertuples()), unsafe_allow_html=True)
        with r:
            T.legend_row([("Vừa ghé", T.C1, "dot"), ("Top 5", T.C2, "dot")] + ([("Còn lại", T.NHAT, "dot")] if k > 5 else []))
            g = t.copy()
            g["poi_name"] = g.poi_name.map(html.escape)
            gan = g[g.distance_km <= max(5, 3 * g.distance_km.median())]      # khung nhìn ôm các điểm gần
            tam, xa = (float(x["cuoi"].latitude), float(x["cuoi"].longitude)), len(g) - len(gan)
            st.plotly_chart(T.ban_do(g, tam, "Điểm vừa ghé", h=286, w=210, gan=gan), width="stretch", config=T.CFG_BAN_DO)
            if xa:
                st.markdown(f"<div class='nhan'>{xa} điểm ở xa, bấm nút trừ để xem</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='noi'><b>Gợi ý mở lời</b><br>{_an_toan(D.loi_mo_dau(x))}</div>", unsafe_allow_html=True)
            if x["user_id"] in that:
                st.markdown(f"<div class='that'><b>Khách đi thật tới</b><br>{html.escape(dl['diem'].at[that[x['user_id']], 'name'])}"
                            f", mô hình xếp hạng {vn(hang[x['user_id']])} trên {vn(len(mh.poi_ids))} điểm</div>", unsafe_allow_html=True)


def _an_toan(s):
    return html.escape(s).replace("&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>")


@st.cache_data(show_spinner=False)
def _dap_an():
    a = pd.read_parquet(D.DL / "dap_an.parquet")
    return dict(zip(a.user_id, a.business_id))


def _hang(xs, mh, b):
    return int((xs > xs[mh.so_diem[b]]).sum()) + 1


def _xuat(ds, mh):
    r = [{"Thứ tự": d["thu_tu"], "Khách": ten_khach(mh, d["user_id"]), "Nên làm": d["viec"], "Lý do": d["vi_sao"],
          "Gói tour": d["goi"] or "", **{f"Gợi ý {i + 1}": n for i, n in enumerate(d["bang"].poi_name.head(5))}} for d in ds]
    return pd.DataFrame(r).to_csv(index=False).encode("utf-8-sig")
