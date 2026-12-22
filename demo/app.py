"""Travel BI. Hai màn chạy mô hình (phần demo bắt buộc) và dashboard theo ba vai trò."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import streamlit as st
import theme as T
from views import sales, consultant, manager, goi_y, do_tin_cay

st.set_page_config(page_title="Travel BI", layout="wide", initial_sidebar_state="expanded")
T.inject()
T.reset()

MO_HINH = {"goi_y": "Gợi ý điểm đến", "do_tin_cay": "Độ tin cậy mô hình"}
VAI_TRO = {"sales": ("Sales", "Nguyễn Văn A"), "consultant": ("Travel Consultant", "Phạm Thu Hương"),
           "manager": ("Sales Manager", "Lê Quốc Dũng")}
ss = st.session_state
if "trang" not in ss:
    q = st.query_params
    ss.trang = next((m for m in (*MO_HINH, *VAI_TRO) if q.get("trang") == m), None) or \
        next((m for m, (vt, _) in VAI_TRO.items() if q.get("role") == vt), "goi_y")


def nut(ma, ten):
    if st.button(ten, key=f"nav_{'on' if ss.trang == ma else 'off'}_{ma}", width="stretch"):
        ss.trang = ma
        st.rerun()


days, limit = 7, 50
with st.sidebar:
    st.markdown("<div class='logo'>Travel BI</div><div class='navg'>Mô hình</div>", unsafe_allow_html=True)
    for ma, ten in MO_HINH.items():
        nut(ma, ten)
    st.markdown("<div class='navg'>Dashboard</div>", unsafe_allow_html=True)
    for ma, (ten, _) in VAI_TRO.items():
        nut(ma, ten)
    if ss.trang in ("sales", "manager"):
        st.markdown("<div class='navg' style='margin-top:18px'>Ngưỡng cảnh báo</div>", unsafe_allow_html=True)
    if ss.trang == "sales":
        days = st.number_input("Cần liên hệ sau (ngày)", 1, 30, 7,
                               help="Khách đã chào tour quá số ngày này mà chưa có kết quả thì coi là cần liên hệ lại")
    if ss.trang == "manager":
        limit = st.number_input("Số khách mỗi Sales", 10, 200, 50,
                                help="Sales phụ trách nhiều hơn mức này sẽ được tô cam")

if ss.trang in MO_HINH:
    (goi_y if ss.trang == "goi_y" else do_tin_cay).render()
    st.markdown("<div class='muted'>Lượt ghé và địa điểm lấy từ Yelp Open Dataset, khu vực Philadelphia. "
                "Gói tour là dữ liệu giả lập.</div>", unsafe_allow_html=True)
    st.stop()

vai, ten = VAI_TRO[ss.trang]
a, b = st.columns([3, 2], vertical_alignment="bottom")
a.markdown(f"<div class='h1'>Chào {ten}</div><div class='h1s'>{vai}, thứ hai 21/12/2026</div>", unsafe_allow_html=True)
b.markdown("<div style='text-align:right'><span class='pill'>Kỳ: 01/11 - 30/11/2026</span></div>", unsafe_allow_html=True)
if ss.trang == "sales":
    sales.render(ten, days)
elif ss.trang == "consultant":
    consultant.render()
else:
    manager.render(limit)
st.markdown("<div class='muted'>Toàn bộ số liệu ở ba trang dashboard là dữ liệu giả lập, chưa nối với mô hình.</div>",
            unsafe_allow_html=True)
