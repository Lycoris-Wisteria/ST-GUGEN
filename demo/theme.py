"""Màu và các khối dựng sẵn.

Quy ước màu: một dải xanh dương sang xanh lá, xanh dương C2 là chủ đạo, cam chỉ dành cho cảnh báo.
Mỗi thẻ KPI giữ đúng một màu; trong biểu đồ, màu gắn với ý nghĩa chứ không đổi tuỳ tiện.
"""
import streamlit as st
import plotly.graph_objects as go

# --- một dải màu liền mạch: xanh dương đậm -> xanh ngọc -> xanh lá -> lime ---
# Sắc độ đi đều (25-40-52-63-74-82%) và màu kề nhau trên vòng màu (203-201-178-150-118-86),
# nên các bậc đứng cạnh nhau vẫn thấy là một họ. Đây là điều làm bảng màu tham khảo "blend" được.
C1, C2, C3, C4, C5, C6 = "#0D4C73", "#197DB3", "#45C4C0", "#76CBA1", "#A1DB9F", "#C3E79A"
C1_T, C2_T, C3_T = "#E0E8ED", "#E1EEF5", "#E7F7F7"
C4_T, C5_T, C6_T = "#EDF8F3", "#F3FAF3", "#FAFDF5"
C1_D, C2_D, C3_D = "#03283F", "#074363", "#1C6E6B"
C4_D, C5_D, C6_D = "#25744D", "#277425", "#538415"
C2_L = "#BAD8E8"    # bậc nhạt của màu chủ đạo, dùng cho phần "còn lại"

# ngoài dải: chỉ dùng cho cảnh báo nên cố ý lệch hẳn khỏi họ màu
CORAL, CORAL_T, CORAL_D = "#E9743F", "#FCEDE6", "#913308"

SERIES = [C1, C2, C3, C4, C5, C6]
SCALE = SERIES
ALERT, ALERT_BG, ALERT_D = "#D2551E", CORAL_T, CORAL_D

# tên theo vai trò
BLUE,  BLUE_M,  BLUE_T,  BLUE_D  = C2, C2_L, C2_T, C1
GREEN, GREEN_M, GREEN_T, GREEN_D = C4, C5, C4_T, C4_D
AMBER, AMBER_M, AMBER_T, AMBER_D = CORAL, CORAL, CORAL_T, CORAL_D
SLATE, SLATE_T = "#9FB0BF", "#E3E9EE"
# tương thích tên cũ
MINT, MINT_M, MINT_T, MINT_D = C2, C2_L, C2_T, C1
ROSE, ROSE_T, ROSE_D = C4, C4_T, C4_D
VIOLET, VIOLET_T, VIOLET_D = C3, C3_T, C3_D
T900, T800, T700, T600 = C1, C2, C2, C3
T500, T400, T300, T200, T100 = C3, C2_T, C2_T, C2_T, C2_T
TEAL, TEAL_P, TEAL_BG, TEAL_D = C2, C2_T, C2_T, C1
ACC = C2

INK, INK2, INK3 = "#14202E", "#55677A", "#627386"
LINE, TRACK = "#E2E9F0", "#EEF2F7"
BG = "#EDF1F5"      # nền trang
CARD = "#FFFFFF"    # mọi khối nội dung dùng chung một nền

# tình trạng khách chạy đúng theo dải màu: đậm = chưa làm gì, nhạt dần = càng về đích
STATUS = {
    "Chưa tư vấn": C1, "Chờ tour riêng": C2, "Đã có tour riêng": C3,
    "Đã tư vấn": C4, "Đã đặt tour": C5, "Đã đi xong": C6,
}
FONT = '"Source Sans", "Source Sans Pro", -apple-system, "Segoe UI", Roboto, sans-serif'
NOMARGIN = dict(l=0, r=0, t=0, b=0)
CFG = {"displayModeBar": False}
# bản đồ: lăn chuột để cuộn trang chứ không phóng bản đồ, muốn phóng thì bấm nút ở góc
CFG_BAN_DO = {"scrollZoom": False, "displaylogo": False, "displayModeBar": True,
              "modeBarButtons": [["zoomInMap", "zoomOutMap", "resetViewMap"]]}

CSS = f"""
<style>
.stApp {{ background:{BG}; }}
#MainMenu, footer, header {{ visibility:hidden; }}
[data-testid="stExpandSidebarButton"] {{ visibility:visible; }}   /* gập thanh bên lại rồi vẫn mở ra được */
.block-container {{ padding:1.15rem 1.35rem 1.2rem; max-width:100%; }}
section[data-testid="stSidebar"] {{ background:{CARD}; border-right:1px solid {LINE}; }}
/* hẹp lại từ 300 xuống 226px; chỉ áp khi đang ở cỡ mặc định nên người dùng vẫn kéo rộng và gập được */
section[data-testid="stSidebar"][style*="width: 300px"] {{ width:226px !important; }}
[data-testid="stSidebarContent"] {{ padding:0 !important; }}
[data-testid="stSidebarHeader"] {{ height:44px; padding:8px 10px 0; margin:0; }}
[data-testid="stSidebarUserContent"] {{ padding:0 14px 16px; }}

/* chỉ các khối được đánh key "cardbox" mới là card */
div[class*="st-key-cardbox"] {{
    background:{CARD} !important; border:1px solid {LINE} !important;
    border-radius:14px; box-shadow:0 1px 2px rgba(21,35,46,.04);
    padding:16px 18px !important; gap:.4rem !important; }}
/* Streamlit đặt lề dưới âm cho khối chữ, làm khối kế tiếp đè lên: bỏ đi */
div[data-testid="stMarkdownContainer"] {{ margin-bottom:0 !important; }}
div[class*="st-key-cardbox"] {{ container-type:inline-size; }}
@container (max-width:235px) {{
    .kpihead {{ height:32px !important; }}
    .kpihead .lab {{ white-space:normal; font-size:12.5px; line-height:15px; }}
    .kpihead .big {{ font-size:25px; letter-spacing:-.4px; }}
    .kpifoot {{ margin-top:0 !important; }}
    .kpifoot .chip {{ max-width:100%; overflow:hidden; text-overflow:ellipsis; box-sizing:border-box; padding:3px 7px; }} }}
div[data-testid="stVerticalBlock"] {{ gap:.85rem; }}
div[data-testid="stHorizontalBlock"] {{ gap:.85rem; }}
div[class*="st-key-cardbox"] div[data-testid="stVerticalBlock"] {{ gap:.3rem; }}

h1,h2,h3,p,div,span,label {{ color:{INK}; }}
/* hàng tên thẻ + số: cao cố định nên 4 thẻ luôn thẳng hàng */
.kpihead {{ display:flex; align-items:flex-start; justify-content:space-between; gap:10px;
            height:30px; }}
.kpifoot {{ height:28px; margin-top:-8px; }}
.cap {{ font-size:12px; color:{INK3}; height:16px; line-height:16px; margin-top:-2px; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }}
.lab {{ font-size:13.5px; white-space:nowrap; color:{INK2}; font-weight:550;
        letter-spacing:.1px; line-height:14px; padding-top:1px; }}
.big {{ font-size:31px; font-weight:700; letter-spacing:-.8px; line-height:29px;
        color:{INK}; white-space:nowrap; }}
.title {{ font-size:15px; font-weight:650; color:{INK}; }}
.sub {{ font-size:12.5px; color:{INK3}; margin-top:2px; }}
.muted {{ font-size:12.5px; color:{INK2}; }}
.chip {{ display:inline-block; white-space:nowrap; padding:3px 9px; border-radius:7px;
         font-size:12px; font-weight:600; background:{BLUE_T}; color:{BLUE_D}; }}
.chip.alert {{ background:{ALERT_BG}; color:{ALERT_D}; }}
.chip.flat {{ background:{TRACK}; color:{INK2}; font-weight:500; }}
.dotlab {{ display:flex; align-items:center; justify-content:space-between; font-size:12.5px;
           color:{INK2}; padding:5px 0; border-bottom:1px solid {TRACK}; }}
.dotlab:last-child {{ border-bottom:none; }}
.dotlab b {{ color:{INK}; font-weight:700; font-size:13px; }}
.sw {{ width:9px; height:9px; border-radius:50%; display:inline-block; margin-right:9px; }}
.logo {{ font-weight:700; font-size:18px; color:{INK}; margin-left:10px; }}
.legrow {{ display:flex; flex-wrap:wrap; gap:4px 18px; font-size:12.5px; color:{INK2}; margin:4px 0 0; }}
.legrow span {{ display:inline-flex; align-items:center; gap:7px; color:{INK2}; }}
.legrow i {{ display:inline-block; }}
.pill {{ display:inline-block; white-space:nowrap; padding:5px 12px; border-radius:8px; font-size:12.5px;
         background:{CARD}; border:1px solid {LINE}; color:{INK2}; }}
hr {{ border-color:{LINE}; }}

/* ---- hai màn mô hình ---- */
.h1 {{ font-size:21px; font-weight:700; line-height:1.25; }}
.h1s {{ font-size:13px; color:{INK2}; margin-top:2px; }}
.navg {{ font-size:12.5px; color:{INK3}; margin:12px 0 0 10px; }}
div[class*="st-key-nav_"] button {{ justify-content:flex-start; border:0; background:transparent; padding:7px 10px;
    border-radius:9px; color:{INK2}; min-height:0; box-shadow:none; }}
div[class*="st-key-nav_"] button:hover {{ background:{TRACK}; }}
div[class*="st-key-nav_on"] button, div[class*="st-key-nav_on"] button:hover {{ background:{BLUE_T}; }}
div[class*="st-key-nav_"] button > div {{ justify-content:flex-start; width:100%; }}
div[class*="st-key-nav_"] button p {{ font-size:13.5px; color:{INK2}; text-align:left; }}
div[class*="st-key-nav_"] {{ margin-bottom:-11px; }}
button[data-testid="stBaseButton-primary"]:not(:disabled) p, span[data-tag] *, span[data-baseweb="tag"] * {{ color:#fff !important; font-weight:650; }}
button[data-testid="stBaseButton-secondary"] {{ min-height:0; padding:5px 12px; }}
button:disabled {{ background:{TRACK} !important; border-color:{LINE} !important; }}
button:disabled p {{ color:{INK3} !important; }}
div[class*="st-key-nav_on"] button p {{ color:{BLUE_D}; font-weight:650; }}
/* 6 bước tiền xử lý xếp lưới 3 cột, đọc hết trong một cái liếc */
.buocs {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px 16px; margin-top:6px; }}
.buoc {{ display:grid; grid-template-columns:18px 1fr; column-gap:9px; align-items:start; align-content:start; }}
.buoc i {{ width:18px; height:18px; border-radius:50%; background:{C4_D}; color:#fff; font:700 11px/18px sans-serif;
    text-align:center; margin-top:1px; }}
.buoc i.cb {{ background:{ALERT}; }}
.buoc b {{ font-size:14px; font-weight:650; line-height:1.3; }}
.buoc span {{ grid-column:2; color:{INK2}; font-size:13px; line-height:1.35; }}
.xong {{ border-top:1px solid {TRACK}; margin-top:8px; padding-top:10px; display:flex; flex-wrap:wrap; gap:8px;
    align-items:center; font-size:13.5px; }}
.trong {{ border:1.5px dashed #C9D5E0; border-radius:14px; padding:44px 24px; text-align:center; }}
.trong b {{ font-size:15px; }}
.trong div {{ font-size:13.5px; color:{INK2}; margin-top:4px; }}
.nhan {{ font-size:13.5px; color:{INK2}; }}
.ok {{ background:{C4_T}; color:{C4_D}; }}

/* danh sách khách: chia nhóm theo việc cần làm, mỗi khách hai dòng */
.nhom {{ display:flex; align-items:center; gap:8px; font-size:12.5px; color:{INK2}; padding:6px 10px 2px 0; }}
.nhom em {{ font-style:normal; margin-left:auto; }}
.mot {{ white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
div[class*="st-key-khach"] {{ position:relative; }}
div[class*="st-key-khach"] div[data-testid="stElementContainer"]:has(button) {{ position:absolute; inset:0; width:100%; }}
div[class*="st-key-khach"] .stButton, div[class*="st-key-khach"] button {{ width:100%; height:100%; opacity:0; }}
.kh {{ display:grid; grid-template-columns:24px 1fr auto; column-gap:10px; align-items:center; padding:6px 10px; border-radius:9px; }}
.kh.on {{ background:{BLUE_T}; }}
div[class*="st-key-khach"]:hover .kh:not(.on) {{ background:#F5F8FA; }}
div[class*="st-key-khach"]:focus-within .kh {{ outline:2px solid {C2}; }}
.kh .so {{ height:22px; border-radius:7px; background:{BLUE_T}; color:{BLUE_D}; font-size:12.5px; line-height:22px;
    font-weight:700; text-align:center; }}
.kh.on .so {{ background:{C2}; color:#fff; }}
.kh .ten {{ font-size:14px; font-weight:650; line-height:1.3; }}
.kh .vs {{ font-size:13px; color:{INK2}; line-height:1.3; }}
.kh .kp {{ font-size:13px; color:{INK2}; text-align:right; white-space:nowrap; }}
.kh .kp b {{ font-size:14px; color:{C1}; }}

/* từng điểm gợi ý */
.dd {{ display:grid; grid-template-columns:20px 1fr 84px; column-gap:10px; padding:7px 0; border-bottom:1px solid {TRACK}; }}
.dd:last-child {{ border:0; }}
.dd .r {{ font-weight:700; color:{C2}; font-size:14px; line-height:1.3; }}
.dd .n {{ font-size:14px; font-weight:650; line-height:1.3; }}
.dd .l {{ font-size:13px; color:{INK2}; line-height:1.35; }}
.dd .l em {{ font-style:normal; color:{C2_D}; }}
.dd .b {{ height:7px; border-radius:4px; background:{TRACK}; overflow:hidden; margin-top:5px; }}
.dd .b u {{ display:block; height:100%; border-radius:4px; background:{C2}; }}
.dd .pt {{ font-size:13px; font-weight:600; text-align:right; line-height:1.3; }}
.noi {{ background:{C4_T}; border-radius:10px; padding:11px 13px; font-size:13.5px; line-height:1.45; }}
.that {{ background:{TRACK}; border-radius:10px; padding:10px 13px; font-size:13.5px; line-height:1.45; }}

/* độ đo */
.dolon {{ display:flex; justify-content:space-between; gap:12px; align-items:center; min-height:34px; }}
.dolon b {{ font-size:15px; }}
.giai {{ font-size:13px; color:{INK2}; margin-bottom:2px; }}
.dolon .v {{ font-size:31px; font-weight:700; line-height:1.1; letter-spacing:-.6px; white-space:nowrap; }}
.dolon .v.cho {{ font-size:14px; font-weight:500; letter-spacing:0; color:{INK3}; line-height:1.5; }}
table.bm {{ width:100%; margin:0 !important; border-collapse:collapse; font-size:14px; }}
table.bm th {{ text-align:right; font-size:13px; font-weight:600; color:{INK2}; padding:5px 8px; border:0; white-space:nowrap; }}
table.bm td {{ text-align:right; padding:0 8px; height:37px; border:0; border-top:1px solid {TRACK}; white-space:nowrap; }}
table.bm th:first-child, table.bm td:first-child {{ text-align:left; }}
table.bm td span {{ font-size:13px; color:{INK3}; font-weight:400; margin-left:4px; }}
table.bm tr.me td {{ background:#F0F7FB; }}
table.bm td.nhat {{ font-weight:700; color:{C2_D}; }}
.nhom > * {{ white-space:nowrap; }}
/* cửa sổ hẹp (chia đôi màn hình, máy chiếu cũ): bớt lề và cột phụ để chữ khỏi rớt dòng */
@media (max-width:1180px) {{
    div[class*="st-key-cardbox"] {{ padding:14px !important; }}
    .dd {{ grid-template-columns:16px 1fr 58px; column-gap:8px; }}
    .nhom em {{ display:none; }}
    .kh {{ padding:6px; column-gap:8px; }}
    .buocs {{ gap:8px 10px; }}
    div[class*="st-key-cardbox"] [data-testid="stButtonGroup"] button {{ padding:4px 6px !important; min-width:0; }}
    div[class*="st-key-cardbox"] [data-testid="stButtonGroup"] button p {{ font-size:13px; white-space:nowrap; }}
    table.bm {{ font-size:13px; }} table.bm th {{ font-size:12px; padding:5px 5px; }} table.bm td {{ padding:0 5px; }}
    table.bm td span {{ display:none; }} }}
table.bm .cho, .xh .cho {{ color:{INK3}; font-weight:400; font-size:13px; }}
.xh {{ display:grid; grid-template-columns:86px 1fr 54px; column-gap:10px; align-items:center; height:37px; font-size:14px; }}
.xh b {{ font-weight:500; }}
.xh.me b, .xh.me .so:not(.cho) {{ font-weight:700; }}
.xh .tr {{ height:12px; border-radius:4px; background:{TRACK}; overflow:hidden; }}
.xh .tr u {{ display:block; height:100%; border-radius:4px; background:{C2_L}; }}
.xh.me .tr u {{ background:{C2}; }}
.xh .so {{ text-align:right; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


_N = [0]


def reset():
    """Gọi đầu mỗi lần vẽ lại để key của các card ổn định."""
    _N[0] = 0


def box(col=None, height="stretch"):
    """Một khối nội dung (card). height="stretch": hai khối cùng hàng luôn cao bằng nhau ở mọi cỡ màn hình."""
    _N[0] += 1
    target = col if col is not None else st
    key = f"cardbox{_N[0]}"
    try:
        return target.container(border=True, key=key, height=height)
    except Exception:            # Streamlit cũ chưa hỗ trợ "stretch"
        return target.container(border=True, key=key)


def chon_dong(bang, ma, luu):
    """Hàm gọi khi người dùng tích một dòng: ghi mã của dòng đó vào session_state[luu].
    Phải làm bằng callback. Nếu đọc dòng đang chọn rồi gọi st.rerun() thì trang tự chạy lại mãi, vì dòng vẫn đang được chọn."""
    ma = list(ma)

    def f():
        dong = st.session_state[bang].selection.rows
        if dong:
            st.session_state[luu] = ma[dong[0]]
    return f


def tint_of(color):
    """Bản nhạt của một màu nhấn, dùng cho nền chip."""
    return {C1: C1_T, C2: C2_T, C3: C3_T, C4: C4_T, C5: C5_T, C6: C6_T,
            C2_L: C2_T, CORAL: CORAL_T, SLATE: SLATE_T}.get(color, C2_T)


def dark_of(color):
    return {C1: C1_D, C2: C2_D, C3: C3_D, C4: C4_D, C5: C5_D, C6: C6_D,
            C2_L: C2_D, CORAL: CORAL_D, SLATE: INK2}.get(color, C2_D)


def _blank(fig, h):
    fig.update_layout(height=h, margin=NOMARGIN, showlegend=False, hovermode="x",
                      font=dict(family=FONT), xaxis=dict(visible=False, fixedrange=True),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(visible=False, fixedrange=True),
                      hoverlabel=dict(bgcolor="#fff", bordercolor=LINE,
                                      font=dict(size=12, color=INK, family=FONT)))
    return fig


# --- chart nhỏ nằm trong thẻ KPI --------------------------------------------
def _mix(color, k):
    """Pha màu với trắng, k=0 giữ nguyên, k=1 thành trắng."""
    r, g, b = [int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * k) for c in (r, g, b))


def mini_bars(x, y, color=BLUE, h=48, hi=None, fmt="%{y}"):
    t = _mix(color, .58)
    cols = [color if (hi is None or i < hi) else t for i in range(len(y))]
    f = go.Figure(go.Bar(x=x, y=y, marker_color=cols, marker_line_width=0,
                         hovertemplate="%{x} · <b>" + fmt + "</b><extra></extra>"))
    f.update_layout(bargap=.42)
    return _blank(f, h)


def mini_area(x, y, color=BLUE, h=48, fmt="%{y}"):
    rgb = tuple(int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    f = go.Figure(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=2.4),
                             fill="tozeroy", fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},.15)",
                             hovertemplate="%{x} · <b>" + fmt + "</b><extra></extra>"))
    f.update_layout(yaxis=dict(range=[min(y) * .9, max(y) * 1.06]))
    return _blank(f, h)


def mini_prog(pct, left="", right="", color=BLUE):
    st.markdown(
        f"<div style='height:48px;display:flex;flex-direction:column;justify-content:center'>"
        f"<div style='height:9px;border-radius:6px;background:{TRACK};overflow:hidden'>"
        f"<div style='height:100%;width:{pct*100:.0f}%;background:{color};border-radius:6px'></div></div>"
        f"<div style='display:flex;justify-content:space-between;font-size:12px;color:{INK3};margin-top:6px'>"
        f"<span>{left}</span><span>{right}</span></div></div>", unsafe_allow_html=True)


def _head_html(label, value, chip, chip_cls, color):
    c = (f"<span class='chip {chip_cls}' style='background:{tint_of(color)};"
         f"color:{dark_of(color)}'>{chip}</span>") if chip and chip_cls != "alert" else (
        f"<span class='chip alert'>{chip}</span>" if chip else "")
    return (f"<div class='kpihead'><div class='lab'>{label}</div>"
            f"<div class='big'>{value}</div></div><div class='kpifoot'>{c}</div>")


def kpi(col, label, value, chip=None, chip_cls="", chart=None, caption=None,
        tint="", h=56, color=BLUE):
    """Một thẻ KPI. caption là một dòng nói rõ biểu đồ nhỏ bên dưới đang vẽ cái gì."""
    with box(col):
        st.markdown(_head_html(label, value, chip, chip_cls, color), unsafe_allow_html=True)
        if chart is not None:
            st.plotly_chart(chart, width="stretch", config=CFG)
        st.markdown(f"<div class='cap'>{caption or ''}</div>", unsafe_allow_html=True)


def kpi_prog(col, label, value, chip, pct, left, right, color=BLUE, tint="", chip_cls=""):
    with box(col):
        st.markdown(_head_html(label, value, chip, chip_cls, color), unsafe_allow_html=True)
        mini_prog(pct, left, right, color)


# --- chart lớn ---------------------------------------------------------------
def gauge(labels, values, center_top, center_big, colors=None, h=210):
    f = go.Figure(go.Pie(
        labels=list(labels), values=list(values), hole=.68, sort=False,
        direction="clockwise", textinfo="none",
        marker=dict(colors=colors or SERIES[:len(values)], line=dict(color="#fff", width=4)),
        hovertemplate="%{label}<br><b>%{value}</b> (%{percent})<extra></extra>"))
    f.add_annotation(text=center_top, x=.5, y=.60, xref="paper", yref="paper", showarrow=False,
                     font=dict(color=INK3, family=FONT, size=12.5))
    f.add_annotation(text=f"<b>{center_big}</b>", x=.5, y=.41, xref="paper", yref="paper",
                     showarrow=False, font=dict(color=INK, family=FONT, size=27))
    f.update_layout(height=h, margin=dict(l=0, r=0, t=2, b=2), showlegend=False,
                    font=dict(family=FONT),
                    paper_bgcolor="rgba(0,0,0,0)",
                    hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(size=12, color=INK, family=FONT)))
    return f


def legend(labels, values, colors=None, pct=True):
    tot = sum(values) or 1
    cols = colors or SERIES[:len(labels)]
    rows = "".join(
        f"<div class='dotlab'><span><i class='sw' style='background:{c}'></i>{l}</span>"
        f"<b>{(v/tot):.0%}</b></div>" if pct else
        f"<div class='dotlab'><span><i class='sw' style='background:{c}'></i>{l}</span><b>{v}</b></div>"
        for l, v, c in zip(labels, values, cols))
    st.markdown(rows, unsafe_allow_html=True)


def column_chart(x, y, highlight=None, color=BLUE, h=260, yfmt=None, name="Giá trị"):
    cols = [color if (highlight is not None and i == highlight) else TRACK for i in range(len(x))]
    if highlight is None:
        cols = [color] * len(x)
    f = go.Figure(go.Bar(x=x, y=y, marker_color=cols, marker_line_width=0, name=name,
                         hovertemplate="%{x}<br><b>%{y}</b><extra></extra>"))
    f.update_layout(height=h, margin=dict(l=0, r=0, t=8, b=0), bargap=.42, showlegend=False,
                    font=dict(family=FONT),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(showgrid=False, tickfont=dict(size=12, color=INK3)),
                    yaxis=dict(gridcolor=TRACK, tickfont=dict(size=12, color=INK3),
                               zeroline=False, tickformat=yfmt),
                    hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(size=12, color=INK, family=FONT)))
    return f


def hbar(labels, values, text=None, colors=None, h=260):
    f = go.Figure(go.Bar(x=values, y=labels, orientation="h",
                         marker=dict(color=colors or BLUE, line=dict(width=0)),
                         text=text if text is not None else values, textposition="outside",
                         textfont=dict(size=12.5, color=INK2), cliponaxis=False,
                         hovertemplate="%{y}: <b>%{x}</b><extra></extra>"))
    f.update_layout(height=h, margin=dict(l=0, r=30, t=2, b=2), showlegend=False, bargap=.5,
                    font=dict(family=FONT),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(visible=False, range=[0, max(values) * 1.2]),
                    yaxis=dict(autorange="reversed", tickfont=dict(size=13, color=INK2)),
                    hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(size=12, color=INK, family=FONT)))
    return f


def ngat(s, n=7):
    """Ngắt nhãn dài thành nhiều dòng để Plotly khỏi xoay chéo."""
    dong = [""]
    for w in str(s).split():
        if dong[-1] and len(dong[-1]) + 1 + len(w) > n:
            dong.append("")
        dong[-1] = (dong[-1] + " " + w).strip()
    return "<br>".join(dong)


def grouped_bars(cats, a_vals, b_vals, a_name, b_name, h=260,
                 a_color=C5, b_color=C2, pct=False):
    fmt = "%{y:.0%}" if pct else "%{y}"
    cats = [ngat(c) for c in cats]
    f = go.Figure()
    f.add_bar(x=cats, y=a_vals, name=a_name, marker_color=a_color, marker_line_width=0,
              hovertemplate=a_name + ": <b>" + fmt + "</b><extra></extra>")
    f.add_bar(x=cats, y=b_vals, name=b_name, marker_color=b_color, marker_line_width=0,
              hovertemplate=b_name + ": <b>" + fmt + "</b><extra></extra>")
    f.update_layout(height=h, margin=dict(l=0, r=0, t=8, b=0), barmode="group", bargap=.4,
                    font=dict(family=FONT),
                    bargroupgap=.12, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    xaxis=dict(showgrid=False, tickangle=0, tickfont=dict(size=12.5, color=INK2)),
                    yaxis=dict(gridcolor=TRACK, tickfont=dict(size=12, color=INK3), zeroline=False,
                               tickformat=".0%" if pct else None),
                    hovermode="x unified",
                    hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(size=12, color=INK, family=FONT)))
    return f


def combo(x, bars, line, bar_name, line_name, h=260,
          bar_color=C5, line_color=C1):
    f = go.Figure()
    f.add_bar(x=x, y=bars, name=bar_name, marker_color=bar_color, marker_line_width=0,
              hovertemplate="%{x}<br>" + bar_name + ": <b>%{y}</b><extra></extra>")
    f.add_scatter(x=x, y=line, name=line_name, mode="lines+markers", yaxis="y2",
                  line=dict(color=line_color, width=3), marker=dict(size=7),
                  hovertemplate="%{x}<br>" + line_name + ": <b>%{y:.0%}</b><extra></extra>")
    f.update_layout(height=h, margin=dict(l=0, r=0, t=8, b=0), hovermode="x unified",
                    font=dict(family=FONT),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=.5,
                    showlegend=False,
                    xaxis=dict(showgrid=False, tickfont=dict(size=12, color=INK3)),
                    # cột vẽ ở trục y, đường vẽ ở trục y2 phủ lên trên nên không bị cột che
                    yaxis=dict(visible=False, rangemode="tozero"),
                    yaxis2=dict(overlaying="y", side="left", tickformat=".0%", gridcolor=TRACK,
                                dtick=.1, zeroline=False, rangemode="tozero", tickfont=dict(size=12, color=INK3)),
                    hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(size=12, color=INK, family=FONT)))
    return f


def legend_row(items):
    """items: (tên, màu, kiểu) với kiểu là "bar" | "line" | "dot"."""
    shape = {"bar": "width:11px;height:11px;border-radius:3px", "dot": "width:11px;height:11px;border-radius:50%",
             "line": "width:18px;height:3px;border-radius:2px"}
    st.markdown("<div class='legrow'>" + "".join(
        f"<span><i style='{shape[k]};background:{c}'></i>{n}</span>" for n, c, k in items)
        + "</div>", unsafe_allow_html=True)


def head(title, sub=None, right=None):
    """Tiêu đề block. Chỉ chia cột khi thật sự có nhãn bên phải, để chữ không xuống dòng sớm."""
    html = f"<div class='title'>{title}</div>" + (f"<div class='sub'>{sub}</div>" if sub else "")
    if right is None:
        st.markdown(html, unsafe_allow_html=True)
        return
    a, b = st.columns([3, 1])
    a.markdown(html, unsafe_allow_html=True)
    b.markdown(f"<div style='text-align:right;padding-top:2px'>{right}</div>",
               unsafe_allow_html=True)


def gom_diem(df, x, y, sat):
    """Các điểm nằm sát nhau hơn `sat` thì gộp thành một chấm mang nhiều số, để số không đè lên nhau.
    Trả về bảng: x, y, nhãn, có thuộc top 5 không, nội dung khi di chuột."""
    import numpy as np, pandas as pd
    x, y, nhom = np.asarray(x, float), np.asarray(y, float), []
    for i in np.argsort(df["rank"].to_numpy()):
        for g in nhom:
            if np.hypot(x[i] - x[g[0]], y[i] - y[g[0]]) < sat:
                g.append(i)
                break
        else:
            nhom.append([i])
    d = df.reset_index(drop=True)
    ra = []
    for g in nhom:
        so = [int(d["rank"][i]) for i in g]
        ra.append(dict(x=x[g[0]], y=y[g[0]], top=min(so) <= 5, n=len(g),
                       nhan=",".join(map(str, so[:2])) + ("…" if len(so) > 2 else ""),
                       chu="<br>".join(f"<b>{d['rank'][i]}. {d.poi_name[i]}</b><br>{d.category[i]}, cách "
                                       + f"{d.distance_km[i]:.1f} km".replace(".", ",") for i in g)))
    return pd.DataFrame(ra).sort_values("top")          # top 5 vẽ sau nên nằm trên


def _co_cham(nhan, top):
    """Đường kính chấm theo độ dài nhãn, để số luôn nằm gọn bên trong."""
    return (23 if top else 20) + 4.8 * max(0, len(nhan) - 2)


NHAT = "#4F8FB3"    # chấm "còn lại": vẫn nhạt hơn top 5 nhưng đủ đậm để đọc số trắng bên trong


# Nền bản đồ do TRÌNH DUYỆT tự tải, không cần API key. Đừng thêm bước thử mạng bằng Python ở đây: máy chủ và trình duyệt
# đi hai đường khác nhau, từng có lúc Python báo lỗi trong khi trình duyệt tải bình thường, làm bản đồ biến mất oan.
# Mất mạng thì vẫn thấy các điểm, vòng khoảng cách và nền xám nhạt, chỉ thiếu đường phố.
MAP_STYLE = dict(
    version=8, glyphs="https://fonts.openmaptiles.org/{fontstack}/{range}.pbf",
    sources=dict(osm=dict(type="raster", tiles=["https://tile.openstreetmap.org/{z}/{x}/{y}.png"], tileSize=256, maxzoom=19,
                          attribution='&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a>')),
    layers=[dict(id="nen", type="background", paint={"background-color": "#E9EEF2"}),
            dict(id="osm", type="raster", source="osm", paint={"raster-saturation": -.45, "raster-contrast": -.08, "raster-opacity": .8})])


def ban_do(df, center, who, h=300, w=420, gan=None):
    """Bản đồ các điểm gợi ý quanh vị trí khách. df: rank, poi_name, category, lat, lon, distance_km.
    gan: các điểm cần nằm trọn trong khung lúc mở ra (mặc định là tất cả), điểm còn lại kéo bản đồ sẽ thấy.
    Tâm và mức zoom phải tự tính: plotly để trống tâm thì bản đồ mở ở toạ độ (0, 0), tức là giữa biển."""
    import numpy as np
    khung = df if gan is None else gan
    lat, lon = np.append(khung.lat, center[0]), np.append(khung.lon, center[1])
    mid = (float((lat.min() + lat.max()) / 2), float((lon.min() + lon.max()) / 2))
    co = np.cos(np.radians(mid[0]))
    dlon, dlat = max(lon.max() - lon.min(), .005) * 1.25, max(lat.max() - lat.min(), .005) * 1.35 / co
    zoom = float(min(np.log2(360 * w / (512 * dlon)), np.log2(360 * (h - 44) / (512 * dlat)), 15))
    px = 512 * 2 ** zoom / 360                                   # số px trên một độ kinh tuyến
    mid = (mid[0] - 18 * co / px, mid[1])                        # chừa mép dưới cho dòng ghi nguồn OpenStreetMap
    f = go.Figure()
    # hai vòng khoảng cách quanh khách
    xa, goc = float(khung.distance_km.max()), np.linspace(0, 2 * np.pi, 90)
    for km in [k for k in (.5, 1, 2, 5, 10, 20, 50) if k <= max(xa, .5)][-2:]:
        y, x = center[0] + km / 110.57 * np.cos(goc), center[1] + km / (111.32 * np.cos(np.radians(center[0]))) * np.sin(goc)
        f.add_scattermap(lat=y, lon=x, mode="lines", line=dict(color="rgba(13,76,115,.45)", width=1.2), hoverinfo="skip")
        # phải kèm một chấm vô hình: plotly không tính được chỗ đặt chữ nếu chỉ có mode="text"
        f.add_scattermap(lat=[y[0]], lon=[x[0]], mode="markers+text", marker=dict(size=1, opacity=0), textposition="top center",
                         text=[f"{km:g} km".replace(".", ",")], textfont=dict(color=C1, size=12), hoverinfo="skip")
    for size, mau in ((44, "rgba(13,76,115,.22)"), (15, C1)):
        f.add_scattermap(lat=[center[0]], lon=[center[1]], mode="markers", marker=dict(size=size, color=mau, opacity=1),
                         hovertemplate=f"<b>{who}</b><extra></extra>")
    g = gom_diem(df, df.lon, df.lat / co, sat=44 / px)
    for top in (False, True):
        m = g[g.top.eq(top)]
        f.add_scattermap(lat=m.y * co, lon=m.x, mode="markers+text", text=m.nhan, textfont=dict(color="#fff", size=11),
                         marker=dict(size=[_co_cham(n, top) for n in m.nhan], color=C2 if top else NHAT, opacity=1),
                         customdata=m[["chu"]], hovertemplate="%{customdata[0]}<extra></extra>")
    f.update_layout(height=h, margin=NOMARGIN, showlegend=False, font=dict(family=FONT), paper_bgcolor="rgba(0,0,0,0)",
                    modebar=dict(orientation="v", bgcolor="rgba(255,255,255,.92)", color=INK2, activecolor=C2),
                    map=dict(style=MAP_STYLE, center=dict(lat=mid[0], lon=mid[1]), zoom=zoom),
                    hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(size=12, color=INK, family=FONT)))
    return f
