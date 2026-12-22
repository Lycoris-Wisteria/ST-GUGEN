import pandas as pd
import streamlit as st
import data, theme as T


MAP_H = 270


def render(sales_name: str, days: int = 7):
    cus = data.customers(days)
    cus = cus[cus.sales.eq(sales_name)].reset_index(drop=True)
    need = cus[cus.need_contact]
    mine = data.sales_monthly(sales_name)

    # chọn khách
    cid = st.session_state.get("sel_customer")
    if cid not in set(cus.customer_id):
        cid = need.iloc[0].customer_id if len(need) else cus.iloc[0].customer_id
        st.session_state.sel_customer = cid
    row = cus[cus.customer_id.eq(cid)].iloc[0]

    # ---------------- KPI ----------------
    # Mỗi thẻ: con số chính + một biểu đồ nhỏ BÓC TÁCH chính con số đó,
    # kèm một dòng nói rõ biểu đồ đang chia theo chiều nào.
    k = st.columns(4)
    s = cus.status.value_counts().reindex(data.STATUSES).fillna(0).astype(int)
    T.kpi(k[0], "Khách đang phụ trách", len(cus), f"{len(need)} khách cần liên hệ", "",
          T.mini_bars(s.index.tolist(), s.values.tolist(), color=T.C1),
          caption="chia theo tình trạng", color=T.C1)

    byreason = need.reason.str.split(" quá ").str[0].value_counts()
    T.kpi(k[1], "Cần liên hệ hôm nay", len(need), f"ngưỡng {days} ngày", "alert",
          T.mini_bars(byreason.index.tolist(), byreason.values.tolist(), color=T.C2),
          caption="chia theo lý do cần liên hệ", color=T.C2)

    d = (mine.close_rate.iloc[-1] - mine.close_rate.iloc[-2]) * 100
    T.kpi(k[2], "Tỷ lệ chốt", f"{mine.close_rate.iloc[-1]:.0%}", f"+{d:.0f} điểm so kỳ trước", "",
          T.mini_area(mine.month, mine.close_rate, color=T.C3, fmt="%{y:.0%}"),
          caption="tỷ lệ chốt 6 tháng gần nhất", color=T.C3)

    sold = int(mine.n_sold.iloc[-1])
    T.kpi(k[3], "Tour đã chốt", sold, "đạt mục tiêu 20 tour" if sold >= 20 else f"còn {20 - sold} tour tới mục tiêu", "",
          T.mini_bars(mine.month, mine.n_sold, color=T.C4),
          caption="tour tôi chốt được theo tháng", color=T.C4)

    # ---------------- chart ----------------
    left, right = st.columns([7, 5], gap="medium")
    rec = data.recommendations(cid)
    with T.box(left):
        T.head("Bản đồ điểm đến gợi ý", f"{row['name']}, 20 điểm quanh vị trí hiện tại",
               f"<span class='pill'>{row.status}</span>")
        T.legend_row([("Top 5", T.C2, "dot"), ("Còn lại", T.NHAT, "dot"),
                      ("Vị trí khách", T.C1, "dot")])
        st.plotly_chart(T.ban_do(rec, data.vi_tri(cid), row["name"], h=MAP_H), width="stretch", config=T.CFG_BAN_DO)
    with T.box(right):
        T.head("Độ khớp giữa gu khách và gợi ý",
               "tỷ trọng loại hình: nơi khách từng ghé so với 20 điểm được gợi ý")
        prof = data.category_profile(cid)
        rc = rec.category.value_counts()
        cats = list(dict.fromkeys(list(prof.category) + list(rc.index)))[:5]
        vis = [int(prof.set_index("category").n_visits.get(c, 0)) for c in cats]
        sug = [int(rc.get(c, 0)) for c in cats]
        tv, ts = max(sum(vis), 1), max(sum(sug), 1)
        T.legend_row([("Khách đã ghé", T.C5, "bar"), ("Mô hình gợi ý", T.C2, "bar")])
        st.plotly_chart(
            T.grouped_bars(cats, [v / tv for v in vis], [g / ts for g in sug],
                           "Khách đã ghé", "Mô hình gợi ý", h=MAP_H, pct=True),
            width="stretch", config=T.CFG)

    # ---------------- bảng ----------------
    with T.box():
        t1, t2 = st.tabs([f"Khách cần liên hệ ({len(need)})", f"Điểm gợi ý cho {row['name']}"])
        with t1:
            v = cus.sort_values(["need_contact", "last_contact"], ascending=[False, True])
            tb = v[["name", "status", "reason", "last_contact", "n_visits", "like_rate"]].copy()
            tb["like_rate"] = (tb.like_rate * 100).round(0)
            tb.columns = ["Khách", "Tình trạng", "Lý do cần liên hệ", "Gọi lần cuối",
                          "Lượt ghé", "Tỷ lệ thích"]
            st.dataframe(tb, hide_index=True, width="stretch", height=213, key="bang_khach", selection_mode="single-row",
                         on_select=T.chon_dong("bang_khach", v.customer_id, "sel_customer"), column_config={
                             "Gọi lần cuối": st.column_config.DateColumn(format="DD/MM"),
                             "Tỷ lệ thích": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
        with t2:
            rr = rec[["rank", "poi_name", "category", "distance_km", "reason"]].copy()
            rr.columns = ["Hạng", "Địa điểm", "Loại hình", "Cách (km)", "Vì sao gợi ý"]
            st.dataframe(rr, hide_index=True, width="stretch", height=213)
