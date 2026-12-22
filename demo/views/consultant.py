import streamlit as st
import data, theme as T


def render():
    q, pk, grp = data.waiting_queue(), data.tour_packages(), data.top_groups()

    k = st.columns(4)
    bands = ["≤2 ngày", "3-5 ngày", "trên 5 ngày"]
    bv = [int((q.days_waiting <= 2).sum()), int(q.days_waiting.between(3, 5).sum()),
          int((q.days_waiting > 5).sum())]
    T.kpi(k[0], "Khách chờ tour riêng", len(q), f"{bv[2]} khách chờ quá 5 ngày", "alert",
          T.mini_bars(bands, bv, color=T.C1),
          caption="chia theo số ngày đã chờ", color=T.C1)

    low = int((pk.coverage < .3).sum())
    T.kpi(k[1], "Gói tour mẫu", len(pk), f"{low} gói nên rà soát", "",
          T.mini_bars(pk.package.tolist(), pk.coverage.tolist(), color=T.C2, hi=len(pk) - low, fmt="%{y:.0%}"),
          caption=f"độ phủ từng gói, trung bình {pk.coverage.mean():.0%}", color=T.C2)

    T.kpi(k[2], "Nhóm điểm đang hot", len(grp), f"dẫn đầu {grp.category.iloc[0].lower()}", "",
          T.mini_bars(grp.category, grp.n_customers, color=T.C3, hi=3),
          caption="số khách được gợi ý theo từng nhóm", color=T.C3)

    xs, ys = ["CK1", "CK2", "CK3", "CK4", "CK5", "CK6"], [742, 806, 913, 1004, 1131, 1240]
    T.kpi(k[3], "Khách đã có gợi ý", "1.240", "+18% so với chu kỳ trước", "",
          T.mini_area(xs, ys, color=T.C4),
          caption="qua 6 chu kỳ chạy mô hình gần nhất", color=T.C4)

    left, right = st.columns([7, 5], gap="medium")
    with T.box(left):
        T.head("Nhóm điểm được gợi ý cho nhiều khách nhất",
               "số khách có nhóm này trong top 20, ba nhóm dẫn đầu tô đậm")
        cols = [T.C2 if i < 3 else T.C2_L for i in range(len(grp))]
        st.plotly_chart(T.hbar(grp.category, grp.n_customers, colors=cols, h=355),
                        width="stretch", config=T.CFG)
    with T.box(right):
        T.head("Cơ cấu loại hình trong gợi ý", "tỷ trọng theo số khách")
        g = grp.head(4)
        other = int(grp.n_customers[4:].sum())
        labs = list(g.category) + ["Khác"]
        vals = list(g.n_customers) + [other]
        st.plotly_chart(T.gauge(labs, vals, "Tổng lượt gợi ý", f"{sum(vals):,}".replace(",", "."),
                                T.SERIES[:5], h=190),
                        width="stretch", config=T.CFG)
        T.legend(labs, vals, T.SERIES[:5])

    with T.box():
        t1, t2 = st.tabs([f"Gói tour mẫu ({len(pk)})", f"Khách chờ tour riêng ({len(q)})"])
        with t1:
            tb = pk[["package", "price_m", "n_points", "n_hot_points", "coverage"]].copy()
            tb["coverage"] = (tb.coverage * 100).round(0)
            tb.columns = ["Gói tour", "Giá (triệu)", "Số điểm", "Điểm đang hot", "Độ phủ xu hướng"]
            st.dataframe(tb.style.format({"Giá (triệu)": "{:.1f}", "Độ phủ xu hướng": "{:.0f}"}, decimal=","), hide_index=True,
                         width="stretch", height=213, column_config={
                             "Độ phủ xu hướng": st.column_config.ProgressColumn(
                                 format="%.0f%%", min_value=0, max_value=100)})
        with t2:
            cid = st.session_state.get("sel_wait")
            if cid not in set(q.customer_id):
                cid = q.iloc[0].customer_id
            tb = q[["name", "sales", "days_waiting", "note", "n_visits"]].copy()
            tb.columns = ["Khách", "Sales phụ trách", "Đã chờ (ngày)", "Ghi chú của Sales", "Lượt ghé"]
            st.dataframe(tb, hide_index=True, width="stretch", height=213, key="bang_cho",
                         on_select=T.chon_dong("bang_cho", q.customer_id, "sel_wait"), selection_mode="single-row")
            sel = q[q.customer_id.eq(cid)].iloc[0]
            rec = data.recommendations(cid).head(6)
            T.head(f"Điểm đến phù hợp · {sel['name']}",
                   " · ".join(f"{r['rank']}. {r.poi_name}" for _, r in rec.iterrows()))
