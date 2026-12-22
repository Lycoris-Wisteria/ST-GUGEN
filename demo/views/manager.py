import streamlit as st
import data, theme as T


def render(limit: int):
    cus, perf = data.customers(), data.sales_performance()
    trend, eff = data.monthly_trend(), data.suggestion_effect()
    over = perf[perf.n_customers > limit]

    k = st.columns(4)
    s = cus.status.value_counts().reindex(data.STATUSES).fillna(0).astype(int)
    T.kpi(k[0], "Khách đang phụ trách", len(cus),
          f"{len(over)} Sales vượt ngưỡng {limit}" if len(over) else "tất cả trong ngưỡng",
          "alert" if len(over) else "",
          T.mini_bars(s.index.tolist(), s.values.tolist(), color=T.C1),
          caption="chia theo tình trạng tư vấn", color=T.C1)

    T.kpi(k[1], "Tour đã bán", int(perf.n_sold.sum()), f"{len(perf)} Sales trong nhóm", "",
          T.mini_bars(perf.sales, perf.n_sold, color=T.C2),
          caption="tour bán được của từng Sales", color=T.C2)

    rate = perf.n_sold.sum() / perf.n_advised.sum()
    d = (trend.close_rate.iloc[-1] - trend.close_rate.iloc[-2]) * 100
    T.kpi(k[2], "Tỷ lệ chốt", f"{rate:.0%}", f"+{d:.0f} điểm so kỳ trước", "",
          T.mini_area(trend.month, trend.close_rate, color=T.C3, fmt="%{y:.0%}"),
          caption="tỷ lệ chốt 6 tháng gần nhất", color=T.C3)

    T.kpi(k[3], "Doanh thu kỳ này", f"{perf.revenue_m.sum()/1000:.2f} tỷ".replace(".", ","), f"+{trend.revenue_m.iloc[-1]/trend.revenue_m.iloc[-2]-1:.0%} so kỳ trước", "",
          T.mini_area(trend.month, trend.revenue_m, color=T.C4, fmt="%{y:.0f} tr"),
          caption="doanh thu theo tháng, đơn vị triệu đồng", color=T.C4)

    left, right = st.columns([7, 5], gap="medium")
    with T.box(left):
        T.head("Tỷ lệ chốt và doanh thu theo tháng")
        T.legend_row([("Doanh thu (triệu)", T.C5, "bar"), ("Tỷ lệ chốt", T.C1, "line")])
        st.plotly_chart(T.combo(trend.month, trend.revenue_m, trend.close_rate,
                                "Doanh thu (triệu)", "Tỷ lệ chốt", h=378),
                        width="stretch", config=T.CFG)
    with T.box(right):
        T.head("Khách theo tình trạng", f"{len(cus)} khách toàn nhóm")
        labs, vals = s.index.tolist(), s.values.tolist()
        cols = [T.STATUS[x] for x in labs]
        st.plotly_chart(T.gauge(labs, vals, "Tổng khách", len(cus), cols, h=190),
                        width="stretch", config=T.CFG)
        T.legend(labs, vals, cols)

    with T.box():
        t1, t2 = st.tabs(["Hiệu suất từng Sales", "Hiệu quả của gợi ý điểm đến"])
        with t1:
            tb = perf.copy()
            tb["close_rate"] = (tb.close_rate * 100).round(1)
            tb.columns = ["Sales", "Đang phụ trách", "Đã tư vấn", "Tour bán", "Tỷ lệ chốt",
                          "Doanh thu (tr)"]
            st.dataframe(
                tb.style.map(lambda v: f"color:{T.ALERT};font-weight:700" if v > limit else "",
                             subset=["Đang phụ trách"]),
                hide_index=True, width="stretch", height=213,
                column_config={
                    "Đang phụ trách": st.column_config.NumberColumn(
                        help=f"Tô cam khi vượt ngưỡng {limit} khách"),
                    "Tỷ lệ chốt": st.column_config.ProgressColumn(format="%.0f%%", min_value=0,
                                                                  max_value=60),
                    "Doanh thu (tr)": st.column_config.NumberColumn(format="%d tr")})
            if len(over):
                st.markdown(f"<div class='muted'>{len(over)} Sales vượt ngưỡng {limit} khách: "
                            f"{', '.join(over.sales)}</div>", unsafe_allow_html=True)
        with t2:
            a, b = st.columns([5, 7], gap="medium")
            with a:
                tb = eff.copy()
                tb["close_rate"] = (tb.close_rate * 100).round(1)
                tb.columns = ["Nhóm tour", "Lượt chào", "Đã đặt", "Tỷ lệ chốt"]
                st.dataframe(tb, hide_index=True, width="stretch",
                             column_config={"Tỷ lệ chốt": st.column_config.ProgressColumn(
                                 format="%.0f%%", min_value=0, max_value=60)})
                gap = (eff.close_rate.iloc[0] - eff.close_rate.iloc[1]) * 100
                st.markdown(f"<div class='muted'>Chênh lệch <b>{gap:.0f} điểm phần trăm</b>. "
                            "Dữ liệu bán hàng là giả lập nên chỉ minh họa cách đo.</div>",
                            unsafe_allow_html=True)
            with b:
                st.plotly_chart(
                    T.hbar(eff.group, (eff.close_rate * 100).round(0),
                           text=[f"{v:.0%}" for v in eff.close_rate],
                           colors=[T.C2, T.C5], h=150),
                    width="stretch", config=T.CFG)
