"""
页面5：K线可视化 — 增强版（更多指标类型 + 技术指标面板 + 数据导出）
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db import get_stock_daily, get_stock_info
import utils.font_config  # noqa: F401
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils.kline import (
    prepare_kline_data, plot_kline,
    plot_kline_with_macd, plot_kline_with_boll,
    _ZH_FP,
)
from utils.theme import apply_theme, page_header, section_header, spacer, divider, empty_state

st.set_page_config(page_title="K线图", layout="wide")
apply_theme()
page_header("K线可视化", "📍 首页 / K线分析", "📈")

# 接收来自个股详情页的跳转参数
if 'nav_code' in st.query_params:
    nav_kline = st.query_params['nav_code']
    if nav_kline:
        stock_code = nav_kline
        st.info(f"🔗 已从个股详情页加载: {stock_code}")

# ── 输入区 ──
spacer(8)
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    stock_code = st.text_input("股票代码", value="300046", max_chars=6)
with col2:
    start_date = st.date_input(
        "开始日期",
        value=pd.to_datetime("20250101", format='%Y%m%d'),
    )
with col3:
    end_date = st.date_input(
        "结束日期",
        value=pd.to_datetime("20260401", format='%Y%m%d'),
    )

if not stock_code:
    st.stop()

stock_code = stock_code.strip()

# 图表选项
st.sidebar.header("📊 图表设置")
chart_type = st.sidebar.selectbox(
    "图表类型",
    [
        "标准K线 + 均线",
        "K线 + MACD",
        "K线 + 布林带",
        "K线 + 成交量放大",
    ],
)
mav_options = st.sidebar.multiselect(
    "均线周期", [5, 10, 20, 60, 120], default=[5, 10, 20],
)
# 多股对比模式
compare_codes = st.sidebar.text_input(
    "多股对比代码（逗号分隔）",
    value="",
    placeholder="如: 300046,000001,600036",
    help="输入多个股票代码，用英文逗号分隔",
)
show_volume = st.sidebar.checkbox("显示成交量", value=True)
kline_days = st.sidebar.slider("显示天数", 30, 500, 120)

# 股票信息
info = get_stock_info(stock_code)
if not info.empty:
    row = info.iloc[0]
    section_header(f"{row.get('stock_name', '')} ({stock_code}) — {row.get('industry', '')}")

# 加载数据
start_str = start_date.strftime('%Y%m%d')
end_str = end_date.strftime('%Y%m%d')
daily = get_stock_daily(stock_code, start_date=start_str, end_date=end_str)

if daily.empty:
    st.warning(f"{stock_code} 在 {start_str} ~ {end_str} 没有数据")
    st.stop()

st.info(f"加载 **{len(daily)}** 条日线数据 | 范围: {start_str} ~ {end_str}")

# 取最近 N 天
recent = daily.tail(kline_days)
kline_data = prepare_kline_data(recent)
name = info.iloc[0].get('stock_name', stock_code) if not info.empty else stock_code
title = f"{name} ({stock_code})"

# ============================================================
#  绘制主图表
# ============================================================
section_header(f"K线走势（{chart_type}）", "📈")

if chart_type == "标准K线 + 均线":
    fig = plot_kline(
        kline_data, title=title,
        mav=tuple(mav_options), show_volume=show_volume,
    )
elif chart_type == "K线 + MACD":
    fig = plot_kline_with_macd(kline_data, title=title)
elif chart_type == "K线 + 布林带":
    fig = plot_kline_with_boll(kline_data, title=title)
else:
    fig = plot_kline(
        kline_data, title=f"{title} + 成交量",
        mav=tuple(mav_options[:3]), show_volume=True,
        figsize=(14, 9),
    )

st.pyplot(fig)
plt.close(fig)
spacer(8)


# ============================================================
#  P1-14: 多股票对比
# ============================================================
if compare_codes.strip():
    # 解析代码列表
    code_list = [c.strip() for c in compare_codes.split(',') if c.strip()]
    # 将当前查看的股票也加入对比
    if stock_code not in code_list:
        code_list.insert(0, stock_code)

    section_header(f"多股对比 ({len(code_list)} 只)", "📊")

    # 加载每只股票的数据
    compare_data = {}
    for cc in code_list:
        cd = get_stock_daily(cc, start_date=start_str, end_date=end_str)
        if not cd.empty:
            compare_data[cc] = cd

    if len(compare_data) >= 2:
        ccol1, ccol2 = st.columns([1.5, 1])

        with ccol1:
            # 归一化价格对比图
            fig_cmp, ax_cmp = plt.subplots(figsize=(12, 5))
            colors_cmp = plt.cm.tab10(np.linspace(0, 1, len(compare_data)))

            for idx, (cc, cdf) in enumerate(compare_data.items()):
                recent_c = cdf.tail(kline_days)
                close_vals = recent_c['close_price'].astype(float).values
                normalized = close_vals / close_vals[0] * 100  # 归一化到100

                ci = get_stock_info(cc)
                cname = ci.iloc[0]['stock_name'] if not ci.empty else cc

                ax_cmp.plot(range(len(normalized)), normalized,
                            color=colors_cmp[idx], linewidth=1.5,
                            label=f'{cname}({cc})', marker='', markersize=2)

            ax_cmp.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
            ax_cmp.set_xticks([0, len(normalized)//4, len(normalized)//2,
                              3*len(normalized)//4, len(normalized)-1])
            ax_cmp.set_xticklabels(['起点', '25%', '50%', '75%', '终点'], fontsize=8)
            if _ZH_FP:
                ax_cmp.set_title('归一化价格对比（起始=100）', fontproperties=_ZH_FP, fontsize=11)
                ax_cmp.set_xlabel('交易日', fontproperties=_ZH_FP)
                ax_cmp.set_ylabel('相对价格', fontproperties=_ZH_FP)
            ax_cmp.legend(loc='upper left', fontsize=8)
            ax_cmp.grid(True, alpha=0.3)
            fig_cmp.tight_layout()
            st.pyplot(fig_cmp)
            plt.close(fig_cmp)

        with ccol2:
            # 收益统计表
            stats_rows = []
            for cc, cdf in compare_data.items():
                recent_c = cdf.tail(kline_days)
                if len(recent_c) >= 2:
                    start_p = float(recent_c.iloc[0]['close_price'])
                    end_p = float(recent_c.iloc[-1]['close_price'])
                    total_ret = (end_p - start_p) / start_p
                    max_p = recent_c['close_price'].astype(float).max()
                    min_p = recent_c['close_price'].astype(float).min()
                    max_gain = (max_p - start_p) / start_p
                    max_drop = (min_p - start_p) / start_p

                    ci = get_stock_info(cc)
                    cname = ci.iloc[0]['stock_name'] if not ci.empty else cc

                    stats_rows.append({
                        '代码': cc,
                        '名称': cname,
                        '区间收益': f"{total_ret:+.2%}",
                        '最大涨幅': f"{max_gain:+.2%}",
                        '最大回撤': f"{max_drop:+.2%}",
                        '波动率': f"{recent_c['close_price'].astype(float).pct_change().std()*100:.2f}%",
                    })

            if stats_rows:
                st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)
    elif compare_codes.strip():
        st.warning("未找到有效的股票数据，请检查代码是否正确")


# ============================================================
#  技术指标计算面板
# ============================================================
divider()
section_header("技术指标状态", "🔧")

close_prices = recent['close_price'].astype(float).values
dates_arr = recent.index if hasattr(recent, 'index') else range(len(close_prices))

# MA 均线系统
ma_panel_col1, ma_panel_col2 = st.columns([1, 1])
with ma_panel_col1:
    st.markdown("**均线系统**")
    for p in [5, 10, 20]:
        if len(close_prices) >= p:
            ma_val = close_prices[-p:].mean()
            prev_ma = close_prices[-(p+1):-1].mean() if len(close_prices) > p else ma_val
            trend = "↑" if ma_val > prev_ma else "↓"
            color = ":green[" if ma_val > prev_ma else ":red["
            st.caption(f"MA{p}: **{color}{ma_val:.2f}{'}' if color else f'{ma_val:.2f}'}** {trend}")
        else:
            st.caption(f"MA{p}: 数据不足")

    # 金叉/死叉判断
    if len(close_prices) >= 20:
        ma5_curr = close_prices[-5:].mean()
        ma10_curr = close_prices[-10:].mean()
        ma20_curr = close_prices[-20:].mean()
        ma5_prev = close_prices[-6:-1].mean() if len(close_prices) > 5 else ma5_curr
        ma10_prev = close_prices[-11:-1].mean() if len(close_prices) > 10 else ma10_curr
        ma20_prev = close_prices[-21:-1].mean() if len(close_prices) > 20 else ma20_curr

        signals = []
        if ma5_curr > ma10_curr and ma5_prev <= ma10_prev:
            signals.append(("MA5/MA10 金叉 🟢", "short_term_bullish"))
        elif ma5_curr < ma10_curr and ma5_prev >= ma10_prev:
            signals.append(("MA5/MA10 死叉 🔴", "short_term_bearish"))

        if ma5_curr > ma20_curr and ma5_prev <= ma20_prev:
            signals.append(("MA5/MA20 金叉 🟢", "mid_term_bullish"))
        elif ma5_curr < ma20_curr and ma5_prev >= ma20_prev:
            signals.append(("MA5/MA20 死叉 🔴", "mid_term_bearish"))

        for sig_text, sig_key in signals:
            if "金叉" in sig_text:
                st.success(sig_text)
            else:
                st.error(sig_text)
    else:
        st.caption("数据不足，无法判断金叉/死叉")

with ma_panel_col2:
    st.markdown("**MACD 状态**")
    if len(close_prices) >= 35:
        ema12 = pd.Series(close_prices).ewm(span=12, adjust=False).mean().values
        ema26 = pd.Series(close_prices).ewm(span=26, adjust=False).mean().values
        dif = ema12 - ema26
        dea = pd.Series(dif).ewm(span=9, adjust=False).mean().values
        macd_hist_val = (dif - dea) * 2

        cur_dif = dif[-1]
        cur_dea = dea[-1]
        cur_hist = macd_hist_val[-1]

        st.metric("DIF", f"{cur_dif:.4f}",
                   delta="正值偏多" if cur_dif > 0 else "负值偏空")
        st.metric("DEA", f"{cur_dea:.4f}")

        if cur_dif > cur_dea:
            hist_trend = "柱状由负转正 → 看多信号 ✅"
            st.success(hist_trend)
        elif abs(cur_hist) < 0.001:
            hist_trend = "接近零轴 → 转折点 ⚠️"
            st.warning(hist_trend)
        else:
            hist_trend = "柱状为负 → 看空信号 ❌"
            st.error(hist_trend)
    else:
        st.caption("数据不足(<35天)，无法计算 MACD")

    st.markdown("**布林带位置**")
    if len(close_prices) >= 20:
        mid_bb = close_prices[-20:].mean()
        std_bb = close_prices[-20:].std()
        upper_bb = mid_bb + 2 * std_bb
        lower_bb = mid_bb - 2 * std_bb
        last_close = close_prices[-1]

        bb_pos = (last_close - lower_bb) / (upper_bb - lower_bb) if upper_bb != lower_bb else 0.5
        bandwidth = (upper_bb - lower_bb) / mid_bb if mid_bb > 0 else 0

        if last_close > upper_bb:
            bb_status = f":red[**触及上轨**] (超买区)"
        elif last_close < lower_bb:
            bb_status = f":green[**触及下轨**] (超卖区)"
        else:
            bb_status = "**轨道内运行**"

        st.markdown(f"- 价格位置: {bb_status}")
        st.markdown(f"- 带宽: `{bandwidth:.2%}` {'(收窄)' if bandwidth < 0.05 else '(正常)'}")
        st.markdown(f"- 上轨: `{upper_bb:.2f}` | 中轨: `{mid_bb:.2f}` | 下轨: `{lower_bb:.2f}`")
    else:
        st.caption("数据不足(<20天)，无法计算布林带")


# P1-15 快捷跳转
spacer(12)
kcol1, kcol2 = st.columns(2)
with kcol1:
    if st.button("🔍 查看个股详情", use_container_width=True):
        st.query_params['nav_code'] = stock_code
        st.switch_page("pages/4_stock_detail.py")
with kcol2:
    if st.button("🏠 返回首页", use_container_width=True):
        st.switch_page("app.py")


# ============================================================
#  数据导出
# ============================================================
divider()
exp_col1, exp_col2, exp_col3 = st.columns(3)

with exp_col1:
    if st.button("📥 导出K线数据 CSV"):
        export_df = recent.copy()
        csv_content = export_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="下载 CSV",
            data=csv_content,
            file_name=f"kline_{stock_code}_{start_str}_{end_str}.csv",
            mime="text/csv",
        )

with exp_col2:
    st.caption(f"均线周期: {mav_options}")
    st.caption(f"显示天数: {kline_days} | 数据条数: {len(recent)}")

with exp_col3:
    with st.expander("查看原始数据"):
        st.dataframe(recent, use_container_width=True, hide_index=True)
