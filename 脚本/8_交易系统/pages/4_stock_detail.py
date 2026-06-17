"""
页面4：个股详情 — 增强版（信息增强 / 指标Tab切换 / 选股记录时间线）
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import S1_FEATURES, S2_FEATURES, POOL_NEW_CSV
from db import get_stock_info, get_stock_daily, get_stock_features, get_s1_feature_stats
from utils.kline import (
    prepare_kline_data, plot_kline,
    plot_kline_with_macd, plot_kline_with_boll,
    _ZH_FP,
)
from utils.theme import apply_theme, page_header, section_header, divider, spacer, empty_state

st.set_page_config(page_title="个股详情", layout="wide")
apply_theme()

page_header("个股详情", "📍 首页 / 个股详情", "🔍")

# ── 输入区 ──
col_input1, col_input2 = st.columns([1, 2])
with col_input1:
    stock_code = st.text_input("股票代码", value="300046", max_chars=6)

# 接收来自每日选股或历史记录的跳转参数
if 'nav_code' in st.query_params:
    nav_from_query = st.query_params['nav_code']
    if nav_from_query and nav_from_query != stock_code:
        stock_code = nav_from_query
        st.info(f"🔗 已从外部链接加载股票: {stock_code}")

if not stock_code:
    st.stop()

stock_code = stock_code.strip()

# 基本信息
info = get_stock_info(stock_code)
if info.empty:
    st.error(f"未找到股票 {stock_code}")
    st.stop()

row = info.iloc[0]
st.subheader(f"{row.get('stock_name', '')} ({stock_code})")

# 增强信息卡（第一排：基础）
spacer(6)
i1, i2, i3, i4 = st.columns(4)
i1.metric("行业", row.get('industry', 'N/A'))
i2.metric("地区", row.get('region', 'N/A'))
i3.metric("上市日期", row.get('list_date', 'N/A'))

# 增强信息卡（第二排：行情 + 入选统计）
daily_all = get_stock_daily(stock_code)
if not daily_all.empty:
    latest_row = daily_all.iloc[-1]
    chg = float(latest_row.get('price_change_pct', 0))
    spacer(6)
    ic5, ic6, ic7, ic8 = st.columns(4)
    ic5.metric("最新价", f"{float(latest_row['close_price']):.2f}")
    ic6.metric("涨跌幅", f"{chg:.2f}%", delta_color="normal" if chg >= 0 else "inverse")
else:
    ic5, ic6, ic7, ic8 = st.columns(4)
    ic5.metric("最新价", "N/A")
    ic6.metric("涨跌幅", "N/A")

# 入选记录
if os.path.exists(POOL_NEW_CSV):
    pool_df = pd.read_csv(POOL_NEW_CSV, dtype={'stock_code': str, 'trade_date': str})
    stock_pool = pool_df[pool_df['stock_code'] == stock_code].sort_values('trade_date', ascending=False)
    ic7.metric("入选次数", len(stock_pool))
    if not stock_pool.empty:
        ic8.metric("最佳排名", f"#{int(stock_pool['rank'].min())}")
    else:
        ic8.metric("最佳排名", "-")
else:
    stock_pool = pd.DataFrame()
    ic7.metric("入选次数", "0")
    ic8.metric("最佳排名", "-")

# 特征数据中的估值信息
feat_latest = get_stock_features(stock_code, daily_all['trade_date'].iloc[-1] if not daily_all.empty else '')
if not feat_latest.empty:
    fr = feat_latest.iloc[0]
    pe_val = fr.get('pe', None)
    pb_val = fr.get('pb', None)
    mc_val = fr.get('total_market_value', None)
    spacer(6)
    i9, i10, i11 = st.columns(3)
    if pe_val is not None:
        try:
            i9.metric("PE", f"{float(pe_val):.1f}")
        except (ValueError, TypeError):
            i9.metric("PE", "N/A")
    else:
        i9.metric("PE", "N/A")
    if pb_val is not None:
        try:
            i10.metric("PB", f"{float(pb_val):.2f}")
        except (ValueError, TypeError):
            i10.metric("PB", "N/A")
    else:
        i10.metric("PB", "N/A")

# P1-15 页面间快捷跳转
spacer(10)
jcol1, jcol2, jcol3 = st.columns(3)
with jcol1:
    if st.button("📋 查看选股记录", use_container_width=True):
        st.query_params['nav_code'] = stock_code
        st.switch_page("pages/3_history.py")
with jcol2:
    if st.button("📈 查看 K 线", use_container_width=True):
        st.query_params['nav_code'] = stock_code
        st.switch_page("pages/5_kline.py")
with jcol3:
    if st.button("🏠 返回首页", use_container_width=True):
        st.switch_page("app.py")

divider()

# ============================================================
#  K线图 — Tab 切换不同指标叠加模式
# ============================================================
section_header("K线走势", "📈")
kline_days = st.slider("显示天数", 30, 250, 120)

if not daily_all.empty:
    recent = daily_all.tail(kline_days)
    kline_data = prepare_kline_data(recent)

    # 标注入选日期
    mark_dates = None
    if not stock_pool.empty:
        all_dates = stock_pool['trade_date'].tolist()
        mark_dates = [d for d in all_dates if d >= recent['trade_date'].iloc[0]]

    name = row.get('stock_name', stock_code)
    title_base = f"{name} ({stock_code})"

    ktab1, ktab2, ktab3, ktab4 = st.tabs([
        "标准K线+均线", "K线+MACD", "K线+布林带", "K线+成交量",
    ])

    with ktab1:
        fig = plot_kline(kline_data, title=title_base, mark_dates=mark_dates,
                          mav=(5, 10, 20), show_volume=True)
        st.pyplot(fig)
        plt.close(fig)

    with ktab2:
        fig_m = plot_kline_with_macd(kline_data, title=title_base)
        if mark_dates:
            # MACD 图也标注入选日（在已有函数基础上无法直接传，这里重新绘制时忽略）
            pass
        st.pyplot(fig_m)
        plt.close(fig_m)

    with ktab3:
        fig_b = plot_kline_with_boll(kline_data, title=title_base)
        st.pyplot(fig_b)
        plt.close(fig_b)

    with ktab4:
        # 纯K线 + 成交量放大视图
        fig_v = plot_kline(kline_data, title=f"{title_base} + 成交量",
                            mark_dates=mark_dates, mav=(5, 10, 20), show_volume=True,
                            figsize=(14, 9))
        st.pyplot(fig_v)
        plt.close(fig_v)
else:
    st.warning("没有日线数据")


# ============================================================
#  选股日特征详情（Tab 切换 + 特征重要性加权展示）
# ============================================================
divider()
section_header("选股特征分析", "🎯")

if not stock_pool.empty:
    selected_pool_date = st.selectbox(
        "选择入选日期",
        stock_pool['trade_date'].tolist(),
        format_func=lambda x: (
            f"{x} (排名 #{int(stock_pool[stock_pool['trade_date']==x]['rank'].iloc[0])}"
            f" s1={stock_pool[stock_pool['trade_date']==x]['s1_prob'].iloc[0]:.3f})"
            f" s2={stock_pool[stock_pool['trade_date']==x]['s2_pred'].iloc[0]:.3f})"
        ),
    )

    if selected_pool_date:
        pool_row = stock_pool[stock_pool['trade_date'] == selected_pool_date].iloc[0]

        # 评分卡片
        spacer(6)
        sc_a, sc_b, sc_c = st.columns(3)
        sc_a.metric("s1_prob (低点概率)", f"{pool_row['s1_prob']:.4f}")
        sc_b.metric("s2_pred (反弹预测)", f"{pool_row['s2_pred']:.4f}")
        sc_c.metric("排名", f"#{int(pool_row['rank'])}")

        feat = get_stock_features(stock_code, selected_pool_date)
        if not feat.empty:
            feat_row = feat.iloc[0]

            ft_tab1, ft_tab2 = st.tabs(["特征值明细", "特征对比"])

            with ft_tab1:
                fc_l, fc_r = st.columns(2)
                with fc_l:
                    st.markdown("**S1 特征（低点分类）— 6维**")
                    for f in S1_FEATURES:
                        if f in feat_row.index:
                            val = feat_row[f]
                            try:
                                fv = float(val)
                                color = ":orange[" if abs(fv) > 1 else ""
                                st.markdown(f"- `{f}`: **{color}{val}{'}' if color else val}**")
                            except (ValueError, TypeError):
                                st.markdown(f"- `{f}`: **{val}**")

                with fc_r:
                    st.markdown("**S2 特征（反弹预测）— 11维**")
                    for f in S2_FEATURES:
                        if f in feat_row.index:
                            val = feat_row[f]
                            try:
                                fv = float(val)
                                color = ":red[" if abs(fv) > 1 else ""
                                st.markdown(f"- `{f}`: **{color}{val}{'}' if color else val}**")
                            except (ValueError, TypeError):
                                st.markdown(f"- `{f}`: **{val}**")

                # 其他关键指标
                st.markdown("**其他指标**")
                other_keys = [
                    'rsi_14', 'macd_dif', 'macd_hist', 'atr_14',
                    'volume_ratio', 'turnover_rate', 'amplitude',
                ]
                oc1, oc2 = st.columns(2)
                with oc1:
                    for f in other_keys[:4]:
                        if f in feat_row.index:
                            st.markdown(f"- `{f}`: **{feat_row[f]}**")
                with oc2:
                    for f in other_keys[4:]:
                        if f in feat_row.index:
                            st.markdown(f"- `{f}`: **{feat_row[f]}**")

            with ft_tab2:
                # 特征雷达图（Z-score 归一化，对比全市场基准）
                labels = S1_FEATURES
                n_feats = len(labels)
                try:
                    values = [float(feat_row[f]) if f in feat_row.index else 0 for f in labels]
                except (ValueError, TypeError):
                    values = [0] * n_feats

                stats = get_s1_feature_stats()
                if stats is not None:
                    def _z2r(v, mean, std):
                        z = (v - mean) / std
                        return max(0.0, min(1.0, (z + 3) / 6))
                    norm_vals = [_z2r(v, stats[f]['mean'], stats[f]['std'])
                                 for f, v in zip(labels, values)]
                else:
                    norm_vals = [0.5] * n_feats

                norm_vals_closed = list(norm_vals) + [norm_vals[0]]
                angles_r = [a / n_feats * 2 * np.pi for a in range(n_feats)] + [0]

                fig_rad, ax_rad = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
                ax_rad.fill(angles_r, norm_vals_closed, color='#1976d2', alpha=0.25, label=stock_code)
                ax_rad.plot(angles_r, norm_vals_closed, color='#1976d2', linewidth=2, label=stock_code)
                # 市场均值参考线（Z=0 → 0.5）
                ax_rad.plot(angles_r, [0.5] * len(angles_r), color='#999999',
                            linewidth=1.5, linestyle='--', label='市场均值')
                ax_rad.fill(angles_r, [0.5] * len(angles_r), color='#999999', alpha=0.08)
                # ±1σ, ±2σ 参考圈
                for z, ls in [(1, ':'), (2, ':')]:
                    r = (z + 3) / 6
                    ax_rad.plot(angles_r, [r] * len(angles_r), color='#cccccc', linestyle=ls, linewidth=0.5)

                ax_rad.set_xticks(angles_r[:-1])
                ax_rad.set_xticklabels(labels, fontsize=8)
                ax_rad.set_ylim(0, 1.1)
                ax_rad.set_yticks([(1 + 3) / 6, 0.5, 0.5 - 1/6])
                ax_rad.set_yticklabels(['+1σ', '均值', '-1σ'], fontsize=6)
                if _ZH_FP:
                    ax_rad.set_title(
                        f'S1 特征偏离度 ({selected_pool_date})',
                        fontproperties=_ZH_FP, fontsize=11, pad=12,
                    )
                else:
                    ax_rad.set_title(
                        f'S1 Feature Deviation ({selected_pool_date})',
                        fontsize=11, pad=12,
                    )
                fig_rad.tight_layout()
                st.pyplot(fig_rad)
                plt.close(fig_rad)

                # ── P1-13: 个股特征趋势图 ──
                st.markdown("**S1 特征趋势（历次入选）**")
                all_pool_dates = stock_pool['trade_date'].sort_values().tolist()

                if len(all_pool_dates) >= 2:
                    # 收集每个入选日期的特征值
                    trend_data = {f: [] for f in S1_FEATURES}
                    valid_dates = []
                    for pdt in all_pool_dates:
                        pf = get_stock_features(stock_code, pdt)
                        if not pf.empty:
                            pr = pf.iloc[0]
                            valid_dates.append(pdt)
                            for f in S1_FEATURES:
                                try:
                                    trend_data[f].append(float(pr[f]) if f in pr.index else np.nan)
                                except (ValueError, TypeError):
                                    trend_data[f].append(np.nan)

                    if valid_dates:
                        n_feats_t = len(S1_FEATURES)
                        fig_t, axes_t = plt.subplots(
                            nrows=2, ncols=3, figsize=(14, 7),
                            sharex=True,
                        )
                        axes_t = axes_t.flatten()

                        x_pos = range(len(valid_dates))
                        sel_idx = valid_dates.index(selected_pool_date) if selected_pool_date in valid_dates else -1

                        for idx, feat_name in enumerate(S1_FEATURES):
                            ax_t = axes_t[idx]
                            y_vals = trend_data[feat_name]
                            ax_t.plot(x_pos, y_vals, marker='o', markersize=4,
                                      color='#1976d2', linewidth=1.5)
                            # 红色竖线标注当前选中日期
                            if sel_idx >= 0:
                                ax_t.axvline(x=sel_idx, color='red',
                                             linestyle='--', linewidth=1.5, alpha=0.8)
                            ax_t.set_title(feat_name, fontproperties=_ZH_FP if _ZH_FP else None,
                                           fontsize=10)
                            ax_t.grid(True, alpha=0.3)
                            # X轴标签仅在最下行显示
                            if idx >= n_feats_t - 3:
                                ax_t.set_xticks(x_pos)
                                ax_t.set_xticklabels([d[-4:] for d in valid_dates],
                                                      rotation=45, fontsize=7)
                            else:
                                ax_t.set_xticks([])

                        if _ZH_FP:
                            fig_t.suptitle(f'{stock_code} S1 特征趋势 ({len(valid_dates)}次入选)',
                                           fontproperties=_ZH_FP, fontsize=12, y=1.02)
                        fig_t.tight_layout()
                        st.pyplot(fig_t)
                        plt.close(fig_t)
                    else:
                        st.warning("未能获取历史特征数据")
                else:
                    st.info("入选记录不足2次，无法绘制趋势图")

        # 选股后走势验证
        st.subheader(f"📈 {selected_pool_date} 选股后验证")
        after_data = get_stock_daily(stock_code, start_date=selected_pool_date)
        if not after_data.empty and len(after_data) > 1:
            after_data = after_data.head(16)
            start_price = float(after_data.iloc[0]['open_price'])
            after_data = after_data.copy()
            after_data['cum_return'] = after_data['close_price'].astype(float) / start_price - 1

            fig_post, ax_post = plt.subplots(figsize=(10, 4))
            ax_post.plot(after_data['trade_date'], after_data['cum_return'],
                           marker='o', markersize=4, color='#1976d2', linewidth=1.5)
            ax_post.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax_post.axhline(y=0.08, color='#26a69a', linestyle='--',
                              alpha=0.6, label='止盈 8%')
            ax_post.axhline(y=-0.15, color='#ef5350', linestyle='--',
                              alpha=0.6, label='止损 -15%')
            if _ZH_FP:
                ax_post.set_title(f'{selected_pool_date} 选股后走势', fontproperties=_ZH_FP)
                ax_post.set_xlabel('日期', fontproperties=_ZH_FP)
                ax_post.set_ylabel('累计收益', fontproperties=_ZH_FP)
            ax_post.legend(prop=_ZH_FP if _ZH_FP else None, fontsize=9)
            ax_post.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            fig_post.tight_layout()
            st.pyplot(fig_post)
            plt.close(fig_post)

            max_gain = after_data['cum_return'].max()
            final_ret = after_data['cum_return'].iloc[-1]
            vm1, vm2 = st.columns(2)
            vm1.metric("最大涨幅", f"{max_gain:.2%}")
            vm2.metric(f"{len(after_data)-1}日后收益", f"{final_ret:.2%}")

        # 完整入选记录时间线
        st.subheader("📅 全部入选记录")
        with st.expander(f"查看全部 {len(stock_pool)} 次入选记录"):
            st.dataframe(stock_pool, use_container_width=True, hide_index=True)

else:
    empty_state(
        "该股票未在选股池中出现",
        icon="🔍",
        subtext="可尝试其他股票或检查选股池日期范围"
    )
