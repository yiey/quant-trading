"""
页面3：历史选股记录 — 增强版（统计概览 / 入选效果 / 交叉分析）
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

from config import POOL_NEW_CSV, POOL_OLD_CSV
from db import get_stock_info, get_stock_daily
from utils.kline import _ZH_FP
from utils.theme import apply_theme, page_header, section_header, divider, spacer

st.set_page_config(page_title="历史选股", layout="wide")
apply_theme()

page_header("历史选股记录", "📍 首页 / 历史记录", "📜")

# 接收来自个股详情页的参数
if 'nav_code' in st.query_params:
    nav_code_param = st.query_params['nav_code']
    if nav_code_param:
        st.info(f"🔗 来自个股详情页的跳转: {nav_code_param}")
        # 自动切换到按股票视图并预填搜索框（通过 session_state）
        st.session_state._nav_search = nav_code_param


# ============================================================
#  数据加载
# ============================================================
@st.cache_data(ttl=600)
def load_pool(csv_path):
    return pd.read_csv(csv_path, dtype={'stock_code': str, 'trade_date': str})


st.sidebar.header("⚙ 筛选条件")
model_version = st.sidebar.selectbox(
    "模型版本", ["新模型(11特征)", "旧模型(12特征)"], index=0,
)
new_model = model_version.startswith("新")
csv_path = POOL_NEW_CSV if new_model else POOL_OLD_CSV

if not os.path.exists(csv_path):
    st.error(f"CSV文件不存在: {csv_path}")
    st.stop()

pool_df = load_pool(csv_path)

# 全局统计（顶部固定显示）
all_dates = sorted(pool_df['trade_date'].unique())
all_codes = pool_df['stock_code'].nunique()
total_records = len(pool_df)

section_header("选股池总览", "📊")
spacer(8)
gc1, gc2, gc3, gc4, gc5 = st.columns(5)
gc1.metric("覆盖交易日", len(all_dates))
gc2.metric("涉及股票", all_codes)
gc3.metric("总选股记录", f"{total_records:,}")
gc4.metric("日均选股", f"{total_records / len(all_dates):.1f}只")
gc5.metric("数据范围", f"{all_dates[0]} ~ {all_dates[-1]}")

divider()

# 查看方式切换
view_mode = st.radio("查看方式", ["按日期", "按股票", "交叉分析"], horizontal=True)


# ============================================================
#  视图1：按日期
# ============================================================
if view_mode == "按日期":
    selected_date = st.selectbox("选择日期", sorted(all_dates, reverse=True))
    day_pool = pool_df[pool_df['trade_date'] == selected_date].sort_values('rank').reset_index(drop=True)

    spacer(6)
    dc1, dc2, dc3 = st.columns(3)
    dc1.metric(f"{selected_date} 选股数", len(day_pool))
    dc2.metric("平均 s1_prob", f"{day_pool['s1_prob'].mean():.4f}")
    dc3.metric("平均 s2_pred", f"{day_pool['s2_pred'].mean():.4f}")

    # 加载名称
    show_names = st.checkbox("显示股票名称", value=True)
    if show_names:
        names_list = []
        for code in day_pool['stock_code'].values:
            info = get_stock_info(str(code))
            name = info.iloc[0]['stock_name'] if not info.empty else ''
            names_list.append(name)
        day_pool_display = day_pool.copy()
        day_pool_display['name'] = names_list
    else:
        day_pool_display = day_pool.copy()

    # 表格展示
    display_cols = ['rank', 'stock_code', 's1_prob', 's2_pred']
    if show_names:
        display_cols = ['rank', 'stock_code', 'name', 's1_prob', 's2_pred']

    st.dataframe(day_pool_display[display_cols], use_container_width=True, hide_index=True)

    # 当日行业分布
    section_header(f"{selected_date} 行业分布", "🏢")
    if show_names:
        industries = []
        for code in day_pool['stock_code'].values[:30]:
            info = get_stock_info(str(code))
            if not info.empty:
                industries.append(info.iloc[0].get('industry', '未知'))
        if industries:
            ind_counts = pd.Series(industries).value_counts()
            fig_ind, ax_ind = plt.subplots(figsize=(6, 4))
            colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(ind_counts)))
            wedges, texts, autotexts = ax_ind.pie(
                ind_counts.values, labels=ind_counts.index,
                autopct='%1.1f%%', colors=colors,
                pctdistance=0.75, labeldistance=1.1,
            )
            for t in autotexts:
                t.set_fontsize(8)
            if _ZH_FP:
                ax_ind.set_title(f'{selected_date} 行业分布', fontproperties=_ZH_FP, fontsize=11)
            fig_ind.tight_layout()
            st.pyplot(fig_ind)
            plt.close(fig_ind)

    # ---- P1-12: 日历热力图 + 质量趋势 ----
    section_header("选股质量热力图", "📅")

    # 计算每日池质量指标
    daily_quality = (
        pool_df.groupby('trade_date')
        .agg(pool_size=('stock_code', 'count'),
             avg_s1=('s1_prob', 'mean'),
             avg_s2=('s2_pred', 'mean'),
             min_rank=('rank', 'min'),
             max_rank=('rank', 'max'))
        .reset_index()
        .sort_values('trade_date')
    )

    hcol1, hcol2 = st.columns([1.5, 1])

    with hcol1:
        # 热力图条形：日期 vs 平均s2（颜色编码质量）
        fig_heat, ax_heat = plt.subplots(figsize=(14, 4))

        x_pos = range(len(daily_quality))
        # 颜色映射：s2越高越绿(好)，越低越红(差)
        s2_vals = daily_quality['avg_s2'].values
        s2_norm = (s2_vals - s2_vals.min()) / (s2_vals.max() - s2_vals.min() + 1e-9)

        colors_heat = []
        for sv, sn in zip(s2_vals, s2_norm):
            if sv > 0:
                colors_heat.append((0.15, 0.6 + sn * 0.35, 0.4, 0.85))  # 绿色系
            else:
                colors_heat.append((0.9, 0.3 + (1 - sn) * 0.3, 0.3, 0.85))  # 红色系

        bars_h = ax_heat.bar(x_pos, daily_quality['pool_size'],
                             color=colors_heat, width=0.8, edgecolor='none')

        ax_heat.axhline(y=daily_quality['pool_size'].mean(), color='#ff9800',
                        linestyle='--', linewidth=1,
                        label=f'均选股 {daily_quality["pool_size"].mean():.0f}只')

        # X轴标签：每隔N天显示一个日期
        n_dates = len(daily_quality)
        tick_step = max(1, n_dates // 15)
        tick_positions = list(range(0, n_dates, tick_step))
        if (n_dates - 1) not in tick_positions:
            tick_positions.append(n_dates - 1)
        ax_heat.set_xticks(tick_positions)
        ax_heat.set_xticklabels(
            [daily_quality.iloc[i]['trade_date'][4:] for i in tick_positions],
            rotation=45, fontsize=7,
        )
        if _ZH_FP:
            ax_heat.set_title('选股池质量热力图（颜色=平均s2预测，高度=选股数）',
                               fontproperties=_ZH_FP, fontsize=11)
            ax_heat.set_xlabel('日期', fontproperties=_ZH_FP)
            ax_heat.set_ylabel('当日选股数', fontproperties=_ZH_FP)
        else:
            ax_heat.set_title('Pool Quality Heatmap (Color=s2, Height=Count)')
            ax_heat.set_xlabel('Date')
            ax_heat.set_ylabel('Pool Size')
        ax_heat.legend(fontsize=8)
        ax_heat.grid(True, alpha=0.2, axis='y')
        fig_heat.tight_layout()
        st.pyplot(fig_heat)
        plt.close(fig_heat)

    with hcol2:
        # 质量统计摘要
        best_day = daily_quality.loc[daily_quality['avg_s2'].idxmax()]
        worst_day = daily_quality.loc[daily_quality['avg_s2'].idxmin()]

        st.metric("最佳选股日", f"{best_day['trade_date']}",
                  delta=f"s2={best_day['avg_s2']:.4f}")
        st.metric("最差选股日", f"{worst_day['trade_date']}",
                  delta=f"s2={worst_day['avg_s2']:.4f}")

        # s2 均值走势 mini 图
        fig_mini, ax_mini = plt.subplots(figsize=(5, 2.5))
        ax_mini.plot(range(len(daily_quality)), daily_quality['avg_s2'],
                     color='#1976d2', linewidth=1.2, marker='', markersize=2)
        ax_mini.fill_between(range(len(daily_quality)), daily_quality['avg_s2'],
                              alpha=0.15, color='#1976d2')
        ax_mini.axhline(y=daily_quality['avg_s2'].mean(), color='#ff9800',
                        linestyle='--', linewidth=1, label=f'均值 {daily_quality["avg_s2"].mean():.4f}')
        ax_mini.set_xticks([])
        if _ZH_FP:
            ax_mini.set_title('s2预测趋势', fontproperties=_ZH_FP, fontsize=9)
        ax_mini.legend(fontsize=7)
        ax_mini.grid(True, alpha=0.2)
        fig_mini.tight_layout()
        st.pyplot(fig_mini)
        plt.close(fig_mini)


# ============================================================
#  视图2：按股票
# ============================================================
elif view_mode == "按股票":
    all_codes_sorted = sorted(pool_df['stock_code'].unique())
    default_search = st.session_state.get('_nav_search', '')
    search = st.text_input("输入股票代码搜索", value=default_search)
    if default_search:
        st.session_state._nav_search = ''  # 清除一次性参数
    if search:
        filtered_codes = [c for c in all_codes_sorted if search in c]
    else:
        filtered_codes = all_codes_sorted[:100]

    selected_code = st.selectbox("选择股票", filtered_codes)

    if selected_code:
        stock_records = pool_df[
            pool_df['stock_code'] == selected_code
        ].sort_values('trade_date', ascending=False).reset_index(drop=True)

        # 基本信息
        info = get_stock_info(selected_code)
        if not info.empty:
            row = info.iloc[0]
            spacer(6)
            ic1, ic2, ic3 = st.columns(3)
            ic1.metric("股票名称", row.get('stock_name', ''))
            ic2.metric("行业", row.get('industry', ''))
            ic3.metric("地区", row.get('region', ''))

        # 核心统计
        spacer(6)
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("入选次数", len(stock_records))
        sc2.metric("平均排名", f"{stock_records['rank'].mean():.1f}")
        sc3.metric("平均 s2_pred", f"{stock_records['s2_pred'].mean():.4f}")
        best_rank = stock_records['rank'].min()
        sc4.metric("最佳排名", f"#{int(best_rank)}")

        # 入选效果汇总表
        section_header("入选效果汇总表", "📋")

        effect_rows = []
        for _, rec in stock_records.head(10).iterrows():
            d = rec['trade_date']
            rk = int(rec['rank'])
            s1 = rec['s1_prob']
            s2 = rec['s2_pred']

            daily = get_stock_daily(selected_code, start_date=str(d))
            ret_5 = ret_10 = ret_15 = max_gain = '-'

            if not daily.empty and len(daily) > 1:
                after = daily.head(16)
                sp = float(after.iloc[0]['open_price'])
                after_c = after.copy()
                after_c['cum_ret'] = after_c['close_price'].astype(float) / sp - 1
                if len(after_c) >= 6:
                    ret_5 = f"{after_c.iloc[5]['cum_ret']:.2%}"
                if len(after_c) >= 11:
                    ret_10 = f"{after_c.iloc[10]['cum_ret']:.2%}"
                if len(after_c) >= 16:
                    ret_15 = f"{after_c.iloc[15]['cum_ret']:.2%}"
                max_gain = f"{after_c['cum_ret'].max():.2%}"

            effect_rows.append({
                '入选日期': d, '排名': rk, 's1_prob': f"{s1:.4f}",
                's2_pred': f"{s2:.4f}", 'T+5收益': ret_5,
                'T+10收益': ret_10, 'T+15收益': ret_15, '最大涨幅': max_gain,
            })

        if effect_rows:
            eff_df = pd.DataFrame(effect_rows)
            st.dataframe(eff_df, use_container_width=True, hide_index=True)

        # 批量走势对比
        if st.checkbox("显示最近5次选股后走势对比"):
            recent_dates = stock_records['trade_date'].values[:5]
            n_plots = len(recent_dates)
            n_cols = min(n_plots, 3)
            n_rows = (n_plots + n_cols - 1) // n_cols

            fig_grid, axes_grid = plt.subplots(
                n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows),
                sharey=True,
            )
            axes_flat = axes_grid.flatten() if n_plots > 1 else [axes_grid]

            for i, d in enumerate(recent_dates):
                ax_g = axes_flat[i]
                daily_g = get_stock_daily(selected_code, start_date=str(d))
                if not daily_g.empty and len(daily_g) > 1:
                    after_g = daily_g.head(16)
                    sp_g = float(after_g.iloc[0]['open_price'])
                    after_g = after_g.copy()
                    after_g['cum_ret'] = after_g['close_price'].astype(float) / sp_g - 1

                    ax_g.plot(range(len(after_g)), after_g['cum_ret'],
                              marker='o', markersize=3, color='#1976d2', linewidth=1.2)
                    ax_g.axhline(y=0, color='gray', linestyle='--', alpha=0.4)
                    ax_g.axhline(y=0.08, color='#26a69a', linestyle='--',
                                 alpha=0.4, linewidth=0.8)
                    ax_g.axhline(y=-0.15, color='#ef5350', linestyle='--',
                                 alpha=0.4, linewidth=0.8)
                    mg = after_g['cum_ret'].max()
                    title_text = f'{d}\nmax={mg:.1%}'
                else:
                    title_text = f'{d}\n无数据'

                if _ZH_FP:
                    ax_g.set_title(title_text, fontproperties=_ZH_FP, fontsize=9)
                else:
                    ax_g.set_title(title_text, fontsize=9)
                ax_g.grid(True, alpha=0.3)
                ax_g.set_xticks([0, 5, 10, 15])
                ax_g.set_xticklabels(['D0', '+5', '+10', '+15'], fontsize=7)

            # 隐藏多余子图
            for j in range(i + 1, len(axes_flat)):
                axes_flat[j].set_visible(False)

            if _ZH_FP:
                fig_grid.suptitle(
                    f'{selected_code} 最近{n_plots}次选股后走势',
                    fontproperties=_ZH_FP, fontsize=12,
                )
            else:
                fig_grid.suptitle(
                    f'{selected_code} Recent {n_plots} Post-Selection Curves',
                    fontsize=12,
                )
            fig_grid.tight_layout()
            st.pyplot(fig_grid)
            plt.close(fig_grid)

        # 完整入选记录
        with st.expander("查看全部入选记录"):
            st.dataframe(stock_records, use_container_width=True, hide_index=True)


# ============================================================
#  视图3：交叉分析
# ============================================================
else:
    cross_tab1, cross_tab2, cross_tab3 = st.tabs([
        "高频入选榜", "高排名稳定性", "行业偏好",
    ])

    with cross_tab1:
        section_header("高频入选股票 TOP 20", "🏆")
        top_freq = (
            pool_df.groupby('stock_code')
            .agg(count=('trade_date', 'count'),
                 avg_rank=('rank', 'mean'),
                 avg_s2=('s2_pred', 'mean'),
                 best_rank=('rank', 'min'),
                 last_date=('trade_date', 'max'),
                 first_date=('trade_date', 'min'))
            .reset_index()
            .sort_values('count', ascending=False)
            .head(20)
            .copy()
        )

        freq_names = []
        for code in top_freq['stock_code'].values:
            fi = get_stock_info(str(code))
            fn = fi.iloc[0]['stock_name'] if not fi.empty else ''
            freq_names.append(fn)
        top_freq['name'] = freq_names

        freq_display = top_freq[
            ['stock_code', 'name', 'count', 'avg_rank', 'best_rank',
             'avg_s2', 'first_date', 'last_date']
        ]
        freq_display.columns = [
            '代码', '名称', '入选次数', '平均排名', '最佳排名',
            '平均s2', '首次入选', '最后入选',
        ]
        st.dataframe(freq_display, use_container_width=True, hide_index=True)

    with cross_tab2:
        section_header("高排名稳定性 TOP 20（排名标准差最小）", "🎯")
        stable_stocks = (
            pool_df.groupby('stock_code')
            .agg(count=('trade_date', 'count'),
                 avg_rank=('rank', 'mean'),
                 std_rank=('rank', 'std'),
                 avg_s2=('s2_pred', 'mean'))
            .reset_index()
        )
        # 至少入选5次才有统计意义
        stable_stocks = stable_stocks[stable_stocks['count'] >= 5].copy()
        stable_stocks = stable_stocks.sort_values('std_rank').head(20)

        stab_names = []
        for code in stable_stocks['stock_code'].values:
            si = get_stock_info(str(code))
            sn = si.iloc[0]['stock_name'] if not si.empty else ''
            stab_names.append(sn)
        stable_stocks['name'] = stab_names

        stab_display = stable_stocks[
            ['stock_code', 'name', 'count', 'avg_rank', 'std_rank', 'avg_s2']
        ]
        stab_display.columns = [
            '代码', '名称', '入选次数', '平均排名', '排名标准差', '平均s2',
        ]
        st.dataframe(stab_display, use_container_width=True, hide_index=True)

        st.caption("排名标准差越小 → 每次入选时排名越稳定靠前 → 模型对该标的判断一致性好")

    with cross_tab3:
        section_header("行业偏好分析", "🏢")

        # 计算每个行业的入选频率
        industry_data = []
        unique_cs = pool_df['stock_code'].unique()[:200]  # 取部分避免太慢
        code_industry_map = {}
        for c in unique_cs:
            ci = get_stock_info(str(c))
            if not ci.empty:
                code_industry_map[c] = ci.iloc[0].get('industry', '未知')

        pool_with_ind = pool_df.copy()
        pool_with_ind['industry'] = pool_with_ind['stock_code'].map(code_industry_map).fillna('未知')

        ind_stats = (
            pool_with_ind.groupby('industry')
            .agg(pool_count=('stock_code', 'count'),
                 unique_stocks=('stock_code', 'nunique'),
                 avg_s2=('s2_pred', 'mean'),
                 avg_rank=('rank', 'mean'))
            .reset_index()
            .sort_values('pool_count', ascending=False)
        )

        # 行业入选占比 vs 股票池占比
        ind_col1, ind_col2 = st.columns([1, 1])

        with ind_col1:
            st.dataframe(
                ind_stats[['industry', 'pool_count', 'unique_stocks', 'avg_s2', 'avg_rank']],
                use_container_width=True, hide_index=True,
            )

        with ind_col2:
            fig_pie, ax_pie = plt.subplots(figsize=(7, 5))
            pie_top = ind_stats.head(12)
            colors_pie = plt.cm.Set3(np.linspace(0, 1, len(pie_top)))
            ax_pie.pie(pie_top['pool_count'], labels=pie_top['industry'],
                        autopct='%1.1f%%', colors=colors_pie,
                        pctdistance=0.75, labeldistance=1.1)
            if _ZH_FP:
                ax_pie.set_title('行业入选占比 TOP12', fontproperties=_ZH_FP, fontsize=11)
            fig_pie.tight_layout()
            st.pyplot(fig_pie)
            plt.close(fig_pie)
