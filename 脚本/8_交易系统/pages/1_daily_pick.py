"""
页面1：每日选股 — 交互式表格 + 左右分栏详情面板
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

from config import POOL_NEW_CSV, POOL_OLD_CSV, S1_FEATURES, S2_FEATURES, S1_THRESHOLD
from db import (
    get_latest_trade_date, get_features_for_date,
    get_stock_info, get_stock_daily, get_stock_features,
    get_s1_feature_stats,
)
from model import score_stocks
from utils.kline import prepare_kline_data, plot_kline, _ZH_FP
from utils.theme import apply_theme, page_header, section_header, empty_state, spacer, divider

st.set_page_config(page_title="每日选股", layout="wide")
apply_theme()
page_header("每日选股", "📍 首页 / 每日选股", "📋")

# 检查是否有从其他页面传来的参数
if 'nav_code' in st.query_params:
    incoming_code = st.query_params['nav_code']
    if incoming_code and incoming_code != st.session_state.get('selected_code'):
        st.session_state.selected_code = incoming_code

# ── session_state 初始化 ──
if 'selected_code' not in st.session_state:
    st.session_state.selected_code = None
if 'selected_date' not in st.session_state:
    st.session_state.selected_date = None

# ============================================================
#  侧边栏：选股参数
# ============================================================
st.sidebar.header("⚙ 选股参数")
model_version = st.sidebar.selectbox(
    "模型版本", ["新模型(11特征)", "旧模型(12特征)"], index=0,
)
use_realtime = st.sidebar.checkbox(
    "实时打分（慢）", value=False,
    help="从数据库加载特征实时计算，否则读取已有CSV",
)

new_model = model_version.startswith("新")
csv_path = POOL_NEW_CSV if new_model else POOL_OLD_CSV

st.sidebar.markdown("---")
show_names = st.sidebar.checkbox("显示股票名称", value=True)
show_radar = st.sidebar.checkbox("详情面板显示雷达图", value=True)
compare_models = st.sidebar.checkbox("🔄 新旧模型对比模式", value=False,
                                     help="同时加载新旧模型选股池，对比差异")


# ============================================================
#  加载选股池数据
# ============================================================
@st.cache_data(ttl=300)
def load_pool_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, dtype={'stock_code': str, 'trade_date': str})


pool_df = load_pool_csv(csv_path)

if pool_df.empty:
    st.error(f"选股池文件不存在: {csv_path}")
    st.stop()

dates = sorted(pool_df['trade_date'].unique())
min_d = pd.to_datetime(dates[0], format='%Y%m%d')
max_d = pd.to_datetime(dates[-1], format='%Y%m%d')

picked = st.date_input(
    "选择日期", value=max_d, min_value=min_d, max_value=max_d,
)
date_str = picked.strftime('%Y%m%d')

# 找最近的交易日（避免选到周末/节假日）
if date_str in dates:
    selected_date = date_str
else:
    earlier = [d for d in dates if d <= date_str]
    selected_date = earlier[-1] if earlier else dates[0]
    if selected_date != date_str:
        st.caption(f"📌 {date_str} 非交易日，已自动跳转到最近的交易日 {selected_date}")

day_pool = pool_df[pool_df['trade_date'] == selected_date].sort_values('rank').reset_index(drop=True)


# ============================================================
#  实时打分模式
# ============================================================
if use_realtime:
    latest_date = get_latest_trade_date()
    rt_date = st.date_input(
        "打分日期",
        value=pd.to_datetime(latest_date, format='%Y%m%d'),
    )
    rt_str = rt_date.strftime('%Y%m%d')

    col_run, col_save = st.columns([3, 1])
    with col_run:
        run_btn = st.button("🚀 运行选股", type="primary")
    with col_save:
        save_btn = st.button("💾 追加到CSV", disabled=True)

    if run_btn:
        with st.spinner(f"正在加载 {rt_str} 的特征数据..."):
            feat_df = get_features_for_date(rt_str)

        if feat_df.empty:
            st.error(f"{rt_str} 没有特征数据，请确认日期正确")
        else:
            st.info(f"加载 {len(feat_df)} 只股票的特征数据")
            progress_bar = st.progress(0, text="正在打分...")
            progress_bar.progress(30, text="阶段1: 低点分类中...")

            result = score_stocks(feat_df, new_model=new_model)
            progress_bar.progress(100, text="完成！")

            if result.empty:
                st.warning("没有通过 s1 阈值的股票")
                day_pool = pd.DataFrame()
            else:
                st.success(f"选出 {len(result)} 只股票")
                day_pool = result.reset_index(drop=True)
                # 启用保存按钮（通过 rerun 触发）
                st.session_state._rt_result = result

    if '_rt_result' in st.session_state and not st.session_state._rt_result.empty:
        save_btn = st.button("💾 追加到CSV", key="rt_save_enabled")

    st.stop()


# ============================================================
#  主布局：左侧选股池列表 + 右侧详情面板
# ============================================================

# 准备展示用 DataFrame
display_pool = day_pool.copy()
if show_names:
    names_list = []
    for code in display_pool['stock_code'].values:
        info = get_stock_info(str(code))
        name = info.iloc[0]['stock_name'] if not info.empty else ''
        names_list.append(name)
    display_pool['name'] = names_list

# 颜色标记辅助函数（返回纯文本，避免 dataframe 中 markdown 无法渲染）
def _rank_text(val):
    """排名前5加前缀标记"""
    if val <= 5:
        return f"🏆 #{int(val)}"
    return f"#{int(val)}"


def _s1_text(val):
    """s1 概率纯文本格式化"""
    return f"{val:.4f}"


def _plot_radar(code, pick_date, feat_row, day_pool):
    """
    绘制特征雷达图：个股 vs 全市场基准（Z-score 归一化）
    中心(0.5)=历史均值，外缘(1.0)=均值+3σ，内缘(0.0)=均值-3σ
    """
    labels = S1_FEATURES
    n_feats = len(labels)

    # 个股特征值
    try:
        values = [float(feat_row[f]) if f in feat_row.index else 0 for f in labels]
    except (ValueError, TypeError):
        values = [0] * n_feats

    # 全市场统计基准
    stats = get_s1_feature_stats()
    if stats is None:
        st.warning("无法加载特征统计基准")
        return

    def _z_to_01(v, mean, std):
        """Z-score → [0,1]，截断到 ±3σ"""
        z = (v - mean) / std
        return max(0.0, min(1.0, (z + 3) / 6))

    norm_values = [_z_to_01(v, stats[f]['mean'], stats[f]['std'])
                   for f, v in zip(labels, values)]
    norm_avg = [0.5] * n_feats  # Z=0 映射到 0.5

    # 闭合多边形
    norm_values_closed = list(norm_values) + [norm_values[0]]
    norm_avg_closed = list(norm_avg) + [norm_avg[0]]
    angles = [a / n_feats * 2 * np.pi for a in range(n_feats)] + [0]

    fig_r, ax_r = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    ax_r.fill(angles, norm_values_closed, color='#1976d2', alpha=0.25, label=code)
    ax_r.plot(angles, norm_values_closed, color='#1976d2', linewidth=2, label=code)
    ax_r.plot(angles, norm_avg_closed, color='#999999', linewidth=1.5,
              linestyle='--', label='市场均值')
    ax_r.fill(angles, norm_avg_closed, color='#999999', alpha=0.08)

    # 标注 ±1σ, ±2σ, ±3σ 参考圈
    for z, ls, lw, alpha in [(1, ':', 0.5, 0.3), (2, ':', 0.5, 0.15), (3, ':', 0.5, 0.08)]:
        r = (z + 3) / 6
        ax_r.fill(angles, [r] * len(angles), color='#cccccc', alpha=alpha)
        ax_r.plot(angles, [r] * len(angles), color='#cccccc', linestyle=ls, linewidth=lw)

    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(labels, fontsize=8)
    ax_r.set_ylim(0, 1.1)
    ax_r.set_yticks([(1 + 3) / 6, (2 + 3) / 6, 0.5, 0.5 - 1/6, 0.5 - 2/6])
    ax_r.set_yticklabels(['+2σ', '+1σ', '均值', '-1σ', '-2σ'], fontsize=6)

    if _ZH_FP:
        ax_r.set_title('S1 特征偏离度（Z-score）', fontproperties=_ZH_FP, fontsize=12, pad=15)
    else:
        ax_r.set_title('S1 Feature Deviation (Z-score)', fontsize=12, pad=15)

    ax_r.legend(loc='upper right', bbox_to_anchor=(1.15, 1.1), fontsize=8)

    fig_r.tight_layout()
    st.pyplot(fig_r)
    plt.close(fig_r)


col_pool, col_detail = st.columns([1, 1.2])

# ==================== 左侧：选股池列表 ====================
with col_pool:
    section_header(f"选股池 — {selected_date} ({model_version})", "📋")

    spacer(8)
    # 统计信息卡（紧凑）
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("数量", len(day_pool))
    sc2.metric("平均 s1", f"{day_pool['s1_prob'].mean():.4f}")
    sc3.metric("平均 s2", f"{day_pool['s2_pred'].mean():.4f}")

    divider()

    if display_pool.empty:
        st.warning("该日期无选股数据")
    else:
        # 构建展示列（纯文本，避免 dataframe 中 markdown 语法无法渲染）
        pool_display = display_pool.copy()
        pool_display['排名'] = pool_display['rank'].apply(_rank_text)
        pool_display['s1_prob'] = pool_display['s1_prob'].apply(_s1_text)
        pool_display['s2_pred'] = pool_display['s2_pred'].apply(_s1_text)

        show_cols = ['排名', 'stock_code', 'name', 's1_prob', 's2_pred']
        if not show_names:
            show_cols = ['排名', 'stock_code', 's1_prob', 's2_pred']

        rename_map = {
            '排名': '排名', 'stock_code': '代码', 'name': '名称',
            's1_prob': 's1_prob', 's2_pred': 's2_pred',
        }

        event = st.dataframe(
            pool_display[show_cols].rename(columns=rename_map),
            use_container_width=True,
            hide_index=True,
            height=len(display_pool) * 38 + 38,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "排名": st.column_config.TextColumn("排名", width="small"),
                "代码": st.column_config.TextColumn("代码", width="small"),
                "名称": st.column_config.TextColumn("名称", width="small"),
                "s1_prob": st.column_config.TextColumn("s1_prob", width="medium"),
                "s2_pred": st.column_config.TextColumn("s2_pred", width="medium"),
            },
            key="pool_table",
        )

        # 检测行选中 → 更新右侧详情
        if event and event["selection"]["rows"]:
            row_idx = event["selection"]["rows"][0]
            if row_idx < len(day_pool):
                st.session_state.selected_code = str(day_pool.iloc[row_idx]['stock_code'])
                st.session_state.selected_date = selected_date


# ==================== 右侧：详情面板 ====================
with col_detail:
    code = st.session_state.get('selected_code')
    pick_date = st.session_state.get('selected_date') or selected_date

    if not code or (not day_pool.empty and code not in day_pool['stock_code'].values):
        # 未选中或代码不在当前池中 → 显示默认提示
        empty_state(
            "在左侧表格中点击一行，查看该股票的详细分析",
            icon="👈",
            subtext="详情面板包含：股票基本信息 + 行情摘要 / K线图 / 特征值 / 雷达图 / 收益验证"
        )
    else:
        # 详情模式
        btn_col1, btn_col2 = st.columns([6, 1])
        with btn_col1:
            section_header(f"{code} 详情", "🔍")
        with btn_col2:
            if st.button("✖ 清除", key="btn_clear_detail", use_container_width=True):
                st.session_state.selected_code = None
                st.rerun()

        spacer(8)
        # ---- 行情摘要卡片 ----
        daily = get_stock_daily(code)
        if not daily.empty:
            day_row = daily[daily['trade_date'] == pick_date]
            if not day_row.empty:
                r = day_row.iloc[0]
                hc1, hc2, hc3, hc4, hc5, hc6 = st.columns(6)
                hc1.metric("开盘", f"{float(r['open_price']):.2f}")
                hc2.metric("最高", f"{float(r['high_price']):.2f}")
                hc3.metric("最低", f"{float(r['low_price']):.2f}")
                hc4.metric("收盘", f"{float(r['close_price']):.2f}")
                hc5.metric("成交量", f"{float(r['volume']):,.0f}")
                chg = float(r.get('price_change_pct', 0))
                chg_color = "normal" if chg >= 0 else "inverse"
                hc6.metric("涨跌幅", f"{chg:.2f}%", delta=f"{chg:+.2f}%", delta_color=chg_color)

        # ---- 基本信息 ----
        info = get_stock_info(code)
        if not info.empty:
            r = info.iloc[0]
            ic1, ic2, ic3 = st.columns(3)
            ic1.metric("股票名称", r.get('stock_name', ''))
            ic2.metric("行业", r.get('industry', ''))
            ic3.metric("上市日期", r.get('list_date', ''))

        # ---- 该股票在池中的评分 ----
        if not day_pool.empty and code in day_pool['stock_code'].values:
            pool_row = day_pool[day_pool['stock_code'] == code].iloc[0]
            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("s1_prob (低点概率)", f"{pool_row['s1_prob']:.4f}")
            pc2.metric("s2_pred (反弹预测)", f"{pool_row['s2_pred']:.4f}")
            pc3.metric("排名", f"#{int(pool_row['rank'])}")

        divider()

        # ---- K线图 ----
        section_header("K线走势", "📈")
        if not daily.empty:
            pick_idx_list = daily[daily['trade_date'] == pick_date].index.tolist()
            if pick_idx_list:
                end_pos = pick_idx_list[0]
                start_pos = max(0, end_pos - 59)
                kline_slice = daily.iloc[start_pos:end_pos + 1]
            else:
                kline_slice = daily.tail(60)

            kline_data = prepare_kline_data(kline_slice)
            stock_name = info.iloc[0].get('stock_name', code) if not info.empty else code
            fig = plot_kline(
                kline_data,
                title=f"{stock_name} ({code})  选股日前60日K线",
                mark_dates=[pick_date],
                mav=(5, 10, 20),
            )
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("没有日线数据")

        # ---- 特征值 + 雷达图 ----
        feat = get_stock_features(code, pick_date)
        if not feat.empty:
            feat_row = feat.iloc[0]

            feat_col_left, feat_col_right = st.columns(2)

            with feat_col_left:
                section_header("当日特征值", "📊")
                st.markdown("**S1 特征（低点分类）**")
                for f in S1_FEATURES:
                    if f in feat_row.index:
                        st.markdown(f"- `{f}`: **{feat_row[f]}**")

                st.markdown("**S2 特征（反弹预测）**")
                for f in S2_FEATURES:
                    if f in feat_row.index:
                        st.markdown(f"- `{f}`: **{feat_row[f]}**")

            with feat_col_right:
                if show_radar:
                    section_header("特征雷达图", "🎯")
                    _plot_radar(code, pick_date, feat_row, day_pool)
        else:
            st.warning(f"没有 {pick_date} 的特征数据")

        # ---- 选股后验证走势 ----
        if not daily.empty:
            after = daily[daily['trade_date'] > pick_date]
            if len(after) >= 3:
                section_header(f"选股后验证（{pick_date} 之后）", "📈")
                after = after.head(16)
                start_price = float(daily[daily['trade_date'] == pick_date].iloc[0]['open_price'])
                after = after.copy()
                after['cum_return'] = after['close_price'].astype(float) / start_price - 1

                fig2, ax = plt.subplots(figsize=(10, 4))
                ax.plot(after['trade_date'], after['cum_return'],
                        marker='o', color='#1976d2', linewidth=1.5, markersize=4)
                ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
                ax.axhline(y=0.08, color='#26a69a', linestyle='--',
                           alpha=0.6, label='止盈 8%')
                ax.axhline(y=-0.15, color='#ef5350', linestyle='--',
                           alpha=0.6, label='止损 -15%')
                if _ZH_FP:
                    ax.set_title(f'{pick_date} 选股后走势验证', fontproperties=_ZH_FP)
                    ax.set_xlabel('日期', fontproperties=_ZH_FP)
                    ax.set_ylabel('累计收益', fontproperties=_ZH_FP)
                else:
                    ax.set_title(f'{pick_date} Post-Selection Validation')
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Cumulative Return')
                ax.legend(prop=_ZH_FP if _ZH_FP else None, fontsize=9)
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                fig2.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)

                max_gain = after['cum_return'].max()
                final_ret = after['cum_return'].iloc[-1]
                vc1, vc2 = st.columns(2)
                vc1.metric("最大涨幅", f"{max_gain:.2%}")
                vc2.metric(f"{len(after)}日后收益", f"{final_ret:.2%}")


# ============================================================
#  新旧模型对比视图（P1-8）
# ============================================================
if compare_models:
    divider()
    section_header("新旧模型对比分析", "🔄")

    # 加载另一模型的数据
    other_csv = POOL_OLD_CSV if new_model else POOL_NEW_CSV
    other_pool_df = load_pool_csv(other_csv)

    if not other_pool_df.empty:
        other_day_pool = other_pool_df[
            other_pool_df['trade_date'] == selected_date
        ].sort_values('rank').reset_index(drop=True)

        if not other_day_pool.empty and not day_pool.empty:
            # ---- 对比统计卡片 ----
            spacer(8)
            new_codes = set(day_pool['stock_code'].astype(str))
            old_codes = set(other_day_pool['stock_code'].astype(str))

            both = new_codes & old_codes
            only_new = new_codes - old_codes
            only_old = old_codes - new_codes

            overlap_rate = len(both) / max(len(new_codes), 1) * 100

            cc1, cc2, cc3, cc4, cc5 = st.columns(5)
            cc1.metric("新模型选股数", len(day_pool))
            cc2.metric("旧模型选股数", len(other_day_pool))
            cc3.metric("重叠股票", f"{len(both)} 只",
                       delta=f"重叠率 {overlap_rate:.1f}%")
            cc4.metric("仅新模型", f"{len(only_new)} 只")
            cc5.metric("仅旧模型", f"{len(only_old)} 只")

            # ---- 对比表格 ----
            comp_col1, comp_col2 = st.columns([1.2, 1])

            with comp_col1:
                st.markdown("**并排对比表**")

                # 构建对比 DataFrame
                max_len = max(len(day_pool), len(other_day_pool))
                comp_rows = []

                for i in range(max_len):
                    row = {'排名': i + 1}
                    if i < len(day_pool):
                        nr = day_pool.iloc[i]
                        row['新模型_代码'] = str(nr['stock_code'])
                        row['新模型_s1'] = f"{nr['s1_prob']:.4f}"
                        row['新模型_s2'] = f"{nr['s2_pred']:.4f}"
                        code_new = str(nr['stock_code'])
                    else:
                        row['新模型_代码'] = '-'
                        row['新模型_s1'] = '-'
                        row['新模型_s2'] = '-'
                        code_new = None

                    if i < len(other_day_pool):
                        orow = other_day_pool.iloc[i]
                        row['旧模型_代码'] = str(orow['stock_code'])
                        row['旧模型_s1'] = f"{orow['s1_prob']:.4f}"
                        row['旧模型_s2'] = f"{orow['s2_pred']:.4f}"
                        code_old = str(orow['stock_code'])
                    else:
                        row['旧模型_代码'] = '-'
                        row['旧模型_s1'] = '-'
                        row['旧模型_s2'] = '-'
                        code_old = None

                    # 差异标记（纯文本/emoji，避免 dataframe 中 markdown 无法渲染）
                    if code_new and code_old:
                        if code_new == code_old:
                            row['差异'] = "✅ 一致"
                        else:
                            row['差异'] = "⚠️ 不同"
                    elif code_new and not code_old:
                        row['差异'] = "🔵 仅新"
                    elif code_old and not code_new:
                        row['差异'] = "🔴 仅旧"
                    else:
                        row['差异'] = '-'

                    comp_rows.append(row)

                comp_df = pd.DataFrame(comp_rows)
                st.dataframe(
                    comp_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "排名": st.column_config.TextColumn("排名", width="small"),
                        "新模型_代码": st.column_config.TextColumn("新模型_代码", width="small"),
                        "新模型_s1": st.column_config.TextColumn("新模型_s1", width="medium"),
                        "新模型_s2": st.column_config.TextColumn("新模型_s2", width="medium"),
                        "旧模型_代码": st.column_config.TextColumn("旧模型_代码", width="small"),
                        "旧模型_s1": st.column_config.TextColumn("旧模型_s1", width="medium"),
                        "旧模型_s2": st.column_config.TextColumn("旧模型_s2", width="medium"),
                        "差异": st.column_config.TextColumn("差异", width="small"),
                    },
                )

            with comp_col2:
                st.markdown("**排名差异分析**")

                # 计算同时出现在两个模型中的股票的排名差异
                rank_diff_data = []
                for code in both:
                    new_rank = int(day_pool[day_pool['stock_code'].astype(str) == code]['rank'].iloc[0])
                    old_rank = int(other_day_pool[other_day_pool['stock_code'].astype(str) == code]['rank'].iloc[0])
                    rank_diff_data.append({
                        '代码': code,
                        '新排名': new_rank,
                        '旧排名': old_rank,
                        '排名差': old_rank - new_rank,  # 正值=新模型排更高
                    })

                if rank_diff_data:
                    rank_diff_df = pd.DataFrame(rank_diff_data).sort_values('排名差')
                    avg_diff = rank_diff_df['排名差'].mean()

                    st.caption(f"平均排名差异: **{avg_diff:+.1f}** "
                               f"({'新模型整体排名更高' if avg_diff > 0 else '旧模型整体排名更高' if avg_diff < 0 else '两模型排名接近'})")

                    # 排名差异分布图
                    fig_comp, ax_comp = plt.subplots(figsize=(6, 3))
                    diff_vals = rank_diff_df['排名差'].values
                    colors_comp = ['#26a69a' if d > 0 else '#ef5350' if d < 0 else '#999999' for d in diff_vals]
                    ax_comp.barh(range(len(diff_vals)), diff_vals, color=colors_comp, alpha=0.7)
                    ax_comp.axvline(x=0, color='gray', linewidth=0.8)
                    ax_comp.axvline(x=avg_diff, color='#ff9800', linestyle='--',
                                    linewidth=1.5, label=f'均值 {avg_diff:+.1f}')
                    ax_comp.set_yticks(range(len(diff_vals)))
                    ax_comp.set_yticklabels(rank_diff_df['代码'].values, fontsize=8)
                    if _ZH_FP:
                        ax_comp.set_title('排名差异（正值=新模型更靠前）', fontproperties=_ZH_FP, fontsize=10)
                        ax_comp.set_xlabel('排名差', fontproperties=_ZH_FP)
                    else:
                        ax_comp.set_title('Rank Difference (+ = New Model Ranks Higher)')
                        ax_comp.set_xlabel('Rank Difference')
                    ax_comp.legend(fontsize=8)
                    ax_comp.grid(True, alpha=0.3, axis='x')
                    fig_comp.tight_layout()
                    st.pyplot(fig_comp)
                    plt.close(fig_comp)

                # 仅在新/旧模型的股票列表
                if only_new:
                    with st.expander(f"仅新模型入选 ({len(only_new)}只)"):
                        new_only_list = [[c] for c in sorted(only_new)]
                        st.dataframe(pd.DataFrame(new_only_list, columns=['代码']),
                                     use_container_width=True, hide_index=True)
                if only_old:
                    with st.expander(f"仅旧模型入选 ({len(only_old)}只)"):
                        old_only_list = [[c] for c in sorted(only_old)]
                        st.dataframe(pd.DataFrame(old_only_list, columns=['代码']),
                                     use_container_width=True, hide_index=True)
        else:
            st.warning(f"旧模型在 {selected_date} 无选股数据")
    else:
        st.warning(f"对比模型文件不存在: {other_csv}")


# ============================================================
#  底部工具栏
# ============================================================
divider()

tcol1, tcol2, tcol3 = st.columns(3)

with tcol1:
    if not day_pool.empty and st.button("📥 导出当日选股池 CSV"):
        export_df = day_pool.copy()
        if show_names:
            enames = []
            for c in export_df['stock_code'].values:
                ei = get_stock_info(str(c))
                enames.append(ei.iloc[0]['stock_name'] if not ei.empty else '')
            export_df['stock_name'] = enames
        csv_content = export_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="下载 CSV",
            data=csv_content,
            file_name=f"pool_{selected_date}.csv",
            mime="text/csv",
        )
        st.success(f"已准备 {len(export_df)} 条记录")

with tcol2:
    st.caption(f"共 {len(dates)} 个交易日可选 | 当前模型: {model_version}")

with tcol3:
    st.caption(f"s1 阈值: >= {S1_THRESHOLD} | Top {len(day_pool)} 只")
