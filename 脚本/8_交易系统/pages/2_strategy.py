"""
页面2：自选交易策略 & 回测 — 增强版（回撤分析 / 指标完善 / 交易明细增强）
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
from db import query_df
from utils.advanced_backtest import run_advanced_backtest
from utils.kline import _ZH_FP
from utils.theme import apply_theme, page_header, section_header, spacer, divider

st.set_page_config(page_title="策略回测", layout="wide")
apply_theme()
page_header("自选交易策略", "📍 首页 / 策略回测", "📊")

# ── 预设策略模板 ──
PRESETS = {
    "自定义": {},
    "1. TP12% SL-15% Hold15 (最高收益 +71.4%)": {
        'tp_pct': 0.12, 'sl_pct': -0.15, 'max_hold': 15,
        'max_positions': 10, 'stop_mode': 'fixed', 'position_mode': 'fixed',
        'daily_pick': 10, 'batch_tp_tiers': None,
    },
    "2. 旧模型 TP10% SL-20% Hold20 (最高夏普 1.80)": {
        'tp_pct': 0.10, 'sl_pct': -0.20, 'max_hold': 20,
        'max_positions': 10, 'stop_mode': 'fixed', 'position_mode': 'fixed',
        'daily_pick': 10, 'batch_tp_tiers': None,
    },
    "3. TP12% 移动止损-10% Hold20 (+58.4%)": {
        'tp_pct': 0.12, 'sl_pct': None, 'max_hold': 20,
        'max_positions': 15, 'stop_mode': 'trailing', 'trailing_pct': 0.10,
        'position_mode': 'fixed', 'daily_pick': 6, 'batch_tp_tiers': None,
    },
    "4. TP8% 无止损 Hold15 (+57.1%)": {
        'tp_pct': 0.08, 'sl_pct': None, 'max_hold': 15,
        'max_positions': 10, 'stop_mode': 'fixed', 'position_mode': 'fixed',
        'daily_pick': 10, 'batch_tp_tiers': None,
    },
    "5. 分批止盈+动态仓位 (最高胜率 81.6%)": {
        'tp_pct': None, 'sl_pct': None, 'max_hold': 30,
        'max_positions': 'dynamic', 'stop_mode': 'fixed', 'position_mode': 'dynamic',
        'daily_pick': 6,
        'batch_tp_tiers': [(0.08, 0.08), (0.10, 0.10), (0.12, 0.12), (0.15, 0.15)],
        'batch_ma_exit': True, 'batch_timeout': 30,
    },
    "6. 动态仓位 TP12% SL-15% (最低回撤 -15.4%)": {
        'tp_pct': 0.12, 'sl_pct': -0.15, 'max_hold': 15,
        'max_positions': 'dynamic', 'stop_mode': 'fixed', 'position_mode': 'dynamic',
        'daily_pick': 6, 'batch_tp_tiers': None,
    },
}

# ============================================================
#  侧边栏：策略配置
# ============================================================
st.sidebar.header("⚙ 策略配置")
preset_name = st.sidebar.selectbox("预设策略", list(PRESETS.keys()), index=1)
preset = PRESETS[preset_name]

new_model = True
csv_path = POOL_NEW_CSV

with st.sidebar.expander("⚙ 高级设置", expanded=False):
    model_version = st.selectbox(
        "选股池版本", ["新模型(11特征)", "旧模型(12特征)"], index=0,
    )
    new_model = model_version.startswith("新")
    csv_path = POOL_NEW_CSV if new_model else POOL_OLD_CSV

# 回测时间段
if os.path.exists(csv_path):
    _pool_all = pd.read_csv(csv_path, dtype={'stock_code': str, 'trade_date': str})
    _all_dates = sorted(_pool_all['trade_date'].unique())
    _min_date = pd.to_datetime(_all_dates[0], format='%Y%m%d')
    _max_date = pd.to_datetime(_all_dates[-1], format='%Y%m%d')
else:
    _min_date = pd.to_datetime('20250101', format='%Y%m%d')
    _max_date = pd.to_datetime('20260605', format='%Y%m%d')

st.sidebar.markdown("---")
st.sidebar.subheader("回测时间段")
date_range = st.sidebar.date_input(
    "选择区间",
    value=(_min_date, _max_date),
    min_value=_min_date,
    max_value=_max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    bt_start = date_range[0].strftime('%Y%m%d')
    bt_end = date_range[1].strftime('%Y%m%d')
else:
    bt_start = _min_date.strftime('%Y%m%d')
    bt_end = _max_date.strftime('%Y%m%d')

st.sidebar.markdown("---")

# 根据预设填充参数
is_batch = preset.get('batch_tp_tiers') is not None

if preset_name == "自定义":
    st.sidebar.subheader("基础参数")
    tp_pct = st.sidebar.selectbox(
        "止盈", [None, 0.08, 0.10, 0.12, 0.15], index=2,
        format_func=lambda x: "无" if x is None else f"{x:.0%}",
    )
    sl_options = {"无止损": None, "-5%": -0.05, "-8%": -0.08, "-10%": -0.10, "-15%": -0.15, "-20%": -0.20}
    sl_label = st.sidebar.selectbox("止损", list(sl_options.keys()), index=0)
    sl_pct = sl_options[sl_label]
    max_hold = st.sidebar.selectbox("最大持有天数", [10, 15, 20, 30], index=1)

    st.sidebar.subheader("仓位管理")
    pos_mode = st.sidebar.selectbox("仓位模式", ["固定仓位", "动态仓位(MA10)"], index=0)
    position_mode = 'dynamic' if pos_mode.startswith("动态") else 'fixed'
    if position_mode == 'dynamic':
        max_positions = 'dynamic'
        daily_pick = st.sidebar.slider("每日买入", 3, 10, 6)
    else:
        max_positions = st.sidebar.slider("最大持仓", 5, 20, 10)
        daily_pick = st.sidebar.slider("每日买入", 3, 10, min(10, max_positions))

    st.sidebar.subheader("止损模式")
    stop_sel = st.sidebar.selectbox("止损类型", ["固定止损", "移动止损", "MA20均线止损"], index=0)
    stop_mode = {'固定止损': 'fixed', '移动止损': 'trailing', 'MA20均线止损': 'ma20'}[stop_sel]
    trailing_pct = 0.10
    if stop_mode == 'trailing':
        trailing_pct = st.sidebar.slider(
            "移动止损回撤", 0.05, 0.20, 0.10, 0.01,
            format_func=lambda x: f"-{x:.0%}",
        )

    st.sidebar.subheader("分批止盈")
    use_batch = st.sidebar.checkbox("启用分批止盈", value=False)
    if use_batch:
        batch_tiers = [
            (0.08, st.sidebar.number_input("+8% 卖出比例", 0.01, 1.0, 0.08, 0.01)),
            (0.10, st.sidebar.number_input("+10% 卖出比例", 0.01, 1.0, 0.10, 0.01)),
            (0.12, st.sidebar.number_input("+12% 卖出比例", 0.01, 1.0, 0.12, 0.01)),
            (0.15, st.sidebar.number_input("+15% 卖出比例", 0.01, 1.0, 0.15, 0.01)),
        ]
        batch_ma_exit = st.sidebar.checkbox("分批后MA20退出剩余仓位", value=True)
        batch_timeout = st.sidebar.slider("无触发超时天数", 15, 60, 30)
    else:
        batch_tiers = None
        batch_ma_exit = False
        batch_timeout = 30
else:
    tp_pct = preset.get('tp_pct', 0.12)
    sl_pct = preset.get('sl_pct')
    max_hold = preset.get('max_hold', 15)
    max_positions = preset.get('max_positions', 10)
    stop_mode = preset.get('stop_mode', 'fixed')
    trailing_pct = preset.get('trailing_pct', 0.10)
    position_mode = preset.get('position_mode', 'fixed')
    daily_pick = preset.get('daily_pick', 6)
    batch_tiers = preset.get('batch_tp_tiers')
    batch_ma_exit = preset.get('batch_ma_exit', False)
    batch_timeout = preset.get('batch_timeout', 30)
    sl_label = "无止损" if sl_pct is None else f"{sl_pct:.0%}"

    # 显示当前配置
    st.sidebar.markdown("---")
    st.sidebar.markdown("**预设参数**")
    if tp_pct:
        st.sidebar.markdown(f"止盈: {tp_pct:.0%}")
    if sl_pct:
        st.sidebar.markdown(f"止损: {sl_pct:.0%}")
    else:
        st.sidebar.markdown("止损: 无")
    st.sidebar.markdown(f"持有: {max_hold}天")
    st.sidebar.markdown(f"仓位: {'动态5/15' if position_mode=='dynamic' else f'固定{max_positions}'}")
    st.sidebar.markdown(f"止损模式: {stop_mode}")
    if batch_tiers:
        st.sidebar.markdown("分批止盈: 8/10/12/15%")

csv_path = POOL_NEW_CSV if new_model else POOL_OLD_CSV


# ============================================================
#  运行回测
# ============================================================
spacer(12)
if st.button("🚀 运行回测", type="primary"):
    if not os.path.exists(csv_path):
        st.error(f"选股池CSV不存在: {csv_path}")
        st.stop()

    pool_df = pd.read_csv(csv_path, dtype={'stock_code': str, 'trade_date': str})
    pool_df = pool_df[
        (pool_df['trade_date'] >= bt_start) & (pool_df['trade_date'] <= bt_end)
    ].copy()
    if pool_df.empty:
        st.error(f"{bt_start} ~ {bt_end} 区间内没有选股数据")
        st.stop()

    n_trade_days = len(pool_df['trade_date'].unique())

    with st.spinner("加载价格数据..."):
        dates = pool_df['trade_date'].unique()
        price_start = (
            pd.to_datetime(min(dates), format='%Y%m%d') - pd.Timedelta(days=45)
        ).strftime('%Y%m%d')
        price_end = (
            pd.to_datetime(max(dates), format='%Y%m%d') + pd.Timedelta(days=30)
        ).strftime('%Y%m%d')
        prices = query_df(f"""
            SELECT stock_code, trade_date, open_price, high_price, close_price
            FROM stock_daily_data
            WHERE trade_date >= %s AND trade_date <= %s
            ORDER BY stock_code, trade_date
        """, [price_start, price_end])

    if prices.empty:
        st.error("没有价格数据")
        st.stop()

    progress_bar = st.progress(0, text="正在回测...")
    progress_bar.progress(50, text="执行中...")

    dv, trades_df, stats = run_advanced_backtest(
        pool_df, prices,
        tp_pct=tp_pct, sl_pct=sl_pct, max_hold=max_hold,
        max_positions=max_positions, stop_mode=stop_mode,
        trailing_pct=trailing_pct, position_mode=position_mode,
        daily_pick=daily_pick, batch_tp_tiers=batch_tiers,
        batch_ma_exit=batch_ma_exit, batch_timeout=batch_timeout,
    )

    progress_bar.progress(100, text="完成！")

    if not stats:
        st.error("回测无结果")
        st.stop()

    # ── 计算高级指标 ──
    adv_stats = {}
    if not trades_df.empty:
        pnls = trades_df['pnl'].astype(float)
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]

        # 盈亏比
        if len(losses) > 0 and losses.mean() != 0:
            adv_stats['profit_loss_ratio'] = abs(wins.mean() / losses.mean())
        else:
            adv_stats['profit_loss_ratio'] = float('inf')

        # 最大连续盈利/亏损次数
        consecutive_wins = 0
        consecutive_losses = 0
        max_consec_wins = 0
        max_consec_losses = 0
        for p in pnls:
            if p > 0:
                consecutive_wins += 1
                consecutive_losses = 0
            else:
                consecutive_losses += 1
                consecutive_wins = 0
            max_consec_wins = max(max_consec_wins, consecutive_wins)
            max_consec_losses = max(max_consec_losses, consecutive_losses)
        adv_stats['max_consec_wins'] = max_consec_wins
        adv_stats['max_consec_losses'] = max_consec_losses

        # 平均持仓天数
        adv_stats['avg_hold_days'] = trades_df['days_held'].mean()

        # 单笔最大盈亏
        adv_stats['best_trade'] = pnls.max()
        adv_stats['worst_trade'] = pnls.min()

        # Calmar 比率
        dd_abs = abs(stats['max_drawdown'])
        if dd_abs > 0:
            adv_stats['calmar'] = stats['annual_return'] / dd_abs
        else:
            adv_stats['calmar'] = float('inf')

        # Sortino 比率（仅下行波动）
        daily_rets = dv['total_value'].pct_change().dropna()
        downside = daily_rets[daily_rets < 0]
        if len(downside) > 0 and downside.std() > 0:
            adv_stats['sortino'] = (
                daily_rets.mean() / downside.std() * np.sqrt(252)
            )
        else:
            adv_stats['sortino'] = stats.get('sharpe', 0)

        # 盈利单平均持仓 vs 亏损单平均持仓
        if len(wins) > 0:
            adv_stats['avg_win_days'] = trades_df.loc[pnls > 0, 'days_held'].mean()
        else:
            adv_stats['avg_win_days'] = 0
        if len(losses) > 0:
            adv_stats['avg_loss_days'] = trades_df.loc[pnls <= 0, 'days_held'].mean()
        else:
            adv_stats['avg_loss_days'] = 0

    # ============================================================
    #  结果展示 — 第一排：核心指标卡（6个）
    # ============================================================
    spacer(8)
    section_header(
        f"回测结果 — {preset_name}"
        f"\n({bt_start} ~ {bt_end}，{n_trade_days} 个交易日)",
        "📊"
    )

    mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
    ret_color = "normal" if stats['total_return'] >= 0 else "inverse"
    dd_color = "inverse" if stats['max_drawdown'] < 0 else "normal"

    mc1.metric("总收益", f"{stats['total_return']:.2%}",
               delta_color=ret_color)
    mc2.metric("年化收益", f"{stats['annual_return']:.2%}",
               delta_color=ret_color)
    mc3.metric("最大回撤", f"{stats['max_drawdown']:.2%}",
               delta_color=dd_color)
    mc4.metric("夏普比率", f"{stats['sharpe']:.2f}")
    mc5.metric("胜率", f"{stats['win_rate']:.1%}")
    mc6.metric("交易次数", int(stats['total_trades']))

    # 第二排：资金与仓位
    spacer(6)
    m7, m8, m9 = st.columns(3)
    m7.metric("初始资金", "1,000,000")
    m8.metric("最终资产", f"{stats['final_value']:,.0f}")
    m9.metric("平均持仓", f"{stats['avg_positions']:.1f}")

    # 第三排：高级指标（新增）
    if adv_stats:
        spacer(6)
        a1, a2, a3, a4 = st.columns(4)
        plr = adv_stats.get('profit_loss_ratio', 0)
        a1.metric(
            "盈亏比",
            f"{plr:.2f}" if plr != float('inf') else "+∞",
            help="平均盈利 / 平均亏损，>1 表示盈利覆盖亏损",
        )
        a2.metric(
            "Calmar比率",
            f"{adv_stats.get('calmar', 0):.2f}",
            help="年化收益 / 最大回撤绝对值",
        )
        a3.metric(
            "Sortino比率",
            f"{adv_stats.get('sortino', 0):.2f}",
            help="仅考虑下行风险的调整收益",
        )
        a4.metric(
            "平均持仓天",
            f"{adv_stats.get('avg_hold_days', 0):.1f}天",
        )

    # 第四排：极值统计
    if adv_stats:
        spacer(6)
        e1, e2, e3, e4 = st.columns(4)
        e1.metric(
            "最佳单笔",
            f"+{adv_stats.get('best_trade', 0):.2%}",
            delta_color="normal",
        )
        e2.metric(
            "最差单笔",
            f"{adv_stats.get('worst_trade', 0):.2%}",
            delta_color="inverse",
        )
        e3.metric(
            "最长连赢",
            f"{adv_stats.get('max_consec_wins', 0)}次",
        )
        e4.metric(
            "最长连亏",
            f"{adv_stats.get('max_consec_losses', 0)}次",
        )

    divider()

    # ============================================================
    #  资产曲线 + 回撤曲线（双图并排）
    # ============================================================
    col_eq, col_dd = st.columns([1.5, 1])

    with col_eq:
        section_header("资产曲线", "💰")
        fig, ax = plt.subplots(figsize=(12, 5))
        dates_plot = pd.to_datetime(dv['trade_date'], format='%Y%m%d')
        ax.plot(dates_plot, dv['total_value'], color='#1976d2', linewidth=1.5)
        ax.axhline(y=1_000_000, color='gray', linestyle='--', alpha=0.5)

        # 标注最大回撤区间
        peak = dv['total_value'].cummax()
        drawdown = (dv['total_value'] - peak) / peak
        max_dd_idx = drawdown.idxmin()
        if max_dd_idx is not None and isinstance(max_dd_idx, int):
            max_dd_val = drawdown.iloc[max_dd_idx]
            max_dd_date = dates_plot.iloc[max_dd_idx] if max_dd_idx < len(dates_plot) else dates_plot.iloc[-1]
            # 找到回撤前的峰值点
            peak_before = peak.iloc[:max_dd_idx + 1].idxmax()
            ax.axvspan(
                dates_plot.iloc[peak_before], dates_plot.iloc[min(max_dd_idx, len(dates_plot)-1)],
                alpha=0.15, color='red',
            )

        ax.fill_between(
            dates_plot, 1_000_000, dv['total_value'],
            where=dv['total_value'] >= 1_000_000, alpha=0.12, color='#26a69a',
        )
        ax.fill_between(
            dates_plot, 1_000_000, dv['total_value'],
            where=dv['total_value'] < 1_000_000, alpha=0.12, color='#ef5350',
        )
        if _ZH_FP:
            ax.set_title(f'资产曲线: {preset_name}', fontproperties=_ZH_FP, fontsize=13)
            ax.set_xlabel('日期', fontproperties=_ZH_FP)
            ax.set_ylabel('总资产', fontproperties=_ZH_FP)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_dd:
        section_header("回撤分析", "📉")
        fig_dd, (ax_dd1, ax_dd2) = plt.subplots(2, 1, figsize=(8, 6))

        # 子图1：回撤曲线
        ax_dd1.fill_between(dates_plot, drawdown.values, 0,
                             where=drawdown.values <= 0, color='#ef5350', alpha=0.6)
        ax_dd1.plot(dates_plot, drawdown.values, color='#ef5350', linewidth=1)
        ax_dd1.axhline(y=stats['max_drawdown'], color='#b71c1c',
                       linestyle='--', alpha=0.8, label=f'最大回撤 {stats["max_drawdown"]:.2%}')
        ax_dd1.axhline(y=0, color='gray', linewidth=0.8)
        ax_dd1.legend(prop=_ZH_FP if _ZH_FP else None, fontsize=9)
        if _ZH_FP:
            ax_dd1.set_title('回撤曲线', fontproperties=_ZH_FP, fontsize=11)
            ax_dd1.set_ylabel('回撤', fontproperties=_ZH_FP)
        ax_dd1.grid(True, alpha=0.3)
        ax_dd1.set_ylim(min(drawdown.min() * 1.1, -0.01), 0.02)

        # 子图2：持仓数量时序
        ax_dd2.plot(dates_plot, dv['n_positions'], color='#1976d2',
                    linewidth=1, marker='', drawstyle='steps-post')
        ax_dd2.axhline(y=dv['n_positions'].mean(), color='#ff9800',
                       linestyle='--', alpha=0.7, label=f'均值 {dv["n_positions"].mean():.1f}')
        ax_dd2.legend(prop=_ZH_FP if _ZH_FP else None, fontsize=9)
        if _ZH_FP:
            ax_dd2.set_title('持仓数量', fontproperties=_ZH_FP, fontsize=11)
            ax_dd2.set_ylabel('持仓数', fontproperties=_ZH_FP)
            ax_dd2.set_xlabel('日期', fontproperties=_ZH_FP)
        ax_dd2.grid(True, alpha=0.3)
        ax_dd2.set_ylim(bottom=0)

        fig_dd.tight_layout()
        st.pyplot(fig_dd)
        plt.close(fig_dd)

    divider()

    # ============================================================
    #  月度收益
    # ============================================================
    section_header("月度收益", "📅")
    dv_m = dv.copy()
    dv_m['month'] = dv_m['trade_date'].str[:6]
    monthly = dv_m.groupby('month').agg(
        end_value=('total_value', 'last'),
        trades=('n_positions', 'mean'),
    ).reset_index()
    monthly['return'] = monthly['end_value'].pct_change()
    monthly.loc[0, 'return'] = monthly.loc[0, 'end_value'] / 1_000_000 - 1

    fig2, ax2 = plt.subplots(figsize=(12, 4))
    colors = ['#26a69a' if r >= 0 else '#ef5350' for r in monthly['return']]
    bars = ax2.bar(monthly['month'], monthly['return'], color=colors, width=0.8)
    for bar, val in zip(bars, monthly['return']):
        ypos = bar.get_height() + 0.002 if val >= 0 else bar.get_height() - 0.004
        ax2.text(bar.get_x() + bar.get_width() / 2, ypos,
                 f'{val:.1%}', ha='center', va='bottom' if val >= 0 else 'top',
                 fontsize=8)
    if _ZH_FP:
        ax2.set_title('月度收益率', fontproperties=_ZH_FP)
        ax2.set_ylabel('收益率', fontproperties=_ZH_FP)
    ax2.axhline(y=0, color='gray', linewidth=0.8)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    plt.xticks(rotation=45)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # ============================================================
    #  P1-9: 持仓分析面板
    # ============================================================
    section_header("持仓深度分析", "📊")

    pos_col1, pos_col2, pos_col3 = st.columns([1.2, 1, 1])

    with pos_col1:
        st.markdown("**持仓行业分布**")
        if not trades_df.empty:
            # 获取每只股票的行业信息
            from db import get_stock_info as _get_stock_info_for_pos
            trade_codes = trades_df['stock_code'].unique()
            ind_map = {}
            for tc in trade_codes[:50]:
                ti = _get_stock_info_for_pos(str(tc))
                if not ti.empty:
                    ind_map[str(tc)] = ti.iloc[0].get('industry', '未知')

            trades_with_ind = trades_df.copy()
            trades_with_ind['industry'] = trades_with_ind['stock_code'].astype(str).map(ind_map).fillna('未知')

            # 按行业统计交易次数和盈亏
            ind_stats_pos = (
                trades_with_ind.groupby('industry')
                .agg(trade_count=('stock_code', 'count'),
                     total_pnl=('pnl', 'sum'),
                     avg_pnl=('pnl', 'mean'),
                     win_rate=('pnl', lambda x: (x > 0).mean()))
                .reset_index()
                .sort_values('trade_count', ascending=False)
            )

            fig_pos_ind, ax_pos_ind = plt.subplots(figsize=(6, 4))
            colors_pi = plt.cm.Set2(np.linspace(0, 1, len(ind_stats_pos)))
            ax_pos_ind.pie(ind_stats_pos['trade_count'], labels=ind_stats_pos['industry'],
                           autopct='%1.1f%%', colors=colors_pi,
                           pctdistance=0.75, labeldistance=1.1)
            for t in ax_pos_ind.texts:
                t.set_fontsize(7)
            if _ZH_FP:
                ax_pos_ind.set_title('持仓行业分布', fontproperties=_ZH_FP, fontsize=10)
            fig_pos_ind.tight_layout()
            st.pyplot(fig_pos_ind)
            plt.close(fig_pos_ind)

            # 行业盈亏表
            ind_stats_display = ind_stats_pos.copy()
            ind_stats_display['胜率'] = ind_stats_display['win_rate'].apply(lambda x: f"{x:.1%}")
            ind_stats_display['平均盈亏'] = ind_stats_display['avg_pnl'].apply(lambda x: f"{x:.2%}")
            st.dataframe(
                ind_stats_display[['industry', 'trade_count', '胜率', '平均盈亏']].rename(
                    columns={'industry': '行业', 'trade_count': '次数'}),
                use_container_width=True, hide_index=True,
            )
        else:
            st.info("无交易数据")

    with pos_col2:
        st.markdown("**集中度与换手**")
        if not trades_df.empty and 'pnl' in trades_df.columns:
            pnls_arr = trades_df['pnl'].astype(float).values

            # 集中度：前 N 大盈利/亏损占总盈亏比例
            sorted_pnls = np.sort(pnls_arr)[::-1]
            total_pnl_sum = sorted_pnls.sum()
            if total_pnl_sum != 0:
                top3_ratio = sorted_pnls[:3].sum() / abs(total_pnl_sum) * 100
                top5_ratio = sorted_pnls[:5].sum() / abs(total_pnl_sum) * 100

                st.metric("TOP3 盈亏占比", f"{top3_ratio:.1f}%")
                st.metric("TOP5 盈亏占比", f"{top5_ratio:.1f}%")

                # 盈亏集中度解读
                if top5_ratio > 80:
                    st.warning("⚠ 盈亏高度集中，少数交易主导结果")
                elif top5_ratio > 50:
                    st.caption("📊 盈亏中等集中，分布较合理")
                else:
                    st.success("✅ 盈亏分散均匀，策略稳定性好")

            # 月度换手率
            if 'exit_date' in trades_df.columns or 'trade_date' in dv.columns:
                months_in_bt = len(monthly)
                total_trades_n = len(trades_df)
                monthly_turnover = total_trades_n / max(months_in_bt, 1)
                st.metric("月均换手(笔)", f"{monthly_turnover:.1f}")

    with pos_col3:
        st.markdown("**持仓时间分布**")
        if not trades_df.empty and 'days_held' in trades_df.columns:
            days_held_arr = trades_df['days_held'].astype(float).values

            fig_hold, ax_hold = plt.subplots(figsize=(5, 3))
            hold_bins = [0, 3, 6, 10, 15, 21, 31, 61]
            ax_hold.hist(days_held_arr, bins=hold_bins, color='#1976d2',
                         edgecolor='white', alpha=0.8)
            ax_hold.axvline(x=days_held_arr.mean(), color='#ff9800', linestyle='--',
                            linewidth=1.5, label=f'均值 {days_held_arr.mean():.1f}天')
            if _ZH_FP:
                ax_hold.set_title('持仓天数分布', fontproperties=_ZH_FP, fontsize=10)
                ax_hold.set_xlabel('天数', fontproperties=_ZH_FP)
                ax_hold.set_ylabel('频次', fontproperties=_ZH_FP)
            else:
                ax_hold.set_title('Hold Days Distribution')
                ax_hold.set_xlabel('Days')
            ax_hold.legend(fontsize=8)
            ax_hold.grid(True, alpha=0.3)
            fig_hold.tight_layout()
            st.pyplot(fig_hold)
            plt.close(fig_hold)

            # 各持仓区间胜率
            hold_ranges = [(1, 5), (6, 10), (11, 15), (16, 999)]
            hr_text = ""
            for lo, hi in hold_ranges:
                mask = (days_held_arr >= lo) & (days_held_arr <= hi)
                sub = pnls_arr[mask]
                if len(sub) > 0:
                    wr = (sub > 0).mean()
                    avg_r = sub.mean()
                    hr_text += f" **{lo}-{hi}天**: {len(sub)}笔, 胜率{wr:.0%}, 均盈{avg_r:+.2%}\n\n"
            st.caption(hr_text)

    divider()

    # ============================================================
    #  交易明细（增强版：带筛选和统计分析）
    # ============================================================
    if not trades_df.empty:
        section_header("交易明细", "📝")

        # 筛选器
        fil_col1, fil_col2, fil_col3 = st.columns(3)
        with fil_col1:
            filter_reason = st.selectbox(
                "退出原因筛选",
                ["全部"] + sorted(trades_df['exit_reason'].unique().tolist()),
            )
        with fil_col2:
            filter_pnl = st.radio(
                "盈亏筛选", ["全部", "仅盈利", "仅亏损"],
                horizontal=True,
            )
        with fil_col3:
            hold_range = st.selectbox(
                "持仓天数", ["全部", "1-5天", "6-10天", "11-15天", ">15天"],
            )

        # 应用筛选
        filtered = trades_df.copy()
        if filter_reason != "全部":
            filtered = filtered[filtered['exit_reason'] == filter_reason]
        if filter_pnl == "仅盈利":
            filtered = filtered[filtered['pnl'] > 0]
        elif filter_pnl == "仅亏损":
            filtered = filtered[filtered['pnl'] <= 0]
        if hold_range != "全部":
            h_map = {"1-5天": (1, 5), "6-10天": (6, 10), "11-15天": (11, 15), ">15天": (16, 999)}
            lo, hi = h_map[hold_range]
            filtered = filtered[(filtered['days_held'] >= lo) & (filtered['days_held'] <= hi)]

        # 筛选后的摘要
        sc_a, sc_b, sc_c, sc_d = st.columns(4)
        sc_a.metric("筛选结果", f"{len(filtered)} 笔")
        if len(filtered) > 0:
            fpnl = filtered['pnl'].astype(float)
            sc_b.metric("筛选胜率", f"{(fpnl > 0).mean():.1%}")
            sc_c.metric("筛选均盈亏", f"{fpnl.mean():.2%}")

        # 表格展示
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        # 退出原因分布
        section_header("退出原因分布", "📊")
        ec1, ec2 = st.columns([1, 1])

        with ec1:
            exit_counts = trades_df['exit_reason'].value_counts()
            st.bar_chart(exit_counts)

        with ec2:
            # 各退出原因的平均盈亏
            exit_pnl = (
                trades_df.groupby('exit_reason')['pnl']
                .agg(['count', 'mean'])
                .reset_index()
                .rename(columns={'count': '次数', 'mean': '平均盈亏'})
                .sort_values('次数', ascending=False)
            )
            st.dataframe(exit_pnl, use_container_width=True, hide_index=True)

        # 盈亏分布直方图
        section_header("盈亏分布", "📈")
        fig_hist, (ax_h1, ax_h2) = plt.subplots(1, 2, figsize=(12, 4))

        all_pnls = trades_df['pnl'].astype(float).values
        colors_hist = ['#26a69a' if p > 0 else '#ef5350' for p in all_pnls]
        ax_h1.hist(all_pnls, bins=30, color='#1976d2', edgecolor='white', alpha=0.8)
        ax_h1.axvline(x=0, color='gray', linestyle='--', linewidth=1)
        ax_h1.axvline(x=all_pnls.mean(), color='#ff9800', linestyle='-',
                     linewidth=1.5, label=f'均值 {all_pnls.mean():.2%}')
        ax_h1.legend(prop=_ZH_FP if _ZH_FP else None, fontsize=9)
        if _ZH_FP:
            ax_h1.set_title('盈亏分布', fontproperties=_ZH_FP)
            ax_h1.set_xlabel('盈亏比例', fontproperties=_ZH_FP)
            ax_h1.set_ylabel('频次', fontproperties=_ZH_FP)
        ax_h1.grid(True, alpha=0.3)

        # 散点图：持仓天数 vs 盈亏
        days_arr = trades_df['days_held'].astype(float).values
        scatter_colors = ['#26a69a' if p > 0 else '#ef5350' for p in all_pnls]
        ax_h2.scatter(days_arr, all_pnls, c=scatter_colors, s=30, alpha=0.6, edgecolors='white', linewidths=0.5)
        ax_h2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        if _ZH_FP:
            ax_h2.set_title('持仓天数 vs 盈亏', fontproperties=_ZH_FP)
            ax_h2.set_xlabel('持仓天数', fontproperties=_ZH_FP)
            ax_h2.set_ylabel('盈亏比例', fontproperties=_ZH_FP)
        ax_h2.grid(True, alpha=0.3)

        fig_hist.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    # 存入 session_state 供对比用
    if 'backtest_history' not in st.session_state:
        st.session_state.backtest_history = []
    st.session_state.backtest_history.append({
        '策略': preset_name[:20],
        '收益': f"{stats['total_return']:.2%}",
        '年化': f"{stats['annual_return']:.2%}",
        '回撤': f"{stats['max_drawdown']:.2%}",
        '夏普': f"{stats['sharpe']:.2f}",
        '胜率': f"{stats['win_rate']:.1%}",
        '交易数': int(stats['total_trades']),
        'Calmar': f"{adv_stats.get('calmar', 0):.2f}" if adv_stats else '-',
        '盈亏比': f"{adv_stats.get('profit_loss_ratio', 0):.2f}" if adv_stats else '-',
    })


# ============================================================
#  P1-10: 策略多维度对比可视化
# ============================================================
if st.session_state.get('backtest_history'):
    divider()
    section_header("多策略对比分析", "📊")

    comp_df = pd.DataFrame(st.session_state.backtest_history)
    n_strategies = len(comp_df)

    # ---- 左侧：雷达图对比 ----
    # 提取可数值化的指标
    radar_metrics = ['收益', '年化', '回撤', '夏普', '胜率', '交易数', 'Calmar', '盈亏比']
    numeric_cols = [c for c in radar_metrics if c in comp_df.columns]

    if n_strategies >= 2 and len(numeric_cols) >= 4:
        rc1, rc2 = st.columns([1, 1])

        with rc1:
            st.markdown("**多维雷达图**")

            # 构建归一化矩阵用于雷达图
            radar_data = []
            for _, row in comp_df.iterrows():
                vals = []
                for m in numeric_cols[:6]:  # 取前6个维度
                    try:
                        v = str(row.get(m, '0')).replace('%', '').replace('+', '').replace('∞', '999')
                        vals.append(float(v))
                    except (ValueError, TypeError):
                        vals.append(0)
                radar_data.append(vals)

            radar_arr = np.array(radar_data)
            # 归一化到 0-1
            r_min = radar_arr.min(axis=0)
            r_max = radar_arr.max(axis=0)
            r_range = r_max - r_min
            r_range[r_range == 0] = 1
            radar_norm = (radar_arr - r_min) / r_range

            # 回撤指标取反（越小越好 → 越大越好）
            if '回撤' in numeric_cols[:6]:
                idx_dd = numeric_cols[:6].index('回撤')
                radar_norm[:, idx_dd] = 1 - radar_norm[:, idx_dd]

            fig_radar_s, ax_radar_s = plt.subplots(figsize=(6, 5), subplot_kw=dict(polar=True))
            n_dims = len(numeric_cols[:6])
            angles_r = [a / n_dims * 2 * np.pi for a in range(n_dims)] + [0]
            colors_radar = plt.cm.tab10(np.linspace(0, 1, n_strategies))

            for i in range(min(n_strategies, 8)):  # 最多显示8个策略
                norm_v = list(radar_norm[i]) + [radar_norm[i][0]]
                label_name = comp_df.iloc[i]['策略']
                ax_radar_s.fill(angles_r, norm_v, color=colors_radar[i], alpha=0.15)
                ax_radar_s.plot(angles_r, norm_v, color=colors_radar[i],
                                linewidth=1.5, label=label_name)

            ax_radar_s.set_xticks(angles_r[:-1])
            ax_radar_s.set_xticklabels(numeric_cols[:6], fontsize=8)
            ax_radar_s.set_ylim(0, 1.15)
            ax_radar_s.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=7)
            if _ZH_FP:
                ax_radar_s.set_title('策略多维对比', fontproperties=_ZH_FP, fontsize=11, pad=12)
            fig_radar_s.tight_layout()
            st.pyplot(fig_radar_s)
            plt.close(fig_radar_s)

        with rc2:
            st.markdown("**策略排行榜**")

            # 尝试解析数值列进行排序
            rank_df = comp_df.copy()

            # 收益率排序
            def _parse_pct(s):
                try:
                    return float(str(s).replace('%', '').replace('+', ''))
                except (ValueError, TypeError):
                    return 0

            if '收益' in rank_df.columns:
                rank_df['_ret_val'] = rank_df['收益'].apply(_parse_pct)
            if '回撤' in rank_df.columns:
                rank_df['_dd_val'] = rank_df['回撤'].apply(_parse_pct)
            if '夏普' in rank_df.columns:
                rank_df['_sharpe_val'] = rank_df['夏普'].apply(_parse_pct)

            # 综合排名：按收益降序排列
            if '_ret_val' in rank_df.columns:
                rank_df = rank_df.sort_values('_ret_val', ascending=False).reset_index(drop=True)
                rank_df.insert(0, '综合排名', range(1, len(rank_df) + 1))

            display_cols = [c for c in rank_df.columns if not c.startswith('_')]
            st.dataframe(
                rank_df[display_cols], use_container_width=True, hide_index=True,
            )

            bcol1, bcol2 = st.columns([3, 1])
            with bcol2:
                if st.button("清空对比记录"):
                    st.session_state.backtest_history = []
                    st.rerun()
    else:
        # 原始简单表格（仅运行过1次时）
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        bcol1, bcol2 = st.columns([3, 1])
        with bcol2:
            if st.button("清空对比记录"):
                st.session_state.backtest_history = []
                st.rerun()
