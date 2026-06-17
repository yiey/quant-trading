"""
Step3 量化选股交易系统
主入口 — Dashboard 总览
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    POOL_NEW_CSV, POOL_OLD_CSV, S1_THRESHOLD, POOL_SIZE,
    DEFAULT_TP, DEFAULT_SL, DEFAULT_MAX_HOLD, INITIAL_CAPITAL,
)
from db import (
    get_latest_trade_date, get_stock_info,
    get_stock_daily, query_df, get_pool_dates,
)
from utils.kline import _ZH_FP
from utils.theme import apply_theme, page_header, section_header, divider, spacer

st.set_page_config(
    page_title="Step3 量化选股系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

page_header("Step3 量化选股交易系统", "📍 首页 / Dashboard", "📈")

# ── 侧边栏：全局控制 ──
st.sidebar.header("⚙ 全局设置")
model_version = st.sidebar.selectbox(
    "模型版本", ["新模型(11特征)", "旧模型(12特征)"], index=0,
)
new_model = model_version.startswith("新")
csv_path = POOL_NEW_CSV if new_model else POOL_OLD_CSV

st.sidebar.markdown("---")
st.sidebar.subheader("📊 系统信息")
st.sidebar.caption("两阶段选股策略")
st.sidebar.markdown("""
- **S1** XGBClassifier → 低点过滤
- **S2** XGBRegressor → 反弹排序
- 阈值: s1_prob >= **0.5**
- 选股池: Top **30** 只/日
""")

# ============================================================
#  1. 系统状态卡片区（顶部 6 列指标）
# ============================================================
section_header("系统状态概览", "📊")
spacer(8)

@st.cache_data(ttl=600)
def load_dashboard_data(csv_path):
    """加载 Dashboard 所需数据，缓存 10 分钟"""
    data = {}

    # 最新交易日
    try:
        data['latest_date'] = get_latest_trade_date()
    except Exception:
        data['latest_date'] = 'N/A'

    # 选股池统计
    if os.path.exists(csv_path):
        pool_df = pd.read_csv(csv_path, dtype={'stock_code': str, 'trade_date': str})
        data['pool'] = pool_df
        data['total_days'] = pool_df['trade_date'].nunique()
        data['total_records'] = len(pool_df)

        latest = data.get('latest_date', '')
        if latest and latest in pool_df['trade_date'].values:
            day_pool = pool_df[pool_df['trade_date'] == latest]
            data['today_count'] = len(day_pool)
            data['today_s1_avg'] = day_pool['s1_prob'].mean()
            data['today_s2_avg'] = day_pool['s2_pred'].mean()
        else:
            # 取最近一天
            dates_sorted = sorted(pool_df['trade_date'].unique())
            if dates_sorted:
                last_d = dates_sorted[-1]
                day_pool = pool_df[pool_df['trade_date'] == last_d]
                data['today_count'] = len(day_pool)
                data['today_s1_avg'] = day_pool['s1_prob'].mean()
                data['today_s2_avg'] = day_pool['s2_pred'].mean()
                data['latest_date'] = last_d
            else:
                data['today_count'] = 0
                data['today_s1_avg'] = 0
                data['today_s2_avg'] = 0
    else:
        data['pool'] = pd.DataFrame()
        data['total_days'] = 0
        data['total_records'] = 0
        data['today_count'] = 0
        data['today_s1_avg'] = 0
        data['today_s2_avg'] = 0

    return data


dash_data = load_dashboard_data(csv_path)
pool_df = dash_data.get('pool', pd.DataFrame())
latest_date = dash_data.get('latest_date', 'N/A')

c1, c2, c3, c4, c5, c6 = st.columns(6)

with c1:
    st.metric(
        "数据截至日期",
        latest_date[:4] + '-' + latest_date[4:6] + '-' + latest_date[6:]
        if len(latest_date) >= 8 else latest_date,
        delta=None,
    )
with c2:
    st.metric(
        "选股池覆盖",
        f"{dash_data['total_days']} 天 × {POOL_SIZE}只",
        delta=f"共 {dash_data['total_records']} 条",
    )
with c3:
    st.metric(
        f"最新选股 ({latest_date})",
        f"{dash_data['today_count']} 只",
        delta=None,
    )
with c4:
    s1_val = dash_data.get('today_s1_avg', 0)
    st.metric(
        "平均 s1_prob",
        f"{s1_val:.4f}",
        delta="低点置信度" if s1_val > 0 else None,
    )
with c5:
    s2_val = dash_data.get('today_s2_avg', 0)
    st.metric(
        "平均 s2_pred",
        f"{s2_val:.4f}",
        delta="反弹预期" if s2_val > 0 else None,
    )
with c6:
    # 最优策略参考收益（预设值：TP12% SL-15% Hold15）
    st.metric(
        "最优策略参考收益",
        "+71.4%",
        delta="TP12% SL-15% Hold15",
        delta_color="normal",
    )

divider()

# ============================================================
#  2. 今日选股速览（左） + 模型表现趋势（右）
# ============================================================
col_left, col_right = st.columns([1, 1])

with col_left:
    section_header(f"{latest_date} 选股速览 — Top 10", "📋")

    if not pool_df.empty and latest_date and latest_date in pool_df['trade_date'].values:
        day_pool = pool_df[pool_df['trade_date'] == latest_date].sort_values('rank').head(10).copy()

        # 加载股票名称
        names = []
        for code in day_pool['stock_code'].values:
            info = get_stock_info(str(code))
            name = info.iloc[0]['stock_name'] if not info.empty else ''
            names.append(name)
        day_pool['stock_name'] = names

        # 展示紧凑表格
        display_df = day_pool[['rank', 'stock_code', 'stock_name', 's1_prob', 's2_pred']].copy()
        display_df.columns = ['排名', '代码', '名称', 's1_prob', 's2_pred']

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "排名": st.column_config.NumberColumn("排名", width="small"),
                "代码": st.column_config.TextColumn("代码", width="small"),
                "名称": st.column_config.TextColumn("名称", width="small"),
                "s1_prob": st.column_config.ProgressColumn(
                    "s1_prob", format="%.4f", min_value=0.5, max_value=1.0,
                    width="medium",
                ),
                "s2_pred": st.column_config.NumberColumn("s2_pred", format="%.4f", width="medium"),
            },
        )

        st.caption(f"显示 Top 10 / 共 {dash_data['today_count']} 只，点击「每日选股」查看完整列表")
    else:
        st.info(f"暂无 {latest_date} 的选股数据")

with col_right:
    section_header("近期选股质量趋势", "📈")

    if not pool_df.empty:
        # 取最近 30 个有选股数据的交易日
        recent_dates = sorted(pool_df['trade_date'].unique())[-30:]

        # 计算每天的平均 s2_pred
        daily_stats = []
        for d in recent_dates:
            sub = pool_df[pool_df['trade_date'] == d]
            daily_stats.append({
                'date': d,
                's2_avg': sub['s2_pred'].mean(),
                's1_avg': sub['s1_prob'].mean(),
                'count': len(sub),
            })

        trend_df = pd.DataFrame(daily_stats)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(
            range(len(trend_df)), trend_df['s2_avg'],
            marker='o', markersize=3, color='#1976d2', linewidth=1.5,
            label='平均 s2_pred (反弹预测)',
        )
        ax.plot(
            range(len(trend_df)), trend_df['s1_avg'],
            marker='s', markersize=3, color='#ff9800', linewidth=1.5,
            label='平均 s1_prob (低点概率)',
        )
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4, label='s1 阈值')

        # X轴标签：每隔几天显示一个日期
        tick_positions = list(range(0, len(trend_df), max(1, len(trend_df) // 8)))
        tick_labels = [trend_df.iloc[i]['date'][4:] for i in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=30, fontsize=8)

        if _ZH_FP:
            ax.set_title(f'近 {len(recent_dates)} 日选股质量趋势', fontproperties=_ZH_FP, fontsize=12)
            ax.set_xlabel('日期', fontproperties=_ZH_FP)
            ax.set_ylabel('指标值', fontproperties=_ZH_FP)
        else:
            ax.set_title(f'Recent {len(recent_dates)} Days Pool Quality')
            ax.set_xlabel('Date')
            ax.set_ylabel('Value')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning("无选股池数据")

divider()

# ============================================================
#  3. 快捷操作区
# ============================================================
section_header("快捷导航", "🚀")
spacer(8)

acol1, acol2, acol3, acol4 = st.columns(4)

with acol1:
    if st.button("📋 查看今日选股", use_container_width=True, type="primary"):
        st.switch_page("pages/1_daily_pick.py")
with acol2:
    if st.button("📊 运行策略回测", use_container_width=True):
        st.switch_page("pages/2_strategy.py")
with acol3:
    if st.button("🔍 搜索个股详情", use_container_width=True):
        st.switch_page("pages/4_stock_detail.py")
with acol4:
    if st.button("📈 K线分析", use_container_width=True):
        st.switch_page("pages/5_kline.py")

divider()

# ============================================================
#  4. 选股池行业分布（底部左侧） + 入选频率 TOP10（底部右侧）
# ============================================================
bcol_left, bcol_right = st.columns([1, 1])

with bcol_left:
    section_header("最近选股行业分布", "🏢")

    if not pool_df.empty and latest_date and latest_date in pool_df['trade_date'].values:
        day_codes = pool_df[pool_df['trade_date'] == latest_date]['stock_code'].tolist()

        industries = []
        for code in day_codes[:30]:
            info = get_stock_info(str(code))
            if not info.empty:
                ind = info.iloc[0].get('industry', '未知')
                industries.append(ind)

        if industries:
            ind_counts = pd.Series(industries).value_counts()
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(ind_counts)))
            wedges, texts, autotexts = ax2.pie(
                ind_counts.values, labels=ind_counts.index,
                autopct='%1.1f%%', colors=colors,
                pctdistance=0.75, labeldistance=1.1,
            )
            for t in texts:
                t.set_fontsize(9)
            for t in autotexts:
                t.set_fontsize(8)
            if _ZH_FP:
                ax2.set_title(f'{latest_date} 行业分布', fontproperties=_ZH_FP, fontsize=12)
            else:
                ax2.set_title(f'Industry Distribution - {latest_date}')
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.info("无法获取行业数据")
    else:
        st.info("暂无数据")

with bcol_right:
    section_header("高频入选股票 TOP 10", "🏆")

    if not pool_df.empty:
        top_stocks = (
            pool_df.groupby('stock_code')
            .agg(count=('trade_date', 'count'),
                 avg_rank=('rank', 'mean'),
                 avg_s2=('s2_pred', 'mean'))
            .reset_index()
            .sort_values('count', ascending=False)
            .head(10)
            .copy()
        )

        # 加载名称
        names_top = []
        for code in top_stocks['stock_code'].values:
            info = get_stock_info(str(code))
            name = info.iloc[0]['stock_name'] if not info.empty else ''
            names_top.append(name)
        top_stocks['name'] = names_top

        top_display = top_stocks[['stock_code', 'name', 'count', 'avg_rank', 'avg_s2']].copy()
        top_display.columns = ['代码', '名称', '入选次数', '平均排名', '平均s2']

        st.dataframe(
            top_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "代码": st.column_config.TextColumn(width="small"),
                "名称": st.column_config.TextColumn(width="small"),
                "入选次数": st.column_config.NumberColumn(width="small"),
                "平均排名": st.column_config.NumberColumn(format="%.1f", width="small"),
                "平均s2": st.column_config.NumberColumn(format="%.4f", width="small"),
            },
        )
    else:
        st.info("暂无数据")

divider()

# ============================================================
#  5. 系统公告 / 提示
# ============================================================
section_header("系统公告", "📢")

col_notice1, col_notice2 = st.columns(2)

with col_notice1:
    st.info(f"""
    **数据状态**
    - 数据截至: **{latest_date}**
    - 选股池覆盖: **{dash_data['total_days']}** 个交易日
    - 模型: **XGBoost** 两阶段（S1分类 + S2回归）
    - 回测最优: TP12% SL-15% Hold15（年化 +48.6%）
    """)

with col_notice2:
    st.warning("""
    **使用须知**
    - 本系统为量化研究工具，不构成投资建议
    - 回测结果不代表未来表现，注意市场风险
    - T+1 规则：买入/卖出均以下一交易日开盘价执行
    - 手续费：单边 0.15%（往返 0.30%）
    """)
