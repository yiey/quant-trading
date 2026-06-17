"""
验证阶段1模型在2025+样本外的Recall和Precision
1. 用low_point_strategy.py的6个条件定义2025+的真实低点（含未来数据）
2. 用阶段1模型对2025+数据打分，取Top 30%作为预测低点
3. 计算Recall和Precision
"""

import pandas as pd
import numpy as np
import pymysql
import pickle
import warnings

warnings.filterwarnings('ignore')

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG as db_config

MODEL_PATH = 'low_point_model_train2024/low_point_model.pkl'
DATE_START = '20250101'
DATE_END = '20260403'
TOP_PCT = 30  # 阶段1取概率 Top 30%


def get_conn():
    return pymysql.connect(
        host=db_config['host'], user=db_config['user'],
        password=db_config['password'], database=db_config['database'],
        port=db_config['port'], charset='utf8mb4',
        cursorclass=pymysql.cursors.DictCursor
    )


def main():
    print("=" * 60)
    print("阶段1模型 样本外 Recall / Precision 验证")
    print(f"评估区间: {DATE_START} ~ {DATE_END}")
    print("=" * 60)

    conn = get_conn()

    # ==================== 第1步：标记真实低点 ====================
    print("\n[1/3] 用6个条件标记2025+的真实低点...")

    # 加载价格数据（需要前后各30天）
    prices = pd.read_sql(f"""
        SELECT stock_code, trade_date, close_price, open_price
        FROM stock_daily_data
        WHERE trade_date >= '20241101' AND trade_date <= '20260509'
          AND close_price > 0
        ORDER BY stock_code, trade_date
    """, conn)
    prices['stock_code'] = prices['stock_code'].astype(str)
    prices['trade_date'] = prices['trade_date'].astype(str)
    prices['close_price'] = prices['close_price'].astype(float)

    # 加载step1_results_v1（上升周期判断）
    uptrend = pd.read_sql(f"""
        SELECT stock_code, trade_date, rising_count
        FROM step1_results_v1
        WHERE trade_date >= '20250101' AND trade_date <= '{DATE_END}'
    """, conn)
    uptrend['stock_code'] = uptrend['stock_code'].astype(str)
    uptrend['trade_date'] = uptrend['trade_date'].astype(str)
    uptrend_set = set(zip(uptrend['stock_code'], uptrend['trade_date']))
    print(f"  上升周期记录: {len(uptrend_set):,}")

    # 按股票分组建索引
    price_by_stock = {}
    for code, g in prices.groupby('stock_code'):
        price_by_stock[code] = g.set_index('trade_date')['close_price']

    # 标记真实低点
    true_low_points = set()
    target_dates = sorted(prices['trade_date'].unique())
    target_dates = [d for d in target_dates if DATE_START <= d <= DATE_END]

    for code, close_series in price_by_stock.items():
        dates = sorted(close_series.index)
        eval_dates = [d for d in dates if DATE_START <= d <= DATE_END]

        for i, d in enumerate(eval_dates):
            if d not in dates:
                continue
            idx = dates.index(d)

            # 条件1：上升周期
            if (code, d) not in uptrend_set:
                continue

            # 条件2：当日收盘 < 前一日
            if idx == 0:
                continue
            prev_close = close_series.iloc[idx - 1]
            curr_close = close_series.iloc[idx]
            if curr_close >= prev_close:
                continue

            # 条件3：前20天涨幅 ≤ 30%
            if idx >= 20:
                earliest = close_series.iloc[idx - 20]
                left_change = (curr_close - earliest) / earliest
                if left_change > 0.30:
                    continue

            # 条件4：前30天波动 ≤ 20%
            if idx >= 30:
                window = close_series.iloc[idx - 30:idx]
                if window.min() == 0:
                    continue
                range_ratio = (window.max() - window.min()) / window.min()
                if range_ratio > 0.20:
                    continue
            else:
                continue

            # 条件5：后10天收盘价全部 > 当日收盘价
            if idx + 10 >= len(dates):
                continue
            right_10 = close_series.iloc[idx + 1:idx + 11]
            if (right_10 <= curr_close).any():
                continue

            # 条件6：后30天最大涨幅 > 30%
            if idx + 30 >= len(dates):
                continue
            right_30 = close_series.iloc[idx + 1:idx + 31]
            max_return = (right_30.max() - curr_close) / curr_close
            if max_return <= 0.30:
                continue

            true_low_points.add((code, d))

    print(f"  真实低点: {len(true_low_points):,} 个")

    # ==================== 第2步：模型打分 ====================
    print("\n[2/3] 加载模型并打分...")

    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    scaler = model_data['scaler']
    features = model_data['features']

    # 加载特征数据
    feat_cols = ', '.join(['stock_code', 'trade_date'] + features)
    eval_df = pd.read_sql(f"""
        SELECT {feat_cols}
        FROM model_features_all_stocks
        WHERE trade_date >= '{DATE_START}' AND trade_date <= '{DATE_END}'
    """, conn)
    conn.close()

    eval_df['stock_code'] = eval_df['stock_code'].astype(str)
    eval_df['trade_date'] = eval_df['trade_date'].astype(str)
    for f in features:
        eval_df[f] = pd.to_numeric(eval_df[f], errors='coerce')

    # 打分
    X = eval_df[features].fillna(0).values
    X_s = scaler.transform(X)
    eval_df['prob'] = model.predict_proba(X_s)[:, 1]

    # 取 Top 30% 作为预测低点
    predicted_low_points = set()
    for date, group in eval_df.groupby('trade_date'):
        threshold = group['prob'].quantile(1 - TOP_PCT / 100)
        top = group[group['prob'] >= threshold]
        for _, row in top.iterrows():
            predicted_low_points.add((row['stock_code'], date))

    print(f"  模型预测低点 (Top {TOP_PCT}%): {len(predicted_low_points):,} 个")

    # ==================== 第3步：计算指标 ====================
    print(f"\n[3/3] 计算 Recall / Precision...")

    # 命中：既是真实低点，又被模型预测为低点
    hits = true_low_points & predicted_low_points

    recall = len(hits) / len(true_low_points) * 100 if true_low_points else 0
    precision = len(hits) / len(predicted_low_points) * 100 if predicted_low_points else 0

    print(f"\n{'='*50}")
    print(f"  真实低点总数:    {len(true_low_points):,}")
    print(f"  模型预测低点数:  {len(predicted_low_points):,}")
    print(f"  命中数:          {len(hits):,}")
    print(f"")
    print(f"  Recall:          {recall:.1f}%  (真实低点被找到的比例)")
    print(f"  Precision:       {precision:.1f}%  (预测为低点中真正是低点的比例)")
    print(f"{'='*50}")

    # 按月统计
    print(f"\n  月度统计:")
    print(f"  {'月份':>8s} {'真实低点':>8s} {'预测低点':>8s} {'命中':>6s} {'Recall':>8s} {'Precision':>10s}")
    print(f"  {'-'*55}")

    for month in sorted(set(d[:6] for _, d in true_low_points)):
        month_true = {(c, d) for c, d in true_low_points if d.startswith(month)}
        month_pred = {(c, d) for c, d in predicted_low_points if d.startswith(month)}
        month_hits = month_true & month_pred

        r = len(month_hits) / len(month_true) * 100 if month_true else 0
        p = len(month_hits) / len(month_pred) * 100 if month_pred else 0

        print(f"  {month:>8s} {len(month_true):>8d} {len(month_pred):>8d} "
              f"{len(month_hits):>6d} {r:>7.1f}% {p:>9.1f}%")

    # 不同阈值下的 Recall
    print(f"\n  不同 Top 比例下的 Recall:")
    print(f"  {'Top比例':>8s} {'预测低点数':>10s} {'命中':>6s} {'Recall':>8s} {'Precision':>10s}")
    print(f"  {'-'*50}")

    for pct in [10, 20, 30, 40, 50, 60, 70, 80, 100]:
        pred_set = set()
        for date, group in eval_df.groupby('trade_date'):
            if pct == 100:
                # 全部股票
                for _, row in group.iterrows():
                    pred_set.add((row['stock_code'], date))
            else:
                threshold = group['prob'].quantile(1 - pct / 100)
                top = group[group['prob'] >= threshold]
                for _, row in top.iterrows():
                    pred_set.add((row['stock_code'], date))

        h = true_low_points & pred_set
        r = len(h) / len(true_low_points) * 100 if true_low_points else 0
        p = len(h) / len(pred_set) * 100 if pred_set else 0
        print(f"  {pct:>7d}% {len(pred_set):>10,d} {len(h):>6d} {r:>7.1f}% {p:>9.1f}%")


if __name__ == '__main__':
    main()
