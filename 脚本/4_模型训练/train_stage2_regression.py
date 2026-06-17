"""
阶段2回归模型：预测低点反弹力度
标签：未来10天最大涨幅（连续值）
特征：11个（XGB重要性筛选Top13，去除与s1重叠的consecutive_down和boll_width）
注意：bias_20与ma20_ratio完全相关(Spearman=1.0)，但实验表明去掉bias_20收益下降52pp，保留
训练：2020-2024，评估：2025+
"""

import pandas as pd
import numpy as np
import pymysql
import os
import pickle
import warnings
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

# ==================== 配置 ====================

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG as db_config

S2_FEATURES = [
    'oversold_signal', 'ma20_ratio', 'volume_percentile',
    'amplitude', 'bias_20', 'turnover_ratio_10d',
    'turnover_rate', 'returns_10d', 'rsi_10', 'ma10_ratio', 'bias_60'
]

TRAIN_START = '20200101'
TRAIN_END = '20241231'
EVAL_START = '20250101'
EVAL_END = '20260403'
OUTPUT_DIR = 'stage2_regression_model'
SAMPLE_SIZE = 2000000
TOP_K = 20


def get_conn():
    return pymysql.connect(
        host=db_config['host'], user=db_config['user'],
        password=db_config['password'], database=db_config['database'],
        port=db_config['port'], charset='utf8mb4',
        cursorclass=pymysql.cursors.Cursor
    )


# ==================== 数据加载 ====================

def load_train_data():
    print("[训练数据] 加载中...")
    conn = get_conn()
    try:
        feat_cols = ', '.join(['stock_code', 'trade_date', 'close_price'] + S2_FEATURES)
        df = pd.read_sql(f"""
            SELECT d.stock_code, d.trade_date, d.close_price, {', '.join(['m.'+f for f in S2_FEATURES])}
            FROM model_features_all_stocks m
            JOIN stock_daily_data d
              ON m.stock_code = d.stock_code AND m.trade_date = d.trade_date
            WHERE m.trade_date >= '{TRAIN_START}' AND m.trade_date <= '{TRAIN_END}'
              AND d.close_price > 0
            ORDER BY RAND(42)
            LIMIT {SAMPLE_SIZE}
        """, conn)

        # 获取未来10天最高收盘价
        stock_codes = df['stock_code'].unique().tolist()
        all_prices = []
        for i in range(0, len(stock_codes), 500):
            batch = stock_codes[i:i+500]
            codes_str = "','".join([str(c) for c in batch])
            p = pd.read_sql(f"""
                SELECT stock_code, trade_date, close_price
                FROM stock_daily_data
                WHERE stock_code IN ('{codes_str}') AND trade_date >= '20191201'
                  AND close_price > 0
                ORDER BY stock_code, trade_date
            """, conn)
            all_prices.append(p)
    finally:
        conn.close()

    price_df = pd.concat(all_prices, ignore_index=True)
    price_df['close_price'] = price_df['close_price'].astype(float)
    price_df = price_df.sort_values(['stock_code', 'trade_date'])
    price_df['max_close_10d'] = price_df.groupby('stock_code')['close_price'].transform(
        lambda x: x.shift(-1).rolling(10, min_periods=1).max().shift(-9)
    )
    # 更简单的方式：取未来10天内的最高价
    price_df['future_max'] = np.nan
    for code, grp in price_df.groupby('stock_code'):
        closes = grp['close_price'].values
        max_vals = np.full(len(closes), np.nan)
        for i in range(len(closes) - 10):
            max_vals[i] = closes[i+1:i+11].max()
        price_df.loc[grp.index, 'future_max'] = max_vals

    df['stock_code'] = df['stock_code'].astype(str)
    df['trade_date'] = df['trade_date'].astype(str)
    price_df['stock_code'] = price_df['stock_code'].astype(str)
    price_df['trade_date'] = price_df['trade_date'].astype(str)

    merged = df.merge(
        price_df[['stock_code', 'trade_date', 'future_max']],
        on=['stock_code', 'trade_date'], how='inner'
    )
    merged = merged.dropna(subset=['future_max'])
    merged['close_price'] = merged['close_price'].astype(float)
    merged['future_max'] = merged['future_max'].astype(float)
    merged['max_return_10d'] = (merged['future_max'] / merged['close_price']) - 1

    for f in S2_FEATURES:
        merged[f] = pd.to_numeric(merged[f], errors='coerce')

    print(f"  训练样本: {len(merged):,}")
    print(f"  标签分布: mean={merged['max_return_10d'].mean()*100:.2f}%, "
          f"median={merged['max_return_10d'].median()*100:.2f}%, "
          f"std={merged['max_return_10d'].std()*100:.2f}%")
    return merged


def load_eval_data():
    print("\n[评估数据] 加载中...")
    conn = get_conn()
    try:
        feat_cols = ', '.join(['m.stock_code', 'm.trade_date', 'm.market_cap_group',
                               'd.close_price'] + ['m.'+f for f in S2_FEATURES])
        eval_df = pd.read_sql(f"""
            SELECT {feat_cols}
            FROM model_features_all_stocks m
            JOIN stock_daily_data d
              ON m.stock_code = d.stock_code AND m.trade_date = d.trade_date
            WHERE m.trade_date >= '{EVAL_START}' AND m.trade_date <= '{EVAL_END}'
              AND d.close_price > 0
        """, conn)

        prices = pd.read_sql(f"""
            SELECT stock_code, trade_date, open_price, close_price
            FROM stock_daily_data
            WHERE trade_date >= '{EVAL_START}' AND trade_date <= '20260509'
              AND open_price > 0 AND close_price > 0
        """, conn)
    finally:
        conn.close()

    eval_df['stock_code'] = eval_df['stock_code'].astype(str)
    eval_df['trade_date'] = eval_df['trade_date'].astype(str)
    for f in S2_FEATURES:
        eval_df[f] = pd.to_numeric(eval_df[f], errors='coerce')

    prices['stock_code'] = prices['stock_code'].astype(str)
    prices['trade_date'] = prices['trade_date'].astype(str)
    prices['open_price'] = prices['open_price'].astype(float)
    prices['close_price'] = prices['close_price'].astype(float)

    print(f"  评估样本: {len(eval_df):,}")
    return eval_df, prices


# ==================== 训练 ====================

def train_model(train_df):
    print(f"\n{'='*60}")
    print("训练阶段2回归模型")
    print(f"{'='*60}")

    X = train_df[S2_FEATURES].fillna(0).values
    y = train_df['max_return_10d'].values

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    model = XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        min_child_weight=1, reg_alpha=1, reg_lambda=0,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0
    )
    model.fit(X_s, y)

    # 训练集内评估
    y_pred = model.predict(X_s)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    print(f"  训练集 MAE: {mae*100:.2f}%")
    print(f"  训练集 R2: {r2:.4f}")

    print("\n  特征重要性:")
    for feat, imp in sorted(zip(S2_FEATURES, model.feature_importances_), key=lambda x: -x[1]):
        print(f"    {feat:20s}: {imp:.4f}")

    return model, scaler


# ==================== 评估 ====================

def evaluate(model, scaler, eval_df, prices):
    print(f"\n{'='*60}")
    print(f"样本外评估: {EVAL_START} ~ {EVAL_END}")
    print(f"{'='*60}")

    # 打分
    X_eval = eval_df[S2_FEATURES].fillna(0).values
    X_eval_s = scaler.transform(X_eval)
    eval_df = eval_df.copy()
    eval_df['pred_return'] = model.predict(X_eval_s)

    # 交易日
    trade_dates = sorted(prices['trade_date'].unique())
    trade_dates = [d for d in trade_dates if EVAL_START <= d <= EVAL_END]

    # 建索引
    features_by_date = {d: g for d, g in eval_df.groupby('trade_date')}
    price_by_stock = {}
    for code, g in prices.groupby('stock_code'):
        price_by_stock[code] = g.set_index('trade_date')[['open_price', 'close_price']]

    # ==================== 视角A：独立排名 ====================
    print("\n--- 视角A：阶段2独立排名 ---")
    bucket_results = {i: [] for i in range(1, 11)}

    for i in range(len(trade_dates) - 11):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]
        future_dates = trade_dates[i + 2:i + 12]

        day_feat = features_by_date.get(t)
        if day_feat is None or len(day_feat) < 100:
            continue

        day_feat = day_feat.sort_values('pred_return', ascending=False).reset_index(drop=True)
        n = len(day_feat)
        bucket_size = n // 10

        for b in range(10):
            start = b * bucket_size
            end = start + bucket_size if b < 9 else n
            bucket_stocks = day_feat.iloc[start:end]

            for _, row in bucket_stocks.iterrows():
                code = row['stock_code']
                sp = price_by_stock.get(code)
                if sp is None or t_next not in sp.index:
                    continue
                buy_price = sp.loc[t_next, 'open_price']
                if isinstance(buy_price, pd.Series):
                    buy_price = buy_price.iloc[0]

                future_closes = []
                for fd in future_dates:
                    if fd in sp.index:
                        cp = sp.loc[fd, 'close_price']
                        if isinstance(cp, pd.Series):
                            cp = cp.iloc[0]
                        future_closes.append(cp)
                if not future_closes:
                    continue

                max_ret = (max(future_closes) - buy_price) / buy_price
                bucket_results[b + 1].append(max_ret)

    print(f"\n{'档位':>6s} {'排名区间':>12s} {'总数':>8s} {'平均最大涨幅':>12s} {'涨5%率':>8s} {'涨10%率':>9s}")
    print("-" * 65)

    for b in range(1, 11):
        results = bucket_results[b]
        if not results:
            continue
        arr = np.array(results)
        total = len(arr)
        avg_ret = arr.mean() * 100
        h5 = (arr >= 0.05).mean() * 100
        h10 = (arr >= 0.10).mean() * 100
        pct_range = f"Top {(b-1)*10}%-{b*10}%"
        print(f"{b:>6d} {pct_range:>12s} {total:>8d} {avg_ret:>11.2f}% {h5:>7.1f}% {h10:>8.1f}%")

    top_arr = np.array(bucket_results[1])
    bot_arr = np.array(bucket_results[10])
    if len(top_arr) > 0 and len(bot_arr) > 0:
        print(f"\n  Top 10% vs Bottom 10%:")
        print(f"    平均最大涨幅: {top_arr.mean()*100:.2f}% vs {bot_arr.mean()*100:.2f}% (差 {(top_arr.mean()-bot_arr.mean())*100:+.2f}pp)")
        print(f"    涨5%率: {(top_arr>=0.05).mean()*100:.1f}% vs {(bot_arr>=0.05).mean()*100:.1f}%")
        print(f"    涨10%率: {(top_arr>=0.10).mean()*100:.1f}% vs {(bot_arr>=0.10).mean()*100:.1f}%")

    # ==================== 视角B：与阶段1组合 ====================
    print(f"\n--- 视角B：阶段1 + 阶段2组合排名 ---")

    # 加载阶段1模型
    with open('low_point_model_train2024/low_point_model.pkl', 'rb') as f:
        s1_data = pickle.load(f)
    s1_model = s1_data['model']
    s1_scaler = s1_data['scaler']
    s1_features = s1_data['features']

    # 加载阶段1特征
    conn = get_conn()
    s1_feat_cols = ', '.join(['stock_code', 'trade_date'] + s1_features)
    s1_df = pd.read_sql(f"""
        SELECT {s1_feat_cols}
        FROM model_features_all_stocks
        WHERE trade_date >= '{EVAL_START}' AND trade_date <= '{EVAL_END}'
    """, conn)
    conn.close()
    s1_df['stock_code'] = s1_df['stock_code'].astype(str)
    s1_df['trade_date'] = s1_df['trade_date'].astype(str)
    for f in s1_features:
        s1_df[f] = pd.to_numeric(s1_df[f], errors='coerce')

    # 阶段1打分
    X1 = s1_df[s1_features].fillna(0).values
    X1_s = s1_scaler.transform(X1)
    s1_df['low_point_prob'] = s1_model.predict_proba(X1_s)[:, 1]

    # 合并
    eval_df = eval_df.merge(
        s1_df[['stock_code', 'trade_date', 'low_point_prob']],
        on=['stock_code', 'trade_date'], how='left'
    )
    eval_df['low_point_prob'] = eval_df['low_point_prob'].fillna(0)

    # 归一化阶段2预测
    pred_min = eval_df['pred_return'].min()
    pred_max = eval_df['pred_return'].max()
    if pred_max > pred_min:
        eval_df['s2_norm'] = (eval_df['pred_return'] - pred_min) / (pred_max - pred_min)
    else:
        eval_df['s2_norm'] = 0.5

    eval_df['combined'] = eval_df['low_point_prob'] * 0.6 + eval_df['s2_norm'] * 0.4

    features_by_date = {d: g for d, g in eval_df.groupby('trade_date')}

    s1_top_results = {'front_half': [], 'back_half': []}

    for i in range(len(trade_dates) - 11):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]
        future_dates = trade_dates[i + 2:i + 12]

        day_feat = features_by_date.get(t)
        if day_feat is None or len(day_feat) < 100:
            continue

        # 阶段1 Top 30%
        s1_threshold = day_feat['low_point_prob'].quantile(0.7)
        s1_top = day_feat[day_feat['low_point_prob'] >= s1_threshold].copy()
        if len(s1_top) < 20:
            continue

        # 在阶段1池内按阶段2排名分前后
        s1_top = s1_top.sort_values('pred_return', ascending=False).reset_index(drop=True)
        mid = len(s1_top) // 2
        front = s1_top.iloc[:mid]
        back = s1_top.iloc[mid:]

        def calc_returns(stocks, results_list):
            for _, row in stocks.iterrows():
                code = row['stock_code']
                sp = price_by_stock.get(code)
                if sp is None or t_next not in sp.index:
                    continue
                buy_price = sp.loc[t_next, 'open_price']
                if isinstance(buy_price, pd.Series):
                    buy_price = buy_price.iloc[0]
                future_closes = []
                for fd in future_dates:
                    if fd in sp.index:
                        cp = sp.loc[fd, 'close_price']
                        if isinstance(cp, pd.Series):
                            cp = cp.iloc[0]
                        future_closes.append(cp)
                if not future_closes:
                    continue
                max_ret = (max(future_closes) - buy_price) / buy_price
                results_list.append(max_ret)

        calc_returns(front, s1_top_results['front_half'])
        calc_returns(back, s1_top_results['back_half'])

    front_arr = np.array(s1_top_results['front_half'])
    back_arr = np.array(s1_top_results['back_half'])

    print(f"\n  阶段1 Top 30%池内，按阶段2再排名：")
    print(f"  {'组别':>10s} {'总数':>8s} {'平均最大涨幅':>12s} {'涨5%率':>8s} {'涨10%率':>9s}")
    print(f"  {'-'*55}")
    for name, arr in [('前50%(阶段2高)', front_arr), ('后50%(阶段2低)', back_arr)]:
        if len(arr) == 0:
            continue
        avg = arr.mean() * 100
        h5 = (arr >= 0.05).mean() * 100
        h10 = (arr >= 0.10).mean() * 100
        print(f"  {name:>10s} {len(arr):>8d} {avg:>11.2f}% {h5:>7.1f}% {h10:>8.1f}%")

    if len(front_arr) > 0 and len(back_arr) > 0:
        print(f"\n  差异:")
        print(f"    平均最大涨幅: {(front_arr.mean()-back_arr.mean())*100:+.2f}pp")
        print(f"    涨5%率: {((front_arr>=0.05).mean()-(back_arr>=0.05).mean())*100:+.1f}pp")
        print(f"    涨10%率: {((front_arr>=0.10).mean()-(back_arr>=0.10).mean())*100:+.1f}pp")


# ==================== 保存 ====================

def save_model(model, scaler):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, 'stage2_regression.pkl'), 'wb') as f:
        pickle.dump({
            'model': model, 'scaler': scaler,
            'features': S2_FEATURES
        }, f)
    print(f"\n模型已保存到 {OUTPUT_DIR}/")


# ==================== 主函数 ====================

def main():
    print("=" * 60)
    print("阶段2回归模型（预测反弹力度）")
    print(f"特征: {S2_FEATURES}")
    print(f"训练: {TRAIN_START} ~ {TRAIN_END}")
    print(f"评估: {EVAL_START} ~ {EVAL_END}")
    print("=" * 60)

    train_df = load_train_data()
    model, scaler = train_model(train_df)
    eval_df, prices = load_eval_data()
    evaluate(model, scaler, eval_df, prices)
    save_model(model, scaler)

    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
