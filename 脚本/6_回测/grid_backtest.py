"""
网格搜索：基于选股池CSV的止盈止损参数优化
搜索空间: TP x SL x Hold x FeatureSet = 144组合
"""
import os
import pandas as pd
import numpy as np
import pymysql
import time
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG as db_config

INITIAL_CAPITAL = 1000000
N_PICK = 10
POSITION_SIZE = INITIAL_CAPITAL / N_PICK
COMMISSION_RATE = 0.0015

TP_LIST = [0.08, 0.10, 0.12, 0.15]
SL_LIST = [-0.05, -0.08, -0.10, -0.15, -0.20, None]
HOLD_LIST = [10, 15, 20]


def get_conn():
    return pymysql.connect(host=db_config['host'], user=db_config['user'],
                           password=db_config['password'], database=db_config['database'],
                           port=db_config['port'], charset='utf8mb4',
                           cursorclass=pymysql.cursors.DictCursor)


def load_prices():
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT stock_code,trade_date,open_price,close_price "
                    "FROM stock_daily_data WHERE trade_date>='20241201' AND trade_date<='20260509' "
                    "AND open_price>0 AND close_price>0")
        prices = pd.DataFrame(cur.fetchall())
    conn.close()
    prices['stock_code'] = prices['stock_code'].astype(str)
    prices['trade_date'] = prices['trade_date'].astype(str)
    prices['open_price'] = prices['open_price'].astype(float)
    prices['close_price'] = prices['close_price'].astype(float)
    return prices


def load_pool(csv_path):
    df = pd.read_csv(csv_path, dtype=str)
    df['rank'] = df['rank'].astype(int)
    df['s1_prob'] = df['s1_prob'].astype(float)
    df['s2_pred'] = df['s2_pred'].astype(float)
    return df


def run_backtest(pool_df, price_by_stock, trade_dates, pool_by_date, tp, sl, max_hold):
    np.random.seed(42)
    cash = float(INITIAL_CAPITAL)
    positions = {}
    daily_values = []
    trades = []

    for i in range(len(trade_dates) - 1):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]

        # 卖出
        codes_to_sell = []
        for code, pos in positions.items():
            sp = price_by_stock.get(code)
            if sp is None or t not in sp.index:
                codes_to_sell.append((code, pos['buy_price']))
                continue
            close_t = sp.loc[t, 'close_price']
            if isinstance(close_t, pd.Series):
                close_t = close_t.iloc[0]
            pnl_pct = (close_t - pos['buy_price']) / pos['buy_price']
            if sl is not None and pnl_pct <= sl:
                codes_to_sell.append((code, close_t))
            elif pnl_pct >= tp:
                codes_to_sell.append((code, close_t))
            elif pos['days_held'] >= max_hold:
                codes_to_sell.append((code, close_t))
            else:
                pos['days_held'] += 1

        for code, sell_price in codes_to_sell:
            pos = positions[code]
            shares = pos['shares']
            sell_amount = shares * sell_price
            commission = sell_amount * COMMISSION_RATE
            cash += sell_amount - commission
            pnl = (sell_price - pos['buy_price']) * shares - \
                  (pos['buy_price'] * shares * COMMISSION_RATE) - commission
            trades.append({'pnl': pnl})
            del positions[code]

        # 选股
        day_pool = pool_by_date.get(t)
        if day_pool is not None and len(day_pool) > 0:
            top = day_pool.sort_values('s2_pred', ascending=False).head(N_PICK)
            picks = top['stock_code'].tolist()
            for code in picks:
                if code in positions or cash < POSITION_SIZE * 0.5:
                    continue
                sp = price_by_stock.get(code)
                if sp is None or t_next not in sp.index:
                    continue
                open_price = sp.loc[t_next, 'open_price']
                if isinstance(open_price, pd.Series):
                    open_price = open_price.iloc[0]
                if open_price <= 0:
                    continue
                shares = int(POSITION_SIZE / open_price / 100) * 100
                if shares <= 0:
                    continue
                actual_cost = shares * open_price * (1 + COMMISSION_RATE)
                if actual_cost > cash:
                    continue
                cash -= actual_cost
                positions[code] = {
                    'buy_price': open_price, 'shares': shares,
                    'buy_date': t_next, 'days_held': 1
                }

        # 每日资产
        total_value = cash
        for code, pos in positions.items():
            sp = price_by_stock.get(code)
            if sp is not None and t in sp.index:
                cp = sp.loc[t, 'close_price']
                if isinstance(cp, pd.Series):
                    cp = cp.iloc[0]
                total_value += pos['shares'] * cp
            else:
                total_value += pos['shares'] * pos['buy_price']
        daily_values.append({'date': t, 'value': total_value})

    # 期末平仓
    if positions:
        t_last = trade_dates[-1]
        for code, pos in list(positions.items()):
            sp = price_by_stock.get(code)
            sell_price = pos['buy_price']
            if sp is not None and t_last in sp.index:
                cp = sp.loc[t_last, 'close_price']
                if isinstance(cp, pd.Series):
                    cp = cp.iloc[0]
                sell_price = cp
            shares = pos['shares']
            sell_amount = shares * sell_price
            commission = sell_amount * COMMISSION_RATE
            cash += sell_amount - commission
            pnl = (sell_price - pos['buy_price']) * shares - \
                  (pos['buy_price'] * shares * COMMISSION_RATE) - commission
            trades.append({'pnl': pnl})

    dv = pd.DataFrame(daily_values)
    tr = pd.DataFrame(trades)
    if len(dv) == 0 or len(tr) == 0:
        return 0, 0, 0

    final_value = dv['value'].iloc[-1]
    total_return = (final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    dv['peak'] = dv['value'].cummax()
    max_dd = ((dv['value'] - dv['peak']) / dv['peak'] * 100).min()
    win_rate = (tr['pnl'] > 0).mean() * 100

    return total_return, max_dd, win_rate


def run_random_baseline(price_by_stock, trade_dates, pool_by_date, tp, sl, max_hold):
    np.random.seed(42)
    cash = float(INITIAL_CAPITAL)
    positions = {}
    daily_values = []

    for i in range(len(trade_dates) - 1):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]

        codes_to_sell = []
        for code, pos in positions.items():
            sp = price_by_stock.get(code)
            if sp is None or t not in sp.index:
                codes_to_sell.append((code, pos['buy_price']))
                continue
            close_t = sp.loc[t, 'close_price']
            if isinstance(close_t, pd.Series):
                close_t = close_t.iloc[0]
            pnl_pct = (close_t - pos['buy_price']) / pos['buy_price']
            if sl is not None and pnl_pct <= sl:
                codes_to_sell.append((code, close_t))
            elif pnl_pct >= tp:
                codes_to_sell.append((code, close_t))
            elif pos['days_held'] >= max_hold:
                codes_to_sell.append((code, close_t))
            else:
                pos['days_held'] += 1

        for code, sell_price in codes_to_sell:
            pos = positions[code]
            shares = pos['shares']
            sell_amount = shares * sell_price
            commission = sell_amount * COMMISSION_RATE
            cash += sell_amount - commission
            del positions[code]

        available = pool_by_date.get(t)
        if available is not None and len(available) > 0:
            codes = available['stock_code'].unique().tolist()
            if len(codes) >= N_PICK:
                picks = list(np.random.choice(codes, N_PICK, replace=False))
                for code in picks:
                    if code in positions or cash < POSITION_SIZE * 0.5:
                        continue
                    sp = price_by_stock.get(code)
                    if sp is None or t_next not in sp.index:
                        continue
                    open_price = sp.loc[t_next, 'open_price']
                    if isinstance(open_price, pd.Series):
                        open_price = open_price.iloc[0]
                    if open_price <= 0:
                        continue
                    shares = int(POSITION_SIZE / open_price / 100) * 100
                    if shares <= 0:
                        continue
                    actual_cost = shares * open_price * (1 + COMMISSION_RATE)
                    if actual_cost > cash:
                        continue
                    cash -= actual_cost
                    positions[code] = {
                        'buy_price': open_price, 'shares': shares,
                        'buy_date': t_next, 'days_held': 1
                    }

        total_value = cash
        for code, pos in positions.items():
            sp = price_by_stock.get(code)
            if sp is not None and t in sp.index:
                cp = sp.loc[t, 'close_price']
                if isinstance(cp, pd.Series):
                    cp = cp.iloc[0]
                total_value += pos['shares'] * cp
            else:
                total_value += pos['shares'] * pos['buy_price']
        daily_values.append({'date': t, 'value': total_value})

    if positions:
        t_last = trade_dates[-1]
        for code, pos in list(positions.items()):
            sp = price_by_stock.get(code)
            sell_price = pos['buy_price']
            if sp is not None and t_last in sp.index:
                cp = sp.loc[t_last, 'close_price']
                if isinstance(cp, pd.Series):
                    cp = cp.iloc[0]
                sell_price = cp
            shares = pos['shares']
            sell_amount = shares * sell_price
            commission = sell_amount * COMMISSION_RATE
            cash += sell_amount - commission

    dv = pd.DataFrame(daily_values)
    if len(dv) == 0:
        return 0
    return (dv['value'].iloc[-1] - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100


def main():
    print("=" * 70)
    print("  Grid Search: TP x SL x Hold x FeatureSet")
    print("  %d TP x %d SL x %d Hold x 2 FeatureSets = %d combos" % (
        len(TP_LIST), len(SL_LIST), len(HOLD_LIST),
        len(TP_LIST) * len(SL_LIST) * len(HOLD_LIST) * 2))
    print("=" * 70)

    # Load prices
    print("\n[Load prices]")
    t0 = time.time()
    prices = load_prices()
    print("  %d rows (%.1fs)" % (len(prices), time.time() - t0))

    trade_dates = sorted(prices['trade_date'].unique())
    trade_dates = [d for d in trade_dates if d >= '20250101']

    price_by_stock = {}
    for code, g in prices.groupby('stock_code'):
        price_by_stock[code] = g.set_index('trade_date')[['open_price', 'close_price']]

    # Load pools
    pools = {}
    for name, csv_file in [('New11', 'daily_stock_pool_2025_new11.csv'),
                           ('Old12', 'daily_stock_pool_2025_old12.csv')]:
        path = os.path.join(SCRIPT_DIR, csv_file)
        df = load_pool(path)
        pools[name] = {
            'df': df,
            'by_date': {d: g for d, g in df.groupby('trade_date')}
        }
        print("  %s: %d records, %d days" % (name, len(df), df['trade_date'].nunique()))

    # Random baselines
    print("\n[Random baselines]")
    for name in pools:
        rand_ret = run_random_baseline(
            price_by_stock, trade_dates, pools[name]['by_date'], 0.12, -0.05, 20)
        print("  %s: %.2f%%" % (name, rand_ret))

    # Grid search
    print("\n[Grid search]")
    results = []
    total = len(TP_LIST) * len(SL_LIST) * len(HOLD_LIST) * 2
    done = 0
    t0 = time.time()

    for pool_name in pools:
        pool_data = pools[pool_name]
        for tp in TP_LIST:
            for sl in SL_LIST:
                for max_hold in HOLD_LIST:
                    ret, dd, wr = run_backtest(
                        pool_data['df'], price_by_stock, trade_dates,
                        pool_data['by_date'], tp, sl, max_hold)
                    results.append({
                        'features': pool_name, 'tp': tp, 'sl': sl,
                        'hold': max_hold, 'return': ret, 'max_dd': dd,
                        'win_rate': wr
                    })
                    done += 1

    elapsed = time.time() - t0
    print("  %d combos in %.1fs" % (total, elapsed))

    # Results
    rdf = pd.DataFrame(results)
    rdf = rdf.sort_values('return', ascending=False)

    # Random baselines for excess calculation
    rand_rets = {}
    for pool_name in pools:
        rand_rets[pool_name] = run_random_baseline(
            price_by_stock, trade_dates, pools[pool_name]['by_date'], 0.12, -0.05, 20)

    # Top 20
    print("\n" + "=" * 85)
    print("  Top 20 Configurations")
    print("=" * 85)
    print("  %4s %6s %8s %6s %6s %8s %8s %8s %8s" % (
        'Rank', 'Feat', 'TP', 'SL', 'Hold', 'Return', 'MaxDD', 'WinRate', 'Excess'))
    print("  " + "-" * 77)
    for rank, (_, row) in enumerate(rdf.head(20).iterrows(), 1):
        sl_str = "%.0f%%" % (row['sl'] * 100) if row['sl'] is not None else "None"
        excess = row['return'] - rand_rets[row['features']]
        print("  %4d %6s %7.0f%% %5s %5d %7.2f%% %+7.2f%% %7.1f%% %+7.2fpp" % (
            rank, row['features'], row['tp'] * 100, sl_str, row['hold'],
            row['return'], row['max_dd'], row['win_rate'], excess))

    # Best per feature set
    print("\n" + "=" * 85)
    print("  Best per Feature Set")
    print("=" * 85)
    for pool_name in pools:
        sub = rdf[rdf['features'] == pool_name].head(1).iloc[0]
        sl_str = "%.0f%%" % (sub['sl'] * 100) if sub['sl'] is not None else "None"
        excess = sub['return'] - rand_rets[pool_name]
        print("  %s: TP=%.0f%% SL=%s Hold=%d -> Return=%.2f%% MaxDD=%.2f%% WinRate=%.1f%% Excess=%+.2fpp" % (
            pool_name, sub['tp'] * 100, sl_str, sub['hold'],
            sub['return'], sub['max_dd'], sub['win_rate'], excess))

    # No-SL vs best-SL comparison
    print("\n" + "=" * 85)
    print("  No-SL vs Best-SL (per feature set)")
    print("=" * 85)
    for pool_name in pools:
        sub = rdf[rdf['features'] == pool_name]
        no_sl = sub[sub['sl'].isna()].sort_values('return', ascending=False).iloc[0]
        best_sl = sub[sub['sl'].notna()].sort_values('return', ascending=False).iloc[0]
        print("  %s:" % pool_name)
        print("    No-SL:  TP=%.0f%% Hold=%d -> %.2f%%" % (no_sl['tp']*100, no_sl['hold'], no_sl['return']))
        print("    Best-SL: TP=%.0f%% SL=%.0f%% Hold=%d -> %.2f%% (diff %+.2fpp)" % (
            best_sl['tp']*100, best_sl['sl']*100, best_sl['hold'],
            best_sl['return'], best_sl['return'] - no_sl['return']))

    # Save full results
    output_path = os.path.join(SCRIPT_DIR, 'grid_search_results.csv')
    rdf.to_csv(output_path, index=False, encoding='utf-8-sig')
    print("\n  Full results saved to: %s" % output_path)

    print("\nDone!")


if __name__ == '__main__':
    main()
