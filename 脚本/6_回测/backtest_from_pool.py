"""
基于选股池CSV的回测
读取已生成的每日Top30选股池，按交易规则模拟回测
支持新旧模型对比
"""
import os
import sys
import pandas as pd
import numpy as np
import pymysql
import time
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG as db_config

INITIAL_CAPITAL = 1000000
N_PICK = 10
POSITION_SIZE = INITIAL_CAPITAL / N_PICK
COMMISSION_RATE = 0.0015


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


def run_backtest(pool_df, prices, tp, sl, max_hold, label):
    np.random.seed(42)
    trade_dates = sorted(prices['trade_date'].unique())
    trade_dates = [d for d in trade_dates if d >= '20250101']

    price_by_stock = {}
    for code, g in prices.groupby('stock_code'):
        price_by_stock[code] = g.set_index('trade_date')[['open_price', 'close_price']]

    pool_by_date = {d: g for d, g in pool_df.groupby('trade_date')}

    cash = float(INITIAL_CAPITAL)
    positions = {}
    daily_values = []
    trades = []
    exit_counts = defaultdict(int)

    for i in range(len(trade_dates) - 1):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]

        # ========== 卖出检查 ==========
        codes_to_sell = []
        for code, pos in positions.items():
            sp = price_by_stock.get(code)
            if sp is None or t not in sp.index:
                codes_to_sell.append((code, 'data_missing', pos['buy_price']))
                continue
            close_t = sp.loc[t, 'close_price']
            if isinstance(close_t, pd.Series):
                close_t = close_t.iloc[0]
            pnl_pct = (close_t - pos['buy_price']) / pos['buy_price']
            if pnl_pct >= tp:
                codes_to_sell.append((code, 'take_profit', close_t))
            elif sl is not None and pnl_pct <= sl:
                codes_to_sell.append((code, 'stop_loss', close_t))
            elif pos['days_held'] >= max_hold:
                codes_to_sell.append((code, 'timeout', close_t))
            else:
                pos['days_held'] += 1

        for code, reason, sell_price in codes_to_sell:
            pos = positions[code]
            shares = pos['shares']
            sell_amount = shares * sell_price
            commission = sell_amount * COMMISSION_RATE
            cash += sell_amount - commission
            pnl = (sell_price - pos['buy_price']) * shares - \
                  (pos['buy_price'] * shares * COMMISSION_RATE) - commission
            trades.append({
                'code': code, 'buy_date': pos['buy_date'], 'sell_date': t,
                'buy_price': pos['buy_price'], 'sell_price': sell_price,
                'pnl': pnl, 'pnl_pct': pnl / (pos['buy_price'] * shares) * 100,
                'days_held': pos['days_held'], 'exit_reason': reason
            })
            exit_counts[reason] += 1
            del positions[code]

        # ========== 选股 ==========
        day_pool = pool_by_date.get(t)
        if day_pool is None or len(day_pool) == 0:
            pass
        else:
            top = day_pool.sort_values('s2_pred', ascending=False).head(N_PICK)
            picks = top['stock_code'].tolist()

            for code in picks:
                if code in positions:
                    continue
                if cash < POSITION_SIZE * 0.5:
                    break
                sp = price_by_stock.get(code)
                if sp is None or t_next not in sp.index:
                    continue
                open_price = sp.loc[t_next, 'open_price']
                if isinstance(open_price, pd.Series):
                    open_price = open_price.iloc[0]
                if open_price <= 0:
                    continue
                buy_amount = min(POSITION_SIZE, cash)
                shares = int(buy_amount / open_price / 100) * 100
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

        # 记录每日资产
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
            trades.append({
                'code': code, 'buy_date': pos['buy_date'], 'sell_date': t_last,
                'buy_price': pos['buy_price'], 'sell_price': sell_price,
                'pnl': pnl, 'pnl_pct': pnl / (pos['buy_price'] * shares) * 100,
                'days_held': pos['days_held'], 'exit_reason': 'force_close'
            })
            exit_counts['force_close'] += 1

    return daily_values, trades, exit_counts


def print_report(label, daily_values, trades, exit_counts, tp, sl, max_hold):
    print("\n" + "=" * 60)
    print("  %s" % label)
    sl_str = "%.0f%%" % (sl*100) if sl is not None else "None"
    print("  TP=%.0f%% / SL=%s / Hold=%d天 / 每日%d只" % (tp*100, sl_str, max_hold, N_PICK))
    print("=" * 60)

    if not trades:
        print("  No trades")
        return

    dv = pd.DataFrame(daily_values)
    tr = pd.DataFrame(trades)

    final_value = dv['value'].iloc[-1]
    total_return = (final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    n_days = len(dv)
    annual_return = ((final_value / INITIAL_CAPITAL) ** (252 / max(n_days, 1)) - 1) * 100

    dv['peak'] = dv['value'].cummax()
    dv['dd'] = (dv['value'] - dv['peak']) / dv['peak'] * 100
    max_dd = dv['dd'].min()

    total_trades = len(tr)
    win_trades = tr[tr['pnl'] > 0]
    win_rate = len(win_trades) / total_trades * 100
    avg_pnl_pct = tr['pnl_pct'].mean()
    avg_win = win_trades['pnl_pct'].mean() if len(win_trades) > 0 else 0
    avg_loss = tr[tr['pnl'] <= 0]['pnl_pct'].mean() if len(tr[tr['pnl'] <= 0]) > 0 else 0

    print("\n  资金曲线:")
    print("    初始资金: %s" % format(INITIAL_CAPITAL, ',.0f'))
    print("    期末资金: %s" % format(final_value, ',.0f'))
    print("    总收益率: %.2f%%" % total_return)
    print("    年化收益率: %.2f%%" % annual_return)
    print("    最大回撤: %.2f%%" % max_dd)

    print("\n  交易统计:")
    print("    总交易次数: %d" % total_trades)
    print("    胜率: %.1f%% (%d/%d)" % (win_rate, len(win_trades), total_trades))
    print("    平均每笔收益: %.2f%%" % avg_pnl_pct)
    print("    平均盈利: %.2f%%" % avg_win)
    print("    平均亏损: %.2f%%" % avg_loss)
    if avg_loss != 0:
        print("    盈亏比: %.2f" % abs(avg_win / avg_loss))

    print("\n  出场方式:")
    reason_cn = {
        'take_profit': '止盈(+%.0f%%)' % (tp * 100),
        'stop_loss': '止损(%s)' % sl_str,
        'timeout': '超时(%d天)' % max_hold,
        'force_close': '期末平仓',
        'data_missing': '数据缺失'
    }
    for reason, cnt in sorted(exit_counts.items()):
        pct = cnt / total_trades * 100
        print("    %s: %d次 (%.1f%%)" % (reason_cn.get(reason, reason), cnt, pct))

    # 月度收益
    tr['month'] = tr['sell_date'].str[:6]
    monthly = tr.groupby('month').agg(
        trades=('pnl', 'count'),
        total_pnl=('pnl', 'sum'),
        win_rate=('pnl', lambda x: (x > 0).mean() * 100)
    ).reset_index()

    print("\n  月度收益:")
    print("  %8s %6s %10s %6s" % ('月份', '交易数', '总盈亏', '胜率'))
    print("  " + "-" * 35)
    for _, r in monthly.iterrows():
        print("  %8s %6d %10s %5.1f%%" % (r['month'], int(r['trades']),
              format(r['total_pnl'], ',.0f'), r['win_rate']))

    return total_return, max_dd, win_rate


def run_random_baseline(pool_df, prices, tp, sl, max_hold):
    np.random.seed(42)
    trade_dates = sorted(prices['trade_date'].unique())
    trade_dates = [d for d in trade_dates if d >= '20250101']

    price_by_stock = {}
    for code, g in prices.groupby('stock_code'):
        price_by_stock[code] = g.set_index('trade_date')[['open_price', 'close_price']]

    all_codes_by_date = {}
    for d, g in pool_df.groupby('trade_date'):
        all_codes_by_date[d] = g['stock_code'].unique().tolist()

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
            if pnl_pct >= tp or (sl is not None and pnl_pct <= sl) or pos['days_held'] >= max_hold:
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

        # 随机选股
        available = all_codes_by_date.get(t, [])
        if len(available) >= N_PICK:
            picks = list(np.random.choice(available, N_PICK, replace=False))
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

    final_value = daily_values[-1]['value'] if daily_values else INITIAL_CAPITAL
    return (final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100


def run_random_baseline_full(prices, all_codes_by_date, trade_dates, tp, sl, max_hold):
    """全市场随机基线：从所有有价格数据的股票中随机选"""
    np.random.seed(42)
    price_by_stock = {}
    for code, g in prices.groupby('stock_code'):
        price_by_stock[code] = g.set_index('trade_date')[['open_price', 'close_price']]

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

        # 全市场随机选股
        codes = all_codes_by_date.get(t, [])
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
    print("  Backtest from Stock Pool CSV")
    print("  Commission: %.2f%% round-trip" % (COMMISSION_RATE * 2 * 100))
    print("=" * 70)

    # Load prices
    print("\n[Load prices]")
    t0 = time.time()
    prices = load_prices()
    print("  %d rows (%.1fs)" % (len(prices), time.time() - t0))

    # Define configs: (csv_path, tp, sl, max_hold, label)
    configs = [
        (os.path.join(SCRIPT_DIR, 'daily_stock_pool_2025_new11.csv'),
         0.08, None, 15, 'New Model (11 features) + TP8%/NoSL/Hold15'),
        (os.path.join(SCRIPT_DIR, 'daily_stock_pool_2025_old12.csv'),
         0.10, -0.20, 20, 'Old Model (12 features) + TP10%/SL-20%/Hold20'),
    ]

    trade_dates = sorted(prices['trade_date'].unique())
    trade_dates = [d for d in trade_dates if d >= '20250101']

    # Build full-market code pool
    all_codes = prices['stock_code'].unique().tolist()
    full_market_pool = {d: all_codes for d in trade_dates}

    results = []
    for csv_path, tp, sl, max_hold, label in configs:
        print("\n[Load pool] %s" % os.path.basename(csv_path))
        pool_df = load_pool(csv_path)
        print("  %d records, %d days" % (len(pool_df), pool_df['trade_date'].nunique()))

        dv, tr, ec = run_backtest(pool_df, prices, tp, sl, max_hold, label)
        ret, dd, wr = print_report(label, dv, tr, ec, tp, sl, max_hold)

        # Candidate pool random baseline (s1 filtered)
        cand_ret = run_random_baseline(pool_df, prices, tp, sl, max_hold)
        print("\n  Random (candidate pool): %.2f%%" % cand_ret)
        print("  Excess vs candidate: %+.2fpp" % (ret - cand_ret))

        # Full market random baseline
        full_ret = run_random_baseline_full(prices, full_market_pool, trade_dates, tp, sl, max_hold)
        print("  Random (full market): %.2f%%" % full_ret)
        print("  Excess vs full market: %+.2fpp" % (ret - full_ret))

        results.append((label, ret, dd, wr, cand_ret, full_ret))

    # Summary
    print("\n" + "=" * 85)
    print("  Summary")
    print("=" * 85)
    print("  %-44s %8s %8s %8s %10s %10s" % (
        'Config', 'Return', 'MaxDD', 'WinRate', 'vsCand', 'vsMarket'))
    print("  " + "-" * 82)
    for label, ret, dd, wr, cand_ret, full_ret in results:
        print("  %-44s %+7.2f%% %+7.2f%% %7.1f%% %+9.2fpp %+9.2fpp" % (
            label, ret, dd, wr, ret - cand_ret, ret - full_ret))

    print("\nDone!")


if __name__ == '__main__':
    main()
