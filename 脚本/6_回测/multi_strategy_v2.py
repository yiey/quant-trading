"""
多策略回测 v2
6种策略对比：固定10/15、动态仓位、移动止损、均线止损、组合
资金动态分配：每只金额 = 总资金 ÷ 最大持仓数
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

INITIAL_CAPITAL = 1_000_000
COMMISSION_RATE = 0.0015
DAILY_PICK = 6


def get_conn():
    return pymysql.connect(host=db_config['host'], user=db_config['user'],
                           password=db_config['password'], database=db_config['database'],
                           port=db_config['port'], charset='utf8mb4',
                           cursorclass=pymysql.cursors.DictCursor)


def load_prices():
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT stock_code,trade_date,open_price,high_price,close_price "
                    "FROM stock_daily_data WHERE trade_date>='20241201' AND trade_date<='20260509' "
                    "AND open_price>0 AND close_price>0")
        prices = pd.DataFrame(cur.fetchall())
    conn.close()
    for col in ['open_price', 'high_price', 'close_price']:
        prices[col] = prices[col].astype(float)
    prices['stock_code'] = prices['stock_code'].astype(str)
    prices['trade_date'] = prices['trade_date'].astype(str)
    return prices


def load_pool(csv_path):
    df = pd.read_csv(csv_path, dtype=str)
    df['rank'] = df['rank'].astype(int)
    df['s1_prob'] = df['s1_prob'].astype(float)
    df['s2_pred'] = df['s2_pred'].astype(float)
    return df


def compute_market_index(prices):
    daily_avg = prices.groupby('trade_date')['close_price'].mean().reset_index()
    daily_avg.columns = ['trade_date', 'market_avg']
    daily_avg = daily_avg.sort_values('trade_date').reset_index(drop=True)
    daily_avg['ma10'] = daily_avg['market_avg'].rolling(10, min_periods=1).mean()
    return daily_avg.set_index('trade_date')


def compute_stock_ma20(prices):
    """计算每只股票的MA20"""
    result = {}
    for code, g in prices.groupby('stock_code'):
        g = g.sort_values('trade_date')
        ma20 = g['close_price'].rolling(20, min_periods=1).mean()
        for idx, row in g.iterrows():
            result[(code, row['trade_date'])] = ma20.loc[idx]
    return result


def run_backtest(pool_df, price_by_stock, trade_dates, pool_by_date,
                 market_idx, stock_ma20, params):
    """
    通用回测引擎
    params:
        max_positions: int or 'dynamic'
        tp_pct: float
        stop_mode: 'fixed' | 'trailing' | 'ma20'
        sl_pct: float (for fixed stop)
        trailing_pct: float (for trailing stop, e.g. -0.10)
        max_hold: int
    """
    max_pos = params['max_positions']
    tp_pct = params['tp_pct']
    stop_mode = params['stop_mode']
    sl_pct = params.get('sl_pct', None)
    trailing_pct = params.get('trailing_pct', None)
    max_hold = params['max_hold']

    cash = float(INITIAL_CAPITAL)
    positions = {}
    daily_values = []
    trades = []
    pending_sells = []

    def get_max_pos(current_date):
        if max_pos != 'dynamic':
            return max_pos
        mi = market_idx.loc[current_date] if current_date in market_idx.index else None
        if mi is None:
            return 10
        return 15 if mi['market_avg'] > mi['ma10'] else 5

    def get_position_size(current_date):
        mp = get_max_pos(current_date)
        return INITIAL_CAPITAL / mp

    for i in range(len(trade_dates) - 1):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]

        # Execute pending sells
        for code, shares_to_sell in pending_sells:
            if code not in positions:
                continue
            pos = positions[code]
            sp = price_by_stock.get(code)
            if sp is None or t not in sp.index:
                continue
            sell_price = sp.loc[t, 'open_price']
            if isinstance(sell_price, pd.Series):
                sell_price = sell_price.iloc[0]
            actual_sell = min(shares_to_sell, pos['current_shares'])
            if actual_sell <= 0:
                continue
            cash += actual_sell * sell_price * (1 - COMMISSION_RATE)
            pnl = (sell_price - pos['buy_price']) * actual_sell
            trades.append({'pnl': pnl, 'days_held': pos['days_held']})
            pos['current_shares'] -= actual_sell
            if pos['current_shares'] <= 0:
                del positions[code]
        pending_sells = []

        # Check sell conditions
        for code, pos in list(positions.items()):
            sp = price_by_stock.get(code)
            if sp is None or t not in sp.index:
                pending_sells.append((code, pos['current_shares']))
                continue
            close_t = sp.loc[t, 'close_price']
            high_t = sp.loc[t, 'high_price']
            if isinstance(close_t, pd.Series):
                close_t = close_t.iloc[0]
            if isinstance(high_t, pd.Series):
                high_t = high_t.iloc[0]

            pnl_high = (high_t - pos['buy_price']) / pos['buy_price']
            pnl_close = (close_t - pos['buy_price']) / pos['buy_price']

            should_sell = False

            # Take profit (high price)
            if tp_pct and pnl_high >= tp_pct:
                should_sell = True

            # Stop loss
            if not should_sell:
                if stop_mode == 'fixed' and sl_pct and pnl_close <= sl_pct:
                    should_sell = True
                elif stop_mode == 'trailing':
                    # Update high water mark
                    if close_t > pos.get('high_water_mark', pos['buy_price']):
                        pos['high_water_mark'] = close_t
                    hwm = pos.get('high_water_mark', pos['buy_price'])
                    if hwm > 0 and (close_t - hwm) / hwm <= trailing_pct:
                        should_sell = True
                elif stop_mode == 'ma20':
                    ma20 = stock_ma20.get((code, t))
                    if ma20 is not None and close_t < ma20:
                        should_sell = True

            # Timeout
            if not should_sell and pos['days_held'] >= max_hold:
                should_sell = True

            if should_sell:
                pending_sells.append((code, pos['current_shares']))
            else:
                pos['days_held'] += 1

        # Buy
        cur_max = get_max_pos(t)
        n_slots = cur_max - len(positions)
        pos_size = get_position_size(t)
        if n_slots > 0:
            day_pool = pool_by_date.get(t)
            if day_pool is not None and len(day_pool) > 0:
                available = day_pool[~day_pool['stock_code'].isin(positions.keys())]
                picks = available.head(min(DAILY_PICK, n_slots))
                for _, row in picks.iterrows():
                    code = row['stock_code']
                    if code in positions or cash < pos_size * 0.3:
                        break
                    sp = price_by_stock.get(code)
                    if sp is None or t_next not in sp.index:
                        continue
                    open_price = sp.loc[t_next, 'open_price']
                    if isinstance(open_price, pd.Series):
                        open_price = open_price.iloc[0]
                    if open_price <= 0:
                        continue
                    shares = int(min(pos_size, cash) / open_price / 100) * 100
                    if shares <= 0:
                        continue
                    cost = shares * open_price * (1 + COMMISSION_RATE)
                    if cost > cash:
                        continue
                    cash -= cost
                    positions[code] = {
                        'buy_price': open_price,
                        'initial_shares': shares,
                        'current_shares': shares,
                        'buy_date': t_next,
                        'days_held': 1,
                        'high_water_mark': open_price,
                    }

        # Daily value
        total_value = cash
        for code, pos in positions.items():
            sp = price_by_stock.get(code)
            if sp is not None and t in sp.index:
                cp = sp.loc[t, 'close_price']
                if isinstance(cp, pd.Series):
                    cp = cp.iloc[0]
                total_value += pos['current_shares'] * cp
            else:
                total_value += pos['current_shares'] * pos['buy_price']
        daily_values.append({'date': t, 'value': total_value, 'n_pos': len(positions)})

    # Force close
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
            cash += pos['current_shares'] * sell_price * (1 - COMMISSION_RATE)

    # Stats
    dv = pd.DataFrame(daily_values)
    tr = pd.DataFrame(trades) if trades else pd.DataFrame()
    final_value = dv['value'].iloc[-1]
    total_return = (final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    n_days = len(dv)
    annual_return = ((final_value / INITIAL_CAPITAL) ** (252 / max(n_days, 1)) - 1) * 100
    dv['peak'] = dv['value'].cummax()
    max_dd = ((dv['value'] - dv['peak']) / dv['peak'] * 100).min()
    win_rate = (tr['pnl'] > 0).mean() * 100 if len(tr) > 0 else 0
    avg_win = tr[tr['pnl'] > 0]['pnl'].mean() if len(tr[tr['pnl'] > 0]) > 0 else 0
    avg_loss = tr[tr['pnl'] <= 0]['pnl'].mean() if len(tr[tr['pnl'] <= 0]) > 0 else 0
    profit_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
    avg_hold = tr['days_held'].mean() if len(tr) > 0 else 0
    avg_pos = dv['n_pos'].mean()
    utilization = avg_pos / 10 * 100  # rough estimate

    # Sharpe
    dv['daily_ret'] = dv['value'].pct_change()
    sharpe = (dv['daily_ret'].mean() / dv['daily_ret'].std() * np.sqrt(252)) if dv['daily_ret'].std() > 0 else 0

    # Monthly win rate
    dv['month'] = dv['date'].str[:6]
    monthly = dv.groupby('month').apply(
        lambda g: (g['value'].iloc[-1] / g['value'].iloc[0] - 1) * 100)
    monthly_win_rate = (monthly > 0).mean() * 100

    return {
        'total_return': total_return,
        'annual_return': annual_return,
        'max_dd': max_dd,
        'win_rate': win_rate,
        'profit_ratio': profit_ratio,
        'trades': len(tr),
        'avg_hold': avg_hold,
        'avg_pos': avg_pos,
        'sharpe': sharpe,
        'monthly_win_rate': monthly_win_rate,
    }


def main():
    print("=" * 80)
    print("  Multi-Strategy Backtest v2")
    print("  6 strategies, dynamic capital allocation")
    print("=" * 80)

    print("\n[Load data]")
    t0 = time.time()
    prices = load_prices()
    pool_path = os.path.join(SCRIPT_DIR, 'daily_stock_pool_2025_new11.csv')
    pool_df = load_pool(pool_path)
    market_idx = compute_market_index(prices)
    print("  Prices: %d, Pool: %d records (%.1fs)" % (
        len(prices), len(pool_df), time.time() - t0))

    print("[Compute stock MA20]")
    t0 = time.time()
    stock_ma20 = compute_stock_ma20(prices)
    print("  Done (%.1fs)" % (time.time() - t0))

    trade_dates = sorted(prices['trade_date'].unique())
    trade_dates = [d for d in trade_dates if d >= '20250101']
    price_by_stock = {}
    for code, g in prices.groupby('stock_code'):
        price_by_stock[code] = g.set_index('trade_date')[['open_price', 'high_price', 'close_price']]
    pool_by_date = {d: g for d, g in pool_df.groupby('trade_date')}

    # Define strategies
    strategies = [
        {
            'name': 'A: Fixed-10 + TP12% + SL-15% + Hold15',
            'desc': '固定10只，常规止盈止损',
            'params': {
                'max_positions': 10, 'tp_pct': 0.12,
                'stop_mode': 'fixed', 'sl_pct': -0.15, 'max_hold': 15,
            }
        },
        {
            'name': 'B: Fixed-15 + TP12% + SL-15% + Hold15',
            'desc': '固定15只，常规止盈止损',
            'params': {
                'max_positions': 15, 'tp_pct': 0.12,
                'stop_mode': 'fixed', 'sl_pct': -0.15, 'max_hold': 15,
            }
        },
        {
            'name': 'C: Dynamic-5/15 + TP12% + SL-15% + Hold15',
            'desc': '动态仓位，常规止盈止损',
            'params': {
                'max_positions': 'dynamic', 'tp_pct': 0.12,
                'stop_mode': 'fixed', 'sl_pct': -0.15, 'max_hold': 15,
            }
        },
        {
            'name': 'D: Fixed-15 + TP12% + Trailing-10% + Hold20',
            'desc': '固定15只，移动止损',
            'params': {
                'max_positions': 15, 'tp_pct': 0.12,
                'stop_mode': 'trailing', 'trailing_pct': -0.10, 'max_hold': 20,
            }
        },
        {
            'name': 'E: Fixed-15 + TP12% + MA20 Stop + Hold20',
            'desc': '固定15只，均线止损',
            'params': {
                'max_positions': 15, 'tp_pct': 0.12,
                'stop_mode': 'ma20', 'max_hold': 20,
            }
        },
        {
            'name': 'F: Dynamic-5/15 + TP12% + Trailing-10% + Hold20',
            'desc': '动态仓位 + 移动止损',
            'params': {
                'max_positions': 'dynamic', 'tp_pct': 0.12,
                'stop_mode': 'trailing', 'trailing_pct': -0.10, 'max_hold': 20,
            }
        },
    ]

    # Run all
    results = []
    for strat in strategies:
        print("\n[Running] %s" % strat['name'])
        t0 = time.time()
        r = run_backtest(pool_df, price_by_stock, trade_dates, pool_by_date,
                         market_idx, stock_ma20, strat['params'])
        r['name'] = strat['name']
        r['desc'] = strat['desc']
        r['time'] = time.time() - t0
        results.append(r)
        print("  Return: %+.2f%%  MaxDD: %.2f%%  WinRate: %.1f%%  Trades: %d (%.1fs)" % (
            r['total_return'], r['max_dd'], r['win_rate'], r['trades'], r['time']))

    # Summary
    print("\n" + "=" * 120)
    print("  SUMMARY")
    print("=" * 120)
    print("  %-55s %8s %8s %8s %7s %6s %7s %7s %6s" % (
        'Strategy', 'Return', 'Annual', 'MaxDD', 'WinR', 'P/L', 'Trades', 'AvgPos', 'Sharpe'))
    print("  " + "-" * 117)
    for r in results:
        print("  %-55s %+7.2f%% %+7.2f%% %+7.2f%% %6.1f%% %5.2f %6d %6.1f %5.2f" % (
            r['name'], r['total_return'], r['annual_return'], r['max_dd'],
            r['win_rate'], r['profit_ratio'], r['trades'], r['avg_pos'], r['sharpe']))

    # Score ranking
    print("\n  Risk-Adjusted Ranking (Return / |MaxDD|):")
    print("  " + "-" * 70)
    for r in sorted(results, key=lambda x: x['total_return'] / max(abs(x['max_dd']), 1), reverse=True):
        score = r['total_return'] / max(abs(r['max_dd']), 1)
        print("  %-55s Score: %.2f" % (r['name'], score))

    print("\nDone!")


if __name__ == '__main__':
    main()
