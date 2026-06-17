"""
回测引擎 — 从 stock_pool/backtest_from_pool.py 提取
"""

import pandas as pd
import numpy as np
from config import COMMISSION_RATE, INITIAL_CAPITAL, POSITION_SIZE, TOP_K


def run_backtest(pool_df, prices_df, tp, sl, max_hold):
    """
    运行回测

    pool_df: 选股池 DataFrame (trade_date, rank, stock_code, s1_prob, s2_pred)
    prices_df: 价格 DataFrame (stock_code, trade_date, open_price, close_price)
    tp: 止盈比例 (如 0.08 = 8%)
    sl: 止损比例 (如 -0.05 = -5%), None 表示无止损
    max_hold: 最大持有天数

    返回: (daily_values, trades, stats)
        daily_values: DataFrame(trade_date, total_value, daily_return)
        trades: DataFrame(trade_date, stock_code, buy_price, sell_price, pnl, exit_reason, days_held)
        stats: dict(total_return, max_drawdown, win_rate, total_trades)
    """
    # 构建价格字典
    price_dict = {}
    for _, row in prices_df.iterrows():
        key = (str(row['stock_code']), str(row['trade_date']))
        price_dict[key] = {
            'open': float(row['open_price']),
            'close': float(row['close_price']),
        }

    trade_dates = sorted(pool_df['trade_date'].unique())
    pool_by_date = pool_df.groupby('trade_date')

    capital = INITIAL_CAPITAL
    positions = {}  # stock_code -> {buy_date, buy_price, shares, days_held}
    daily_values = []
    trades = []
    total_value_history = []

    for i, date in enumerate(trade_dates):
        # 1. 检查持仓卖出
        to_sell = []
        for code, pos in positions.items():
            key = (code, date)
            if key not in price_dict:
                continue
            current_close = price_dict[key]['close']
            pnl = (current_close - pos['buy_price']) / pos['buy_price']
            pos['days_held'] += 1

            exit_reason = None
            if tp is not None and pnl >= tp:
                exit_reason = 'take_profit'
            elif sl is not None and pnl <= sl:
                exit_reason = 'stop_loss'
            elif pos['days_held'] >= max_hold:
                exit_reason = 'timeout'

            if exit_reason:
                sell_price = current_close
                proceeds = pos['shares'] * sell_price * (1 - COMMISSION_RATE)
                capital += proceeds
                trades.append({
                    'trade_date': date,
                    'stock_code': code,
                    'buy_price': pos['buy_price'],
                    'sell_price': sell_price,
                    'pnl': pnl,
                    'exit_reason': exit_reason,
                    'days_held': pos['days_held'],
                })
                to_sell.append(code)

        for code in to_sell:
            del positions[code]

        # 2. 买入新股票
        if date in pool_by_date.groups:
            day_pool = pool_by_date.get_group(date).sort_values('rank')
            bought = 0
            for _, row in day_pool.iterrows():
                if bought >= TOP_K:
                    break
                code = str(row['stock_code'])
                if code in positions:
                    continue
                buy_key = (code, date)
                # 用当天收盘价买入（实际应为T+1开盘价，这里简化）
                # 查找下一个交易日的开盘价
                next_date_idx = i + 1
                if next_date_idx >= len(trade_dates):
                    continue
                next_date = trade_dates[next_date_idx]
                next_key = (code, next_date)
                if next_key not in price_dict:
                    continue
                buy_price = price_dict[next_key]['open']
                if buy_price <= 0:
                    continue
                shares = int(POSITION_SIZE / buy_price / 100) * 100
                if shares <= 0:
                    continue
                cost = shares * buy_price * (1 + COMMISSION_RATE)
                if cost > capital:
                    continue
                capital -= cost
                positions[code] = {
                    'buy_date': next_date,
                    'buy_price': buy_price,
                    'shares': shares,
                    'days_held': 0,
                }
                bought += 1

        # 3. 计算当日总资产
        pos_value = 0
        for code, pos in positions.items():
            key = (code, date)
            if key in price_dict:
                pos_value += pos['shares'] * price_dict[key]['close']
            else:
                pos_value += pos['shares'] * pos['buy_price']

        total_value = capital + pos_value
        daily_values.append({
            'trade_date': date,
            'total_value': total_value,
            'cash': capital,
            'positions_value': pos_value,
            'n_positions': len(positions),
        })

    # 计算统计指标
    if not daily_values:
        return pd.DataFrame(), pd.DataFrame(), {}

    dv = pd.DataFrame(daily_values)
    dv['total_value'] = dv['total_value'].astype(float)
    dv['daily_return'] = dv['total_value'].pct_change()

    total_return = (dv['total_value'].iloc[-1] / INITIAL_CAPITAL - 1)

    # 最大回撤
    peak = dv['total_value'].cummax()
    drawdown = (dv['total_value'] - peak) / peak
    max_dd = drawdown.min()

    # 胜率
    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        win_rate = (trades_df['pnl'] > 0).mean()
    else:
        win_rate = 0

    stats = {
        'total_return': total_return,
        'max_drawdown': max_dd,
        'win_rate': win_rate,
        'total_trades': len(trades),
        'final_value': dv['total_value'].iloc[-1],
    }

    return dv, trades_df, stats
