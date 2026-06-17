"""
高级回测引擎 — 交易规则：决定买入/卖出均用下一交易日开盘价执行
支持动态仓位/移动止损/MA止损/分批止盈
"""

import pandas as pd
import numpy as np


def compute_ma(prices_df, window=20):
    return prices_df.groupby('stock_code')['close_price'].transform(
        lambda x: x.astype(float).rolling(window, min_periods=1).mean()
    )


def compute_market_ma10(prices_df):
    market_avg = prices_df.groupby('trade_date')['close_price'].mean().reset_index()
    market_avg.columns = ['trade_date', 'market_avg']
    market_avg['market_ma10'] = market_avg['market_avg'].astype(float).rolling(10, min_periods=1).mean()
    return market_avg


def run_advanced_backtest(
    pool_df, prices_df,
    tp_pct=0.12, sl_pct=-0.15, max_hold=15,
    max_positions=10,
    stop_mode='fixed',
    trailing_pct=0.10,
    position_mode='fixed',
    daily_pick=6,
    batch_tp_tiers=None,
    batch_ma_exit=False,
    batch_timeout=30,
):
    """
    回测引擎

    交易规则（与报告对齐）：
    - 决定卖出：当天 T 收盘价判断 TP/SL/hold 条件
    - 执行卖出：T+1 开盘价
    - 决定买入：当天 T 从选股池取
    - 执行买入：T+1 开盘价
    - 买卖都在 T+1 执行，不冲突（先卖后买）
    """
    prices_df = prices_df.copy()
    for col in ['close_price', 'open_price', 'high_price']:
        if col in prices_df.columns:
            prices_df[col] = prices_df[col].astype(float)
    if 'high_price' not in prices_df.columns:
        prices_df['high_price'] = prices_df['close_price']

    prices_df['ma20'] = compute_ma(prices_df, 20)
    market_ma = compute_market_ma10(prices_df)

    price_idx = {}
    for _, r in prices_df.iterrows():
        key = (str(r['stock_code']), str(r['trade_date']))
        price_idx[key] = {
            'open': float(r['open_price']),
            'close': float(r['close_price']),
            'high': float(r['high_price']),
            'ma20': float(r['ma20']) if not pd.isna(r['ma20']) else 0.0,
        }

    market_ma_dict = dict(zip(market_ma['trade_date'].astype(str), market_ma['market_ma10']))

    trade_dates = sorted(pool_df['trade_date'].unique())
    pool_by_date = pool_df.groupby('trade_date')

    capital = 1_000_000.0
    positions = {}
    daily_values = []
    trades = []

    # 挂单队列：明天要执行的买卖
    pending_sells = []   # [(code, reason), ...]
    pending_buys = []    # [(code, rank), ...]

    for i in range(len(trade_dates) - 1):
        t = trade_dates[i]
        t_next = trade_dates[i + 1]

        # ── 0. 动态仓位 ──
        if position_mode == 'dynamic' and max_positions == 'dynamic':
            mma = market_ma_dict.get(t, None)
            if mma is not None:
                day_prices = prices_df[prices_df['trade_date'] == t]
                if not day_prices.empty:
                    mkt_avg = day_prices['close_price'].mean()
                    cur_max_pos = 15 if mkt_avg > mma else 5
                else:
                    cur_max_pos = 10
            else:
                cur_max_pos = 10
        else:
            cur_max_pos = max_positions if isinstance(max_positions, int) else 10

        pos_size = 1_000_000.0 / cur_max_pos

        # ── 1. 执行昨天的挂单（T+1 开盘价）──
        # 先卖
        for code, reason in pending_sells:
            if code not in positions:
                continue
            pos = positions[code]
            open_next = price_idx.get((code, t), {}).get('open')
            if open_next is None or open_next <= 0:
                open_next = pos['buy_price']  # fallback
            shares = pos['shares']
            proceeds = shares * open_next * (1 - 0.0015)
            capital += proceeds
            pnl_pct = (open_next - pos['buy_price']) / pos['buy_price']
            trades.append({
                'trade_date': t, 'stock_code': code,
                'buy_price': pos['buy_price'], 'sell_price': open_next,
                'pnl': pnl_pct, 'exit_reason': reason,
                'days_held': pos['days_held'],
            })
            del positions[code]
        pending_sells = []

        # 后买
        for code, _ in pending_buys:
            if code in positions:
                continue
            if len(positions) >= cur_max_pos:
                break
            open_next = price_idx.get((code, t), {}).get('open')
            if open_next is None or open_next <= 0:
                continue
            buy_amount = min(pos_size, capital)
            shares = int(buy_amount / open_next / 100) * 100
            if shares <= 0:
                continue
            cost = shares * open_next * (1 + 0.0015)
            if cost > capital:
                continue
            capital -= cost
            positions[code] = {
                'buy_date': t, 'buy_price': open_next,
                'shares': shares, 'initial_shares': shares,
                'days_held': 1,
                'high_watermark': open_next,
                'tp_triggered': set(),
            }
        pending_buys = []

        # ── 2. 今天收盘后：做决策 ──
        # 卖出决策
        for code, pos in list(positions.items()):
            cur = price_idx.get((code, t))
            if cur is None:
                pending_sells.append((code, 'data_missing'))
                continue

            close_t = cur['close']
            pnl_pct = (close_t - pos['buy_price']) / pos['buy_price']
            pos['days_held'] += 1
            pos['high_watermark'] = max(pos['high_watermark'], close_t)

            if batch_tp_tiers:
                # 分批止盈
                for tier_trigger, tier_sell_pct in batch_tp_tiers:
                    if tier_trigger not in pos.get('tp_triggered', set()):
                        if close_t >= pos['buy_price'] * (1 + tier_trigger):
                            if 'tp_triggered' not in pos:
                                pos['tp_triggered'] = set()
                            pos['tp_triggered'].add(tier_trigger)
                            sell_shares = int(pos['initial_shares'] * tier_sell_pct / 100) * 100
                            if sell_shares > 0 and sell_shares <= pos['shares']:
                                # 分批止盈也用 T+1 开盘价
                                open_next = price_idx.get((code, t_next), {}).get('open', close_t)
                                proceeds = sell_shares * open_next * (1 - 0.0015)
                                capital += proceeds
                                pos['shares'] -= sell_shares
                                trades.append({
                                    'trade_date': t_next, 'stock_code': code,
                                    'buy_price': pos['buy_price'], 'sell_price': open_next,
                                    'pnl': (open_next - pos['buy_price']) / pos['buy_price'],
                                    'exit_reason': f'batch_tp_{int(tier_trigger*100)}%',
                                    'days_held': pos['days_held'],
                                })
                            if pos['shares'] <= 0:
                                if code in positions:
                                    del positions[code]
                            break

                if code not in positions:
                    continue

                if batch_ma_exit and pos.get('tp_triggered'):
                    if close_t < cur['ma20'] and cur['ma20'] > 0:
                        pending_sells.append((code, 'batch_ma_exit'))

                if code in positions and code not in [c for c, _ in pending_sells]:
                    if pos['days_held'] >= batch_timeout and not pos.get('tp_triggered'):
                        pending_sells.append((code, 'batch_timeout'))
            else:
                # 普通模式
                exit_reason = None
                if tp_pct and pnl_pct >= tp_pct:
                    exit_reason = 'take_profit'
                elif stop_mode == 'fixed' and sl_pct is not None and pnl_pct <= sl_pct:
                    exit_reason = 'stop_loss'
                elif stop_mode == 'trailing':
                    dd = (close_t - pos['high_watermark']) / pos['high_watermark']
                    if dd <= -trailing_pct:
                        exit_reason = 'trailing_stop'
                elif stop_mode == 'ma20':
                    if close_t < cur['ma20'] and cur['ma20'] > 0:
                        exit_reason = 'ma20_stop'
                elif pos['days_held'] >= max_hold:
                    exit_reason = 'timeout'

                if exit_reason:
                    pending_sells.append((code, exit_reason))

        # 买入决策
        if t in pool_by_date.groups:
            day_pool = pool_by_date.get_group(t).sort_values('rank')
            for _, row in day_pool.iterrows():
                if len(pending_buys) >= daily_pick:
                    break
                code = str(row['stock_code'])
                if code in positions or code in [c for c, _ in pending_buys]:
                    continue
                pending_buys.append((code, row['rank']))

        # ── 3. 记录每日资产 ──
        pos_value = sum(
            pos['shares'] * price_idx.get((code, t), {}).get('close', pos['buy_price'])
            for code, pos in positions.items()
        )
        daily_values.append({
            'trade_date': t, 'total_value': capital + pos_value,
            'cash': capital, 'positions_value': pos_value,
            'n_positions': len(positions),
        })

    # ── 期末平仓 ──
    if positions:
        t_last = trade_dates[-1]
        for code, pos in list(positions.items()):
            cur = price_idx.get((code, t_last))
            sell_price = cur['close'] if cur else pos['buy_price']
            shares = pos['shares']
            proceeds = shares * sell_price * (1 - 0.0015)
            capital += proceeds
            trades.append({
                'trade_date': t_last, 'stock_code': code,
                'buy_price': pos['buy_price'], 'sell_price': sell_price,
                'pnl': (sell_price - pos['buy_price']) / pos['buy_price'],
                'exit_reason': 'force_close', 'days_held': pos['days_held'],
            })
        positions.clear()

    if daily_values:
        daily_values[-1]['total_value'] = capital

    # ── 统计 ──
    if not daily_values:
        return pd.DataFrame(), pd.DataFrame(), {}

    dv = pd.DataFrame(daily_values)
    total_return = dv['total_value'].iloc[-1] / 1_000_000 - 1
    peak = dv['total_value'].cummax()
    max_dd = ((dv['total_value'] - peak) / peak).min()

    trades_df = pd.DataFrame(trades)
    win_rate = (trades_df['pnl'] > 0).mean() if not trades_df.empty else 0

    days = len(trade_dates)
    annual = (1 + total_return) ** (252 / max(days, 1)) - 1
    dv['daily_ret'] = dv['total_value'].pct_change()
    sharpe = (dv['daily_ret'].mean() / dv['daily_ret'].std() * np.sqrt(252)
              if dv['daily_ret'].std() > 0 else 0)

    stats = {
        'total_return': total_return,
        'annual_return': annual,
        'max_drawdown': max_dd,
        'win_rate': win_rate,
        'total_trades': len(trades_df),
        'final_value': dv['total_value'].iloc[-1],
        'sharpe': sharpe,
        'avg_positions': dv['n_positions'].mean(),
    }

    return dv, trades_df, stats
