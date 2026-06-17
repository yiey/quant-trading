"""
对比新旧模型选股池质量
计算每只选出的股票在15个交易日内的最大涨幅
"""
import os
import pandas as pd
import numpy as np
import pymysql
import time
import warnings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

warnings.filterwarnings('ignore')

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG as db_config
FORWARD_DAYS = 15


def get_conn():
    return pymysql.connect(host=db_config['host'], user=db_config['user'],
                           password=db_config['password'], database=db_config['database'],
                           port=db_config['port'], charset='utf8mb4',
                           cursorclass=pymysql.cursors.DictCursor)


def load_prices():
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("SELECT stock_code,trade_date,close_price FROM stock_daily_data WHERE trade_date>='20241201' AND trade_date<='20260420' AND close_price>0 ORDER BY stock_code,trade_date")
        df = pd.DataFrame(cur.fetchall())
    conn.close()
    df['stock_code'] = df['stock_code'].astype(str)
    df['trade_date'] = df['trade_date'].astype(str)
    df['close_price'] = df['close_price'].astype(float)
    return df


def calc_forward_max(prices):
    result = {}
    for code, grp in prices.groupby('stock_code'):
        g = grp.sort_values('trade_date').reset_index(drop=True)
        closes = g['close_price'].values
        dates = g['trade_date'].values
        for i in range(len(g) - FORWARD_DAYS):
            d = dates[i]
            max_ret = closes[i+1:i+1+FORWARD_DAYS].max() / closes[i] - 1
            if d not in result:
                result[d] = {}
            result[d][code] = max_ret
    return result


def evaluate_pool(pool_df, fwd_ret, label):
    records = []
    for _, row in pool_df.iterrows():
        date = row['trade_date']
        code = row['stock_code']
        ret = fwd_ret.get(date, {}).get(code)
        if ret is not None:
            records.append({
                'trade_date': date,
                'stock_code': code,
                'rank': row['rank'],
                's1_prob': row['s1_prob'],
                's2_pred': row['s2_pred'],
                'max_ret_15d': ret,
            })
    df = pd.DataFrame(records)
    return df


def main():
    print("="*70)
    print("  Compare Pool Quality: New(11) vs Old(12)")
    print("  Forward 15-day max return")
    print("="*70)

    # Load pools
    new_pool = pd.read_csv(os.path.join(SCRIPT_DIR, 'daily_stock_pool_2025_new11.csv'), dtype=str)
    old_pool = pd.read_csv(os.path.join(SCRIPT_DIR, 'daily_stock_pool_2025_old12.csv'), dtype=str)
    for df in [new_pool, old_pool]:
        df['rank'] = df['rank'].astype(int)
        df['s1_prob'] = df['s1_prob'].astype(float)
        df['s2_pred'] = df['s2_pred'].astype(float)

    print("\n  New pool: %d records, %d days" % (len(new_pool), new_pool['trade_date'].nunique()))
    print("  Old pool: %d records, %d days" % (len(old_pool), old_pool['trade_date'].nunique()))

    # Load prices
    print("\n[Load prices]")
    t0 = time.time()
    prices = load_prices()
    print("  %d rows (%.1fs)" % (len(prices), time.time()-t0))

    # Calc forward returns
    print("\n[Calculate forward max returns]")
    t0 = time.time()
    fwd_ret = calc_forward_max(prices)
    print("  %d dates (%.1fs)" % (len(fwd_ret), time.time()-t0))

    # Evaluate
    print("\n[Evaluate]")
    new_eval = evaluate_pool(new_pool, fwd_ret, "New(11)")
    old_eval = evaluate_pool(old_pool, fwd_ret, "Old(12)")

    # Overall comparison
    print("\n" + "="*75)
    print("  Overall Comparison (15-day max return)")
    print("="*75)
    print("  %-20s %8s %8s %8s %8s %8s %8s %8s" % (
        "Model", "Records", "AvgRet", "MedRet", "Win>0", "Win>5%", "Win>8%", "Win>10%"))
    print("  "+"-"*68)

    for label, df in [("New(11 features)", new_eval), ("Old(12 features)", old_eval)]:
        avg = df['max_ret_15d'].mean() * 100
        med = df['max_ret_15d'].median() * 100
        w0 = (df['max_ret_15d'] > 0).mean() * 100
        w5 = (df['max_ret_15d'] > 0.05).mean() * 100
        w8 = (df['max_ret_15d'] > 0.08).mean() * 100
        w10 = (df['max_ret_15d'] > 0.10).mean() * 100
        print("  %-20s %8d %7.2f%% %7.2f%% %7.1f%% %7.1f%% %7.1f%% %7.1f%%" % (
            label, len(df), avg, med, w0, w5, w8, w10))

    # Random baseline
    np.random.seed(42)
    all_dates = sorted(set(new_eval['trade_date'].unique()) & set(old_eval['trade_date'].unique()))
    rand_records = []
    for date in all_dates:
        available = list(fwd_ret.get(date, {}).keys())
        if len(available) >= 10:
            picks = np.random.choice(available, 10, replace=False)
            for code in picks:
                rand_records.append({'trade_date': date, 'max_ret_15d': fwd_ret[date][code]})
    rand_df = pd.DataFrame(rand_records)
    avg = rand_df['max_ret_15d'].mean() * 100
    med = rand_df['max_ret_15d'].median() * 100
    w0 = (rand_df['max_ret_15d'] > 0).mean() * 100
    w5 = (rand_df['max_ret_15d'] > 0.05).mean() * 100
    w8 = (rand_df['max_ret_15d'] > 0.08).mean() * 100
    w10 = (rand_df['max_ret_15d'] > 0.10).mean() * 100
    print("  %-20s %8d %7.2f%% %7.2f%% %7.1f%% %7.1f%% %7.1f%% %7.1f%%" % (
        "Random(10)", len(rand_df), avg, med, w0, w5, w8, w10))

    # Daily average comparison
    print("\n" + "="*75)
    print("  Daily Average Return (per day)")
    print("="*75)
    new_daily = new_eval.groupby('trade_date')['max_ret_15d'].mean()
    old_daily = old_eval.groupby('trade_date')['max_ret_15d'].mean()
    rand_daily = rand_df.groupby('trade_date')['max_ret_15d'].mean()

    print("  %-20s %8s %8s %8s" % ("Model", "AvgDaily", "MedDaily", "StdDaily"))
    print("  "+"-"*48)
    for label, s in [("New(11)", new_daily), ("Old(12)", old_daily), ("Random", rand_daily)]:
        print("  %-20s %7.2f%% %7.2f%% %7.2f%%" % (label, s.mean()*100, s.median()*100, s.std()*100))

    # Win rate: new vs old on same day
    print("\n" + "="*75)
    print("  Head-to-Head: New vs Old (same day, same rank)")
    print("="*75)
    new_by_key = {(r['trade_date'], r['rank']): r['max_ret_15d'] for _, r in new_eval.iterrows()}
    old_by_key = {(r['trade_date'], r['rank']): r['max_ret_15d'] for _, r in old_eval.iterrows()}
    common_keys = sorted(set(new_by_key.keys()) & set(old_by_key.keys()))

    new_wins = 0
    old_wins = 0
    ties = 0
    new_total = 0
    old_total = 0
    for key in common_keys:
        n = new_by_key[key]
        o = old_by_key[key]
        new_total += n
        old_total += o
        if n > o:
            new_wins += 1
        elif o > n:
            old_wins += 1
        else:
            ties += 1

    print("  Compared pairs: %d" % len(common_keys))
    print("  New wins: %d (%.1f%%)" % (new_wins, new_wins/len(common_keys)*100))
    print("  Old wins: %d (%.1f%%)" % (old_wins, old_wins/len(common_keys)*100))
    print("  Ties: %d (%.1f%%)" % (ties, ties/len(common_keys)*100))
    print("  New avg return: %.2f%%" % (new_total/len(common_keys)*100))
    print("  Old avg return: %.2f%%" % (old_total/len(common_keys)*100))

    # By rank tier
    print("\n" + "="*75)
    print("  By Rank Tier (Top1-10 vs 11-20 vs 21-30)")
    print("="*75)
    print("  %-12s %16s %16s %10s" % ("Rank", "New AvgRet", "Old AvgRet", "Diff"))
    print("  "+"-"*58)
    for tier_name, lo, hi in [("Top 1-10", 1, 10), ("Top 11-20", 11, 20), ("Top 21-30", 21, 30)]:
        n_sub = new_eval[(new_eval['rank'] >= lo) & (new_eval['rank'] <= hi)]['max_ret_15d']
        o_sub = old_eval[(old_eval['rank'] >= lo) & (old_eval['rank'] <= hi)]['max_ret_15d']
        n_avg = n_sub.mean() * 100
        o_avg = o_sub.mean() * 100
        print("  %-12s %15.2f%% %15.2f%% %+9.2f%%" % (tier_name, n_avg, o_avg, n_avg - o_avg))

    # Monthly breakdown
    print("\n" + "="*75)
    print("  Monthly Breakdown")
    print("="*75)
    new_eval['month'] = new_eval['trade_date'].str[:6]
    old_eval['month'] = old_eval['trade_date'].str[:6]
    new_monthly = new_eval.groupby('month')['max_ret_15d'].mean()
    old_monthly = old_eval.groupby('month')['max_ret_15d'].mean()
    all_months = sorted(set(list(new_monthly.index) + list(old_monthly.index)))

    print("  %-8s %12s %12s %12s %8s" % ("Month", "New AvgRet", "Old AvgRet", "Diff", "Winner"))
    print("  "+"-"*56)
    for month in all_months:
        n = new_monthly.get(month, 0) * 100
        o = old_monthly.get(month, 0) * 100
        diff = n - o
        winner = "New" if diff > 0 else ("Old" if diff < 0 else "Tie")
        print("  %-8s %+11.2f%% %+11.2f%% %+11.2f%% %8s" % (month, n, o, diff, winner))

    # Distribution comparison
    print("\n" + "="*75)
    print("  Return Distribution")
    print("="*75)
    bins = [(-999, -0.10), (-0.10, -0.05), (-0.05, 0), (0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 999)]
    bin_labels = ["<-10%", "-10~-5%", "-5~0%", "0~5%", "5~10%", "10~15%", "15~20%", ">20%"]
    print("  %-10s %10s %10s" % ("Range", "New", "Old"))
    print("  "+"-"*32)
    for (lo, hi), blabel in zip(bins, bin_labels):
        n_pct = ((new_eval['max_ret_15d'] >= lo) & (new_eval['max_ret_15d'] < hi)).mean() * 100
        o_pct = ((old_eval['max_ret_15d'] >= lo) & (old_eval['max_ret_15d'] < hi)).mean() * 100
        print("  %-10s %9.1f%% %9.1f%%" % (blabel, n_pct, o_pct))

    print("\nDone!")


if __name__ == '__main__':
    main()
