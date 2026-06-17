"""
生成每日选股池（Top30）— 旧模型（12特征）
加载已训练好的s1和s2模型，输出2025年每日选股排名
"""
import os
import pickle
import pandas as pd
import numpy as np
import pymysql
import time
import warnings

warnings.filterwarnings('ignore')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG as db_config
EVAL_START = '20200101'
TOP_N = 30
S1_THRESHOLD = 0.5

S1_MODEL_PATH = os.path.join(PROJECT_DIR, 'low_point_model_train2024', 'low_point_model.pkl')
S2_MODEL_PATH = os.path.join(PROJECT_DIR, 'stage2_regression_model_old', 'stage2_regression.pkl')


def get_conn():
    return pymysql.connect(host=db_config['host'], user=db_config['user'],
                           password=db_config['password'], database=db_config['database'],
                           port=db_config['port'], charset='utf8mb4',
                           cursorclass=pymysql.cursors.DictCursor)


def load_model(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data['model'], data['scaler'], data['features']


def load_eval_data(s1_features, s2_features):
    conn = get_conn()
    all_feat = list(dict.fromkeys(s1_features + s2_features))
    fc = ','.join(['stock_code', 'trade_date'] + all_feat)
    with conn.cursor() as cur:
        cur.execute("SELECT %s FROM model_features_all_stocks WHERE trade_date>='%s'" % (fc, EVAL_START))
        feat_df = pd.DataFrame(cur.fetchall())
    conn.close()
    feat_df['stock_code'] = feat_df['stock_code'].astype(str)
    feat_df['trade_date'] = feat_df['trade_date'].astype(str)
    for f in all_feat:
        feat_df[f] = pd.to_numeric(feat_df[f], errors='coerce')
    return feat_df


def generate_pool(s1_model, s1_scaler, s1_features, s2_model, s2_scaler, s2_features, feat_df):
    fbd = {d: g for d, g in feat_df.groupby('trade_date')}
    all_records = []
    for date in sorted(fbd.keys()):
        df = fbd[date]
        if len(df) < TOP_N:
            continue
        X1 = df[s1_features].fillna(0).values
        df = df.copy()
        df['s1_prob'] = s1_model.predict_proba(s1_scaler.transform(X1))[:, 1]
        filt = df[df['s1_prob'] >= S1_THRESHOLD].copy()
        if len(filt) == 0:
            continue
        X2 = filt[s2_features].fillna(0).values
        filt['s2_pred'] = s2_model.predict(s2_scaler.transform(X2))
        ranked = filt.sort_values('s2_pred', ascending=False).head(TOP_N)
        ranked['rank'] = range(1, len(ranked) + 1)
        for _, row in ranked.iterrows():
            all_records.append({
                'trade_date': date,
                'rank': row['rank'],
                'stock_code': row['stock_code'],
                's1_prob': round(row['s1_prob'], 4),
                's2_pred': round(row['s2_pred'], 4),
            })
    return pd.DataFrame(all_records)


def main():
    print("=" * 70)
    print("  Generate Daily Stock Pool (Top30) - OLD MODEL (12 features)")
    print("  Load trained models, Output=2025+")
    print("=" * 70)

    # Load models
    print("\n[Load s1 model]")
    t0 = time.time()
    s1_model, s1_scaler, s1_features = load_model(S1_MODEL_PATH)
    print("  Features: %s (%.1fs)" % (s1_features, time.time() - t0))

    print("\n[Load s2 model - OLD 12 features]")
    t0 = time.time()
    s2_model, s2_scaler, s2_features = load_model(S2_MODEL_PATH)
    print("  Features: %s (%.1fs)" % (s2_features, time.time() - t0))

    # Load eval data
    print("\n[Load eval data]")
    t0 = time.time()
    feat_df = load_eval_data(s1_features, s2_features)
    dates = sorted(feat_df['trade_date'].unique())
    print("  %d rows, %d days (%.1fs)" % (len(feat_df), len(dates), time.time() - t0))
    print("  Date range: %s ~ %s" % (dates[0], dates[-1]))

    # Generate pool
    print("\n[Generate pool]")
    t0 = time.time()
    pool = generate_pool(s1_model, s1_scaler, s1_features, s2_model, s2_scaler, s2_features, feat_df)
    print("  %d records, %d days (%.1fs)" % (len(pool), pool['trade_date'].nunique(), time.time() - t0))

    # Save
    output_path = os.path.join(SCRIPT_DIR, 'daily_stock_pool_2025_old12.csv')
    pool.to_csv(output_path, index=False, encoding='utf-8-sig')
    print("\n  Saved to: %s" % output_path)

    # Stats
    print("\n[Stats]")
    print("  Total days: %d" % pool['trade_date'].nunique())
    print("  Avg stocks per day: %.1f" % pool.groupby('trade_date').size().mean())
    print("  Unique stocks: %d" % pool['stock_code'].nunique())
    print("  s1_prob range: %.4f ~ %.4f" % (pool['s1_prob'].min(), pool['s1_prob'].max()))
    print("  s2_pred range: %.4f ~ %.4f" % (pool['s2_pred'].min(), pool['s2_pred'].max()))

    # Sample
    print("\n[Sample: first 3 days]")
    for date in sorted(pool['trade_date'].unique())[:3]:
        day = pool[pool['trade_date'] == date].sort_values('rank')
        print("\n  %s (%d stocks):" % (date, len(day)))
        for _, row in day.head(10).iterrows():
            print("    #%2d  %s  s1=%.4f  s2=%.4f" % (row['rank'], row['stock_code'], row['s1_prob'], row['s2_pred']))
        if len(day) > 10:
            print("    ...")

    print("\nDone!")


if __name__ == '__main__':
    main()
