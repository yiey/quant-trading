"""
增量更新 model_features_all_stocks 特征表
用法: python update_features.py
前置条件: zeng.py 已更新 stock_daily_data
后置步骤: python daily_pick.py 生成选股池
"""

import pandas as pd
import numpy as np
import pymysql
import sys
import time
from datetime import datetime, timedelta

# ==================== 配置 ====================

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG

STOCK_DATA_TABLE = 'stock_daily_data'
FEATURE_TABLE = 'model_features_all_stocks'


def get_conn():
    return pymysql.connect(
        host=DB_CONFIG['host'], user=DB_CONFIG['user'],
        password=DB_CONFIG['password'], database=DB_CONFIG['database'],
        port=DB_CONFIG['port'], charset='utf8mb4',
        cursorclass=pymysql.cursors.DictCursor
    )


def safe_float(value):
    if pd.isna(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        if np.isinf(value) or np.isneginf(value):
            return None
        return float(value)
    return None


# ==================== 特征计算 ====================

def compute_features_for_stock(df):
    """计算单只股票的全部特征"""
    if len(df) < 30:
        return pd.DataFrame()

    df = df.copy().reset_index(drop=True)

    # 均线
    for n in [20, 30, 60, 120, 250]:
        df[f'MA{n}'] = df['close_price'].rolling(n, min_periods=n).mean()
        df[f'MA{n}_prev'] = df[f'MA{n}'].shift(1)
        df[f'ma{n}_direction'] = (df[f'MA{n}'] > df[f'MA{n}_prev']).astype(int)

    def count_rising(row):
        c = 0
        for n in [20, 30, 60, 120, 250]:
            if pd.notna(row.get(f'MA{n}')) and pd.notna(row.get(f'MA{n}_prev')):
                c += 1 if row[f'MA{n}'] > row[f'MA{n}_prev'] else 0
        return c

    df['rising_count'] = df.apply(count_rising, axis=1)
    df['ma_bullish'] = (df['MA20'] > df['MA60']).astype(int)

    # 偏离度
    df['bias_20'] = (df['close_price'] - df['MA20']) / df['MA20'] * 100
    df['bias_60'] = (df['close_price'] - df['MA60']) / df['MA60'] * 100

    # MACD
    ema12 = df['close_price'].ewm(span=12, adjust=False).mean()
    ema26 = df['close_price'].ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    df['macd_dif'] = dif
    df['macd_hist'] = dif - dea

    # RSI
    delta = df['close_price'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df['rsi_14'] = 100 - 100 / (1 + rs)

    # 动量
    df['momentum_20'] = df['close_price'].pct_change(20) * 100

    # 布林带
    boll_std = df['close_price'].rolling(20, min_periods=20).std()
    upper = df['MA20'] + 2 * boll_std
    lower = df['MA20'] - 2 * boll_std
    df['boll_position'] = (df['close_price'] - lower) / (upper - lower)
    df['boll_width'] = (upper - lower) / df['MA20']

    # KDJ
    low9 = df['low_price'].rolling(9, min_periods=9).min()
    high9 = df['high_price'].rolling(9, min_periods=9).max()
    df['kdj_k'] = (df['close_price'] - low9) / (high9 - low9) * 100

    # Williams %R
    high20 = df['high_price'].rolling(20, min_periods=20).max()
    low20 = df['low_price'].rolling(20, min_periods=20).min()
    df['williams_r'] = (high20 - df['close_price']) / (high20 - low20) * (-100)

    # 量比
    vol_ma20 = df['volume'].rolling(20, min_periods=20).mean()
    df['volume_ratio'] = df['volume'] / vol_ma20

    # 量价协同
    if 'price_change_pct' in df.columns:
        df['volume_price_synergy'] = df['price_change_pct'] * df['volume_ratio']
    else:
        df['volume_price_synergy'] = 0

    # OBV
    obv_vals = [0]
    for i in range(1, len(df)):
        if df.iloc[i]['close_price'] > df.iloc[i - 1]['close_price']:
            obv_vals.append(obv_vals[-1] + df.iloc[i]['volume'])
        elif df.iloc[i]['close_price'] < df.iloc[i - 1]['close_price']:
            obv_vals.append(obv_vals[-1] - df.iloc[i]['volume'])
        else:
            obv_vals.append(obv_vals[-1])
    df['obv'] = obv_vals

    obv_trend_list = []
    for i in range(len(df)):
        if i < 20:
            obv_trend_list.append(np.nan)
        else:
            recent = df['obv'].iloc[i - 19:i + 1].values
            up = sum(1 for j in range(1, len(recent)) if recent[j] > recent[j - 1])
            obv_trend_list.append(up / (len(recent) - 1))
    df['obv_trend'] = obv_trend_list

    # 振幅
    if 'pre_close_price' in df.columns:
        df['amplitude'] = (df['high_price'] - df['low_price']) / df['pre_close_price'] * 100
    else:
        df['amplitude'] = (df['high_price'] - df['low_price']) / df['close_price'].shift(1) * 100

    # 下影线
    df['lower_shadow'] = ((df['close_price'] - df['low_price']) /
                          (df['high_price'] - df['low_price'])).clip(0, 1)

    # ATR
    tr_list = []
    for i in range(len(df)):
        if i == 0:
            tr_list.append(df.iloc[i]['high_price'] - df.iloc[i]['low_price'])
        else:
            tr_list.append(max(
                df.iloc[i]['high_price'] - df.iloc[i]['low_price'],
                abs(df.iloc[i]['high_price'] - df.iloc[i - 1]['close_price']),
                abs(df.iloc[i]['low_price'] - df.iloc[i - 1]['close_price'])
            ))
    df['tr'] = tr_list
    df['atr_14'] = pd.Series(tr_list).rolling(14, min_periods=14).mean()

    # 连续下跌
    price_change = df['close_price'].diff()
    cd, cd_list = 0, [0]
    for i in range(1, len(df)):
        cd = cd + 1 if price_change.iloc[i] < 0 else 0
        cd_list.append(cd)
    df['consecutive_down'] = cd_list

    # 阳线
    df['is_positive'] = (df['close_price'] > df['open_price']).astype(int)

    # 市值分组
    def get_cap_group(mc):
        if pd.isna(mc) or mc < 300000:
            return 'micro'
        elif mc < 700000:
            return 'small'
        elif mc < 2000000:
            return 'mid'
        elif mc < 10000000:
            return 'large'
        return 'megacap'

    if 'total_market_value' in df.columns:
        df['market_cap_group'] = df['total_market_value'].apply(get_cap_group)
    else:
        df['market_cap_group'] = 'unknown'

    # 信号
    oversold, pvd, nvd, mares = [], [], [], []
    for i in range(len(df)):
        row = df.iloc[i]
        oversold.append(1 if (pd.notna(row.get('rsi_14')) and row['rsi_14'] < 30
                              and pd.notna(row.get('bias_20')) and row['bias_20'] < -5
                              and pd.notna(row.get('volume_ratio')) and row['volume_ratio'] > 1) else 0)

        if 'price_change_pct' in df.columns:
            pvd.append(1 if row.get('price_change_pct', 0) < 0 and row.get('volume_ratio', 1) < 0.8 else 0)
        else:
            pvd.append(0)

        nvd.append(1 if (pd.notna(row.get('amplitude')) and row['amplitude'] < 4
                         and row.get('volume_ratio', 1) < 0.8) else 0)

        mares.append(1 if row.get('rising_count', 0) >= 3 and row.get('ma_bullish', 0) == 1 else 0)

    df['oversold_signal'] = oversold
    df['price_down_volume_down'] = pvd
    df['narrow_volume_down'] = nvd
    df['ma_resonance'] = mares
    df['bottom_divergence'] = 0

    return df


FEATURE_COLS = [
    'stock_code', 'trade_date', 'rising_count',
    'MA20', 'MA30', 'MA60', 'MA120', 'MA250',
    'ma20_direction', 'ma60_direction', 'ma120_direction', 'ma250_direction',
    'ma_bullish', 'bias_20', 'bias_60', 'macd_dif', 'macd_hist',
    'rsi_14', 'momentum_20', 'boll_position', 'boll_width',
    'kdj_k', 'williams_r', 'volume_ratio', 'turnover_rate',
    'volume_price_synergy', 'obv', 'obv_trend', 'amplitude',
    'lower_shadow', 'atr_14', 'consecutive_down', 'is_positive',
    'pe', 'pb', 'market_cap', 'oversold_signal',
    'price_down_volume_down', 'narrow_volume_down',
    'ma_resonance', 'bottom_divergence', 'market_cap_group'
]


# ==================== 增量更新 ====================

def update_features():
    conn = get_conn()

    # 查特征表最新日期
    with conn.cursor() as cursor:
        cursor.execute(f"SELECT MAX(trade_date) AS d FROM {FEATURE_TABLE}")
        feat_latest = cursor.fetchone()['d']

    print(f"特征表最新日期: {feat_latest}")

    # 回退300天以保证滚动窗口计算准确
    if feat_latest:
        update_start = (datetime.strptime(feat_latest, '%Y%m%d') - timedelta(days=300)).strftime('%Y%m%d')
    else:
        with conn.cursor() as cursor:
            cursor.execute(f"SELECT MIN(trade_date) AS d FROM {STOCK_DATA_TABLE}")
            update_start = cursor.fetchone()['d']

    # 日线表最新日期
    with conn.cursor() as cursor:
        cursor.execute(f"SELECT MAX(trade_date) AS d FROM {STOCK_DATA_TABLE}")
        update_end = cursor.fetchone()['d']

    if not update_end:
        print("日线表无数据，先运行 zeng.py")
        conn.close()
        return False

    print(f"计算范围: {update_start} ~ {update_end}")

    # 找出有新数据的股票
    with conn.cursor() as cursor:
        if feat_latest:
            cursor.execute(f"""
                SELECT DISTINCT stock_code FROM {STOCK_DATA_TABLE}
                WHERE trade_date > %s
            """, (feat_latest,))
        else:
            cursor.execute(f"SELECT DISTINCT stock_code FROM {STOCK_DATA_TABLE}")
        stocks_to_update = [row['stock_code'] for row in cursor.fetchall()]

    print(f"需更新股票: {len(stocks_to_update)} 只")

    if not stocks_to_update:
        print("数据已是最新，无需更新")
        conn.close()
        return True

    insert_cols = FEATURE_COLS
    col_str = ', '.join(insert_cols)
    placeholders = ', '.join(['%s'] * len(insert_cols))

    total_inserted = 0
    batch_data = []
    batch_size = 500

    for idx, stock_code in enumerate(stocks_to_update):
        with conn.cursor() as cursor:
            cursor.execute(f"""
                SELECT trade_date, open_price, high_price, low_price, close_price,
                       volume, pre_close_price, price_change_pct, turnover_rate,
                       pe, pb, total_market_value
                FROM {STOCK_DATA_TABLE}
                WHERE stock_code = %s
                  AND trade_date >= %s
                  AND trade_date <= %s
                ORDER BY trade_date
            """, (stock_code, update_start, update_end))
            rows = cursor.fetchall()

        if len(rows) < 30:
            continue

        df = pd.DataFrame(rows)
        for col in ['open_price', 'high_price', 'low_price', 'close_price', 'volume',
                     'pre_close_price', 'price_change_pct', 'turnover_rate', 'pe', 'pb',
                     'total_market_value']:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        feat_df = compute_features_for_stock(df)
        if feat_df.empty:
            continue

        # 只取新增日期
        if feat_latest:
            feat_df = feat_df[feat_df['trade_date'] > feat_latest]

        for _, row in feat_df.iterrows():
            values = []
            for col in insert_cols:
                if col == 'stock_code':
                    values.append(stock_code)
                elif col == 'trade_date':
                    values.append(str(row['trade_date']))
                elif col == 'market_cap_group':
                    values.append(str(row.get('market_cap_group', 'unknown')))
                else:
                    values.append(safe_float(row.get(col)))
            batch_data.append(values)

        if len(batch_data) >= batch_size:
            try:
                with conn.cursor() as cursor:
                    cursor.executemany(
                        f"INSERT IGNORE INTO {FEATURE_TABLE} ({col_str}) VALUES ({placeholders})",
                        batch_data
                    )
                conn.commit()
                total_inserted += len(batch_data)
                batch_data = []
            except Exception as e:
                print(f"写入失败: {e}")
                batch_data = []
                conn.rollback()

        if (idx + 1) % 500 == 0:
            print(f"  进度: {idx + 1}/{len(stocks_to_update)}  已插入: {total_inserted}")

    # 剩余
    if batch_data:
        try:
            with conn.cursor() as cursor:
                cursor.executemany(
                    f"INSERT IGNORE INTO {FEATURE_TABLE} ({col_str}) VALUES ({placeholders})",
                    batch_data
                )
            conn.commit()
            total_inserted += len(batch_data)
        except Exception as e:
            print(f"写入失败: {e}")
            conn.rollback()

    conn.close()
    print(f"完成: 插入 {total_inserted} 条特征记录")
    return True


# ==================== 主流程 ====================

def main():
    print(f"增量特征更新  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 50)

    try:
        conn = get_conn()
        conn.close()
        print("数据库连接成功\n")
    except Exception as e:
        print(f"数据库连接失败: {e}")
        return

    success = update_features()

    if success:
        print("\n特征更新完成")
        print("下一步: python daily_pick.py 生成今日选股池")
    else:
        print("\n特征更新失败，请检查日志")


if __name__ == '__main__':
    main()
