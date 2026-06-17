"""
数据库查询封装
"""

import pymysql
import pandas as pd
import streamlit as st
from config import DB_CONFIG


def get_conn():
    """获取数据库连接"""
    return pymysql.connect(
        host=DB_CONFIG['host'],
        user=DB_CONFIG['user'],
        password=DB_CONFIG['password'],
        database=DB_CONFIG['database'],
        port=DB_CONFIG['port'],
        charset=DB_CONFIG['charset'],
        cursorclass=pymysql.cursors.Cursor,
    )


@st.cache_data(ttl=3600)
def query_df(sql, params=None):
    """执行 SQL 返回 DataFrame，结果缓存 1 小时"""
    conn = get_conn()
    try:
        return pd.read_sql(sql, conn, params=params)
    finally:
        conn.close()


def get_latest_trade_date():
    """获取最新交易日"""
    df = query_df("SELECT MAX(trade_date) AS d FROM stock_daily_data")
    return str(df['d'].iloc[0])


def get_stock_daily(stock_code, start_date=None, end_date=None):
    """获取某只股票的日线数据"""
    sql = """
        SELECT stock_code, stock_name, trade_date,
               open_price, high_price, low_price, close_price,
               volume, turnover, turnover_rate, price_change_pct
        FROM stock_daily_data
        WHERE stock_code = %s
    """
    params = [stock_code]
    if start_date:
        sql += " AND trade_date >= %s"
        params.append(start_date)
    if end_date:
        sql += " AND trade_date <= %s"
        params.append(end_date)
    sql += " ORDER BY trade_date"
    return query_df(sql, params)


def get_stock_info(stock_code):
    """获取股票基本信息"""
    sql = """
        SELECT stock_code, stock_name, industry, region, list_date
        FROM stock_daily_data
        WHERE stock_code = %s
        ORDER BY trade_date DESC
        LIMIT 1
    """
    return query_df(sql, [stock_code])


def get_stock_features(stock_code, trade_date):
    """获取某只股票某天的特征值"""
    sql = """
        SELECT * FROM model_features_all_stocks
        WHERE stock_code = %s AND trade_date = %s
    """
    return query_df(sql, [stock_code, trade_date])


def get_features_for_date(trade_date):
    """获取某天所有股票的特征数据"""
    sql = """
        SELECT * FROM model_features_all_stocks
        WHERE trade_date = %s
    """
    return query_df(sql, [trade_date])


def get_all_trade_dates():
    """获取所有交易日列表"""
    sql = """
        SELECT DISTINCT trade_date FROM stock_daily_data
        ORDER BY trade_date DESC
    """
    df = query_df(sql)
    return df['trade_date'].tolist()


def get_pool_dates():
    """获取选股池中所有日期"""
    from config import POOL_NEW_CSV
    import os
    if os.path.exists(POOL_NEW_CSV):
        df = pd.read_csv(POOL_NEW_CSV, dtype=str)
        return sorted(df['trade_date'].unique().tolist(), reverse=True)
    return []


@st.cache_data(ttl=3600)
def get_s1_feature_stats():
    """
    计算 S1 6个特征的全局均值和标准差（全表统计）。
    用于雷达图 Z-score 归一化，让不同量纲的特征可比较。
    返回: {feature_name: {'mean': float, 'std': float}, ...}
    """
    features = ['rising_count', 'boll_width', 'lower_shadow',
                'consecutive_down', 'ma_bullish', 'kdj_k']
    col_exprs = ', '.join([
        f'AVG({f}) AS {f}_mean, STD({f}) AS {f}_std' for f in features
    ])
    df = query_df(f"SELECT {col_exprs} FROM model_features_all_stocks")
    if df.empty:
        return None
    row = df.iloc[0]
    stats = {}
    for f in features:
        mean_val = row[f'{f}_mean']
        std_val = row[f'{f}_std']
        stats[f] = {
            'mean': 0.0 if pd.isna(mean_val) else float(mean_val),
            'std': 1.0 if pd.isna(std_val) or float(std_val) <= 0 else float(std_val),
        }
    return stats
