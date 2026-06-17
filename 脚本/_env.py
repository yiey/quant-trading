"""
共享数据库配置 — 从环境变量读取，避免密码硬编码在代码中。

用法:
    from _env import DB_CONFIG, GM_TOKEN

环境变量:
    STOCK_DB_HOST     默认 10.22.90.197
    STOCK_DB_PORT     默认 3306
    STOCK_DB_USER     默认 stock_user
    STOCK_DB_PASSWORD 默认 123456
    STOCK_DB_NAME     默认 stock_data
    GM_TOKEN          默认空（掘金量化）
"""
import os

DB_CONFIG = {
    'host': os.environ.get('STOCK_DB_HOST', '10.22.90.197'),
    'port': int(os.environ.get('STOCK_DB_PORT', '3306')),
    'user': os.environ.get('STOCK_DB_USER', 'stock_user'),
    'password': os.environ.get('STOCK_DB_PASSWORD', '123456'),
    'database': os.environ.get('STOCK_DB_NAME', 'stock_data'),
    'charset': 'utf8mb4',
}

GM_TOKEN = os.environ.get('GM_TOKEN', '')
