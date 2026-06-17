import os
import sys
import time
import pickle
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np

try:
    from gm.api import *
    GM_AVAILABLE = True
except ImportError:
    print("警告：未安装掘金量化SDK，请运行 pip install gm")
    GM_AVAILABLE = False

try:
    from db_manager import init_database, save_to_database, get_db_manager
    DB_AVAILABLE = True
except ImportError:
    print("警告：未找到数据库管理模块，数据库功能将不可用")
    DB_AVAILABLE = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import GM_TOKEN

CACHE_CONFIG = {
    "cache_dir": "data_cache",
    "cache_file": "stock_data_cache.pkl",
    "expire_days": 7,
    "force_refresh": False,
    "use_cache_when_gm_unavailable": True
}

STOCK_POOL_CONFIG = {
    "max_stocks": 10000,
    "exclude_st": False,
    "exclude_new": False
}

# ==================== 缓存管理 ====================

def init_cache_dir():
    if not os.path.exists(CACHE_CONFIG["cache_dir"]):
        os.makedirs(CACHE_CONFIG["cache_dir"])
    return CACHE_CONFIG["cache_dir"]

def get_cache_file_path():
    init_cache_dir()
    return os.path.join(CACHE_CONFIG["cache_dir"], CACHE_CONFIG["cache_file"])

def is_cache_valid():
    cache_path = get_cache_file_path()
    if not os.path.exists(cache_path):
        return False
    file_mtime = os.path.getmtime(cache_path)
    cache_age_days = (datetime.now().timestamp() - file_mtime) / 86400
    if CACHE_CONFIG["force_refresh"] or cache_age_days > CACHE_CONFIG["expire_days"]:
        return False
    return True

def save_data_to_cache(data):
    try:
        cache_path = get_cache_file_path()
        data["cache_metadata"] = {
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "start_date": data.get("start_date"),
            "end_date": data.get("end_date"),
            "stock_count": len(data.get("valid_stocks", []))
        }
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"✅ 数据已保存到缓存: {cache_path}")
        return True
    except Exception as e:
        print(f"❌ 保存缓存失败: {e}")
        return False

def is_cache_from_today():
    """检查缓存是否是今天的数据"""
    cache_path = get_cache_file_path()
    if not os.path.exists(cache_path):
        return False
    try:
        file_mtime = os.path.getmtime(cache_path)
        cache_date = datetime.fromtimestamp(file_mtime).strftime('%Y-%m-%d')
        today = datetime.now().strftime('%Y-%m-%d')
        return cache_date == today
    except Exception:
        return False

def load_data_from_cache():
    try:
        cache_path = get_cache_file_path()
        if not os.path.exists(cache_path):
            return None
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        print("✅ 成功加载缓存数据")
        if "cache_metadata" in data:
            meta = data["cache_metadata"]
            print(f"📅 缓存时间: {meta.get('create_time', '未知')}")
            print(f"📊 股票数量: {meta.get('stock_count', 0)}")
        return data
    except Exception as e:
        print(f"❌ 加载缓存失败: {e}")
        return None

# ==================== 掘金量化初始化 ====================

def init_goldminer():
    if not GM_AVAILABLE:
        raise ImportError("掘金量化SDK未安装，请运行: pip install gm")
    set_token(GM_TOKEN)
    print("✅ 掘金量化SDK初始化成功")
    return True

# ==================== 获取股票池 ====================

def get_stock_pool_from_gm():
    print("="*60)
    print("从掘金量化获取A股股票池...")
    print("="*60)

    try:
        instruments = get_instruments(
            exchanges=["SHSE", "SZSE", "BJSE"],
            sec_types=[1],
            fields=['symbol', 'sec_name', 'listed_date', 'pre_close']
        )

        if instruments is None or len(instruments) == 0:
            raise ValueError("无法获取股票列表")

        df = pd.DataFrame(instruments)
        print(f"获取到 {len(df)} 只股票")

        # 排除B股（900xxx和200xxx开头的股票）
        if 'symbol' in df.columns:
            df = df[~df['symbol'].str.match(r'(SHSE\.900|SZSE\.200)', na=False)]
            print(f"排除B股后剩余: {len(df)} 只")

        if STOCK_POOL_CONFIG["exclude_new"] and 'listed_date' in df.columns:
            try:
                df['listed_date'] = pd.to_datetime(df['listed_date']).dt.tz_localize(None)
                cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=365)
                df = df[df['listed_date'] < cutoff_date]
            except Exception as e:
                print(f"日期处理失败: {e}")

        df_sample = df.head(STOCK_POOL_CONFIG["max_stocks"]).copy()
        stock_pool = df_sample['symbol'].tolist()

        # 提取每只股票的不变元数据
        stock_metadata = {}
        for _, row in df_sample.iterrows():
            symbol = row['symbol']
            stock_code = symbol.split('.')[1] if '.' in str(symbol) else str(symbol)
            exchange = symbol.split('.')[0] if '.' in str(symbol) else ''
            region_map = {'SHSE': '上海', 'SZSE': '深圳', 'BJSE': '北京'}

            list_date_val = row.get('listed_date')
            if pd.notna(list_date_val):
                try:
                    list_date_str = pd.to_datetime(list_date_val).tz_localize(None).strftime('%Y%m%d')
                except Exception:
                    list_date_str = str(list_date_val)[:10].replace('-', '')
            else:
                list_date_str = None

            ts_code = f"{stock_code}.{'SH' if exchange == 'SHSE' else 'SZ'}"

            stock_metadata[stock_code] = {
                'stock_name': row.get('sec_name'),
                'industry': row.get('industry'),
                'region': region_map.get(exchange),
                'list_date': list_date_str,
                'ts_code': ts_code
            }

        print(f"\n最终股票池: {len(stock_pool)} 只股票")
        shse_count = sum(1 for s in stock_pool if s.startswith('SHSE.'))
        szse_count = sum(1 for s in stock_pool if s.startswith('SZSE.'))
        bjse_count = sum(1 for s in stock_pool if s.startswith('BJSE.'))
        print(f"  上交所: {shse_count}只")
        print(f"  深交所: {szse_count}只")
        print(f"  北交所: {bjse_count}只")

        return stock_pool, stock_metadata

    except Exception as e:
        print(f"❌ 获取股票池失败: {e}")
        raise

# ==================== 获取历史数据 ====================

def fetch_stock_data(start_date, end_date, stock_pool=None, incremental=False, latest_dates=None, stock_metadata=None):
    print("="*60)
    if incremental:
        print(f"增量获取A股历史数据")
        print(f"时间范围: 各股票最新日期 至 {end_date}")
    else:
        print(f"获取A股历史数据")
        print(f"时间范围: {start_date} 至 {end_date}")
    print("="*60)

    try:
        if GM_AVAILABLE:
            init_goldminer()
            print("📡 使用掘金量化数据源")
        else:
            raise ImportError("无可用数据源，请安装掘金量化SDK")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        raise

    try:
        if stock_pool is None:
            stock_pool, meta = get_stock_pool_from_gm()
            if stock_metadata is None:
                stock_metadata = meta
        else:
            print(f"使用自定义股票池: {len(stock_pool)} 只股票")

        print(f"股票池数量: {len(stock_pool)}")

        trade_cal = get_trading_dates(exchange='SHSE', start_date=start_date, end_date=end_date)
        trade_days = [pd.Timestamp(d) for d in trade_cal]
        print(f"交易日数量: {len(trade_days)}")

        # 增量模式：提前过滤出需要更新的股票
        if incremental and latest_dates:
            end_date_dt = pd.to_datetime(end_date)
            filtered_pool = []
            for symbol in stock_pool:
                stock_code = symbol.split('.')[1] if '.' in symbol else symbol
                latest = latest_dates.get(stock_code)
                if latest is None or (latest + pd.Timedelta(days=1)) <= end_date_dt:
                    filtered_pool.append(symbol)
            skipped = len(stock_pool) - len(filtered_pool)
            stock_pool = filtered_pool
            print(f"增量过滤: 跳过 {skipped} 只已最新股票，剩余 {len(stock_pool)} 只需要更新")
            if not stock_pool:
                print("ℹ️  所有股票数据已是最新，无需获取")
                return None

        all_data = []
        batch_size = 200
        total_batches = (len(stock_pool) + batch_size - 1) // batch_size
        print(f"批处理大小: {batch_size} 只股票/批")

        for i in range(0, len(stock_pool), batch_size):
            batch = stock_pool[i:i+batch_size]
            batch_num = i // batch_size + 1
            print(f"  获取第 {batch_num}/{total_batches} 批数据 ({len(batch)} 只股票)...")

            for symbol in batch:
                try:
                    stock_code = symbol.split('.')[1] if '.' in symbol else symbol

                    if incremental and latest_dates:
                        latest_date = latest_dates.get(stock_code)
                        if latest_date:
                            start_time = (latest_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                        else:
                            start_time = start_date
                    else:
                        start_time = start_date

                    max_retries = 3
                    retry_count = 0
                    df = None

                    while retry_count < max_retries and df is None:
                        try:
                            df = history(
                                symbol=symbol,
                                frequency='1d',
                                start_time=start_time,
                                end_time=end_date,
                                fields='symbol,eob,open,high,low,close,volume,amount,pre_close',
                                adjust=ADJUST_PREV,
                                df=True
                            )
                        except Exception as e:
                            retry_count += 1
                            if retry_count < max_retries:
                                print(f"    ⚠️ {stock_code} history API调用失败，第{retry_count}次重试: {e}")
                                time.sleep(0.5 * retry_count)
                            else:
                                print(f"    ⚠️ {stock_code} history API调用失败，已重试{max_retries}次: {e}")

                    if df is None:
                        continue

                    if df is not None and len(df) > 0:
                        df = df.rename(columns={
                            'symbol': 'code',
                            'eob': 'date',
                            'amount': 'turnover'
                        })
                        df['volume'] = df['volume'] / 100
                        df['turnover'] = df['turnover'] / 1000

                        try:
                            df_history = get_history_symbol(
                                symbol=symbol,
                                start_date=start_time,
                                end_date=end_date,
                                df=True
                            )
                            if df_history is not None and len(df_history) > 0:
                                df_history = df_history.rename(columns={
                                    'trade_date': 'date',
                                    'turn_rate': 'turnover_rate',
                                    'adj_factor': 'adjust_factor',
                                    'upper_limit': 'upper_limit',
                                    'lower_limit': 'lower_limit'
                                })
                                df_history['date'] = pd.to_datetime(df_history['date']).dt.tz_localize(None)
                                df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
                                df = pd.merge(df, df_history[['date', 'turnover_rate', 'adjust_factor', 'upper_limit', 'lower_limit']],
                                             on='date', how='left')
                        except Exception as e:
                            print(f"    ⚠️  获取 {symbol} 历史数据失败: {e}")

                        try:
                            df_mktvalue = stk_get_daily_mktvalue(
                                symbol=symbol,
                                fields='tot_mv,a_mv',
                                start_date=start_time,
                                end_date=end_date,
                                df=True
                            )
                            if df_mktvalue is not None and len(df_mktvalue) > 0:
                                df_mktvalue = df_mktvalue.rename(columns={
                                    'trade_date': 'date',
                                    'tot_mv': 'total_market_value',
                                    'a_mv': 'circulating_market_value'
                                })
                                df_mktvalue['total_market_value'] = df_mktvalue['total_market_value'] / 10000
                                df_mktvalue['circulating_market_value'] = df_mktvalue['circulating_market_value'] / 10000
                                df_mktvalue['date'] = pd.to_datetime(df_mktvalue['date']).dt.tz_localize(None)
                                df = pd.merge(df, df_mktvalue[['date', 'total_market_value', 'circulating_market_value']],
                                             on='date', how='left')
                        except Exception as e:
                            print(f"    ⚠️  获取 {symbol} 市值数据失败: {e}")

                        try:
                            df_valuation = stk_get_daily_valuation(
                                symbol=symbol,
                                fields='pe_lyr,pe_ttm,pb_lyr,ps_lyr,ps_ttm,dy_lfy,dy_ttm',
                                start_date=start_time,
                                end_date=end_date,
                                df=True
                            )
                            if df_valuation is not None and len(df_valuation) > 0:
                                df_valuation = df_valuation.rename(columns={
                                    'trade_date': 'date',
                                    'pe_lyr': 'pe',
                                    'pe_ttm': 'pe_ttm',
                                    'pb_lyr': 'pb',
                                    'ps_lyr': 'ps',
                                    'ps_ttm': 'ps_ttm',
                                    'dy_lfy': 'dividend_yield',
                                    'dy_ttm': 'dividend_yield_ttm'
                                })
                                df_valuation['date'] = pd.to_datetime(df_valuation['date']).dt.tz_localize(None)
                                df = pd.merge(df, df_valuation[['date', 'pe', 'pe_ttm', 'pb', 'ps', 'ps_ttm', 'dividend_yield', 'dividend_yield_ttm']],
                                             on='date', how='left')
                        except Exception as e:
                            print(f"    ⚠️  获取 {symbol} 估值数据失败: {e}")

                        try:
                            df_basic = stk_get_daily_basic(
                                symbol=symbol,
                                fields='ttl_shr,a_shr_unl',
                                start_date=start_time,
                                end_date=end_date,
                                df=True
                            )
                            if df_basic is not None and len(df_basic) > 0:
                                df_basic = df_basic.rename(columns={
                                    'trade_date': 'date',
                                    'ttl_shr': 'total_share',
                                    'a_shr_unl': 'circulating_share'
                                })
                                if 'total_share' in df_basic.columns and len(df_basic) > 0:
                                    sample_value = df_basic['total_share'].iloc[0]
                                    if sample_value > 10000:
                                        df_basic['total_share'] = df_basic['total_share'] / 10000
                                        df_basic['circulating_share'] = df_basic['circulating_share'] / 10000
                                df_basic['date'] = pd.to_datetime(df_basic['date']).dt.tz_localize(None)
                                df = pd.merge(df, df_basic[['date', 'total_share', 'circulating_share']],
                                             on='date', how='left')
                        except Exception as e:
                            print(f"    ⚠️  获取 {symbol} 股本数据失败: {e}")

                        df['stock_code'] = stock_code
                        df['code'] = symbol

                        # 合并股票不变元数据
                        if stock_metadata and stock_code in stock_metadata:
                            meta = stock_metadata[stock_code]
                            for k, v in meta.items():
                                df[k] = v

                        # 前收盘价：history API 可能不返回 pre_close，用前一天收盘价兜底
                        if 'pre_close' not in df.columns or df['pre_close'].isna().all():
                            df['pre_close'] = df['close'].shift(1)

                        # 涨跌额、涨跌幅
                        if 'pre_close' in df.columns and 'close' in df.columns:
                            df['price_change'] = (df['close'] - df['pre_close']).round(4)
                            pct = df['price_change'] / df['pre_close'] * 100
                            df['price_change_pct'] = pct.replace([float('inf'), float('-inf')], None).round(4)

                        all_data.append(df)
                    else:
                        continue
                except Exception as e:
                    print(f"    ⚠️  获取 {symbol} 数据失败: {e}")
                    continue

            time.sleep(0.5)

        if not all_data:
            if incremental:
                print("ℹ️  没有新数据需要获取")
                return None
            else:
                raise ValueError("未能获取任何股票数据")

        merged_df = pd.concat(all_data, ignore_index=True)
        print(f"总数据行数: {len(merged_df)}")

        # 先缓存原始数据，防止写DB失败后丢失
        raw_cache_path = os.path.join(CACHE_CONFIG["cache_dir"], "raw_data_cache.pkl")
        init_cache_dir()
        try:
            with open(raw_cache_path, 'wb') as f:
                pickle.dump(merged_df, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"✅ 原始数据已缓存: {raw_cache_path}")
        except Exception as e:
            print(f"⚠️ 缓存原始数据失败: {e}")

        # 增量数据直接写入数据库
        if incremental:
            print("\n开始写入数据库...")
            db_count = 0
            fail_count = 0
            for stock_code in merged_df['stock_code'].unique():
                stock_data = merged_df[merged_df['stock_code'] == stock_code].copy()
                if write_to_database(stock_code, stock_data):
                    db_count += len(stock_data)
                else:
                    fail_count += 1
            print(f"✅ 数据库写入完成，成功 {db_count} 条，失败 {fail_count} 只股票")

        price_dict = {}
        field_map = {
            "open": "open", "close": "close", "high": "high",
            "low": "low", "volume": "volume", "turnover": "turnover"
        }

        for src_field, tgt_field in field_map.items():
            price_dict[tgt_field] = merged_df.pivot_table(
                index="date", columns="code", values=src_field
            ).sort_index().ffill()

        additional_fields = [
            "pre_close", "price_change", "price_change_pct",
            "turnover_rate", "adjust_factor", "upper_limit", "lower_limit",
            "total_market_value", "circulating_market_value",
            "pe", "pe_ttm", "pb", "ps", "ps_ttm",
            "dividend_yield", "dividend_yield_ttm",
            "total_share", "circulating_share"
        ]

        for field in additional_fields:
            if field in merged_df.columns:
                price_dict[field] = merged_df.pivot_table(
                    index="date", columns="code", values=field
                ).sort_index().ffill()

        valid_stocks = price_dict["close"].columns.tolist()
        print(f"\n✅ 成功获取数据！有效股票数量: {len(valid_stocks)} 只")

        data = {
            "valid_stocks": valid_stocks,
            "trade_days": trade_days,
            "price_dict": price_dict,
            "start_date": "各股票最新日期" if incremental else start_date,
            "end_date": end_date
        }

        save_data_to_cache(data)

        return data

    except Exception as e:
        print(f"\n❌ 从掘金量化获取数据失败: {e}")

        if not CACHE_CONFIG["use_cache_when_gm_unavailable"]:
            raise RuntimeError("掘金接口失败且禁用缓存降级")

        if not is_cache_valid():
            raise RuntimeError("掘金接口失败且缓存无效")

        print("\n📡 尝试从本地缓存加载数据...")
        cache_data = load_data_from_cache()
        if not cache_data:
            raise RuntimeError("缓存加载失败")

        print("✅ 成功切换到本地缓存模式")
        return cache_data

# ==================== 工具函数 ====================

def get_latest_data():
    try:
        cache_data = load_data_from_cache()
        if not cache_data or "price_dict" not in cache_data:
            return None

        price_dict = cache_data["price_dict"]
        latest_date = price_dict["close"].index.max()

        print(f"最新交易日: {latest_date.strftime('%Y-%m-%d')}")
        return latest_date, price_dict

    except Exception as e:
        print(f"获取最新数据失败: {e}")
        return None, None

def get_latest_date_from_existing_data(stock_code):
    """从数据库读取股票最新日期"""
    if not DB_AVAILABLE:
        return None
    try:
        from db_manager import get_db_manager
        db_manager_instance = get_db_manager()
        if db_manager_instance:
            return db_manager_instance.get_latest_date(stock_code)
    except Exception:
        pass
    return None

def get_all_latest_dates():
    """一次查询获取所有股票的最新日期，返回 {stock_code: Timestamp} 字典"""
    db = get_db_manager()
    if db is None or not db.connection:
        return {}
    try:
        with db.connection.cursor() as cursor:
            cursor.execute(
                "SELECT stock_code, MAX(trade_date) as latest_date "
                "FROM stock_daily_data GROUP BY stock_code"
            )
            rows = cursor.fetchall()
        result = {}
        for row in rows:
            if row['latest_date']:
                result[row['stock_code']] = pd.to_datetime(row['latest_date'], format='%Y%m%d')
        print(f"📊 批量查询完成，共 {len(result)} 只股票有历史数据")
        return result
    except Exception as e:
        print(f"⚠️ 批量查询最新日期失败: {e}")
        return {}

def write_to_database(stock_code, data):
    """将数据直接写入数据库，返回 True/False"""
    db = get_db_manager()
    if db is None:
        print(f"❌ 数据库未初始化，无法写入 {stock_code}")
        return False

    df = data.copy()

    # 如果同时存在 code 和 stock_code，先去掉 code 避免 rename 后列名冲突
    if 'code' in df.columns and 'stock_code' in df.columns:
        df = df.drop(columns=['code'])

    # 提取纯数字股票代码
    if 'stock_code' in df.columns:
        df['stock_code'] = df['stock_code'].astype(str).apply(
            lambda x: x.split('.')[1] if '.' in x else x
        )

    # 英文列名 -> 数据库列名
    rename_map = {
        'date': 'trade_date',
        'open': 'open_price',
        'close': 'close_price',
        'high': 'high_price',
        'low': 'low_price'
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    try:
        db.insert_stock_data(df)
        return True
    except Exception as e:
        print(f"❌ 写入 {stock_code} 失败: {e}")
        return False

# ==================== 主函数 ====================

def main():
    """增量存储主流程：API获取 → 直接写数据库"""
    print("="*60)
    print("初始化数据库连接")
    print("="*60)

    from _env import DB_CONFIG as db_config

    if not DB_AVAILABLE:
        print("❌ 数据库模块不可用，无法运行")
        return

    if init_database(**db_config):
        print("数据库连接成功")
    else:
        print("❌ 数据库连接失败")
        return

    now = datetime.now()
    end_date = now.strftime("%Y-%m-%d")
    print(f"\nℹ️  当前时间: {now.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"ℹ️  数据获取结束日期: {end_date}")

    # 检查是否有今天未写入DB的原始缓存（上次写DB失败的恢复）
    raw_cache_path = os.path.join(CACHE_CONFIG["cache_dir"], "raw_data_cache.pkl")
    if os.path.exists(raw_cache_path):
        try:
            file_date = datetime.fromtimestamp(os.path.getmtime(raw_cache_path)).strftime('%Y-%m-%d')
            today = datetime.now().strftime('%Y-%m-%d')
            if file_date == today:
                print("📦 发现今日原始数据缓存，尝试从缓存写入数据库...")
                with open(raw_cache_path, 'rb') as f:
                    merged_df = pickle.load(f)
                print(f"加载缓存数据: {len(merged_df)} 行")
                db_count = 0
                fail_count = 0
                for stock_code in merged_df['stock_code'].unique():
                    stock_data = merged_df[merged_df['stock_code'] == stock_code].copy()
                    if write_to_database(stock_code, stock_data):
                        db_count += len(stock_data)
                    else:
                        fail_count += 1
                print(f"✅ 缓存数据写入完成，成功 {db_count} 条，失败 {fail_count} 只股票")
                if fail_count == 0:
                    os.remove(raw_cache_path)
                    print("已清理原始数据缓存")
                else:
                    print("⚠️ 部分写入失败，保留缓存供下次重试")
                return
        except Exception as e:
            print(f"⚠️ 从缓存写入失败: {e}，将继续正常流程")

    # 增量模式：start_date 仅作为数据库为空时的兜底
    start_date = "2023-01-01"

    # 批量查询所有股票最新日期（1次查询替代5000+次单条查询）
    latest_dates = get_all_latest_dates()

    # 判断数据库数据是否已到最新（最新交易日 >= 今天则跳过）
    if latest_dates:
        db_latest = max(latest_dates.values())
        end_date_dt = pd.to_datetime(end_date)
        if db_latest >= end_date_dt:
            print(f"✅ 数据库已是最新，最新交易日: {db_latest.strftime('%Y-%m-%d')}")
            print(f"数据库股票数: {len(latest_dates)}")
            return
        print(f"数据库最新: {db_latest.strftime('%Y-%m-%d')}，需要更新至 {end_date}")

    # 获取股票池和不变元数据
    stock_pool, stock_metadata = get_stock_pool_from_gm()

    data = fetch_stock_data(start_date, end_date, stock_pool=stock_pool,
                            incremental=True, latest_dates=latest_dates,
                            stock_metadata=stock_metadata)

    if data:
        print("\n" + "="*60)
        print("增量存储完成！")
        print("="*60)
        print(f"股票数量: {len(data['valid_stocks'])}")
        print(f"时间范围: {data['start_date']} 至 {data['end_date']}")

        latest_date, _ = get_latest_data()
        if latest_date:
            print(f"最新交易日: {latest_date.strftime('%Y-%m-%d')}")
    else:
        print("\n没有新数据需要更新")

if __name__ == "__main__":
    main()
