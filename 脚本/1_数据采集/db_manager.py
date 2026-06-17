import pandas as pd
import pymysql
from pymysql.cursors import DictCursor
from datetime import datetime
import logging
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, host='localhost', port=3306, user='root', password='', 
                 database='stock_data', charset='utf8mb4'):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.charset = charset
        self.connection = None
    
    def connect(self):
        try:
            self.connection = pymysql.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                database=self.database,
                charset=self.charset,
                cursorclass=DictCursor
            )
            logger.info(f"成功连接到MySQL数据库: {self.database}")
            return True
        except Exception as e:
            logger.error(f"连接数据库失败: {e}")
            return False
    
    def disconnect(self):
        if self.connection:
            self.connection.close()
            logger.info("数据库连接已关闭")
    
    def create_tables(self):
        if not self.connection:
            if not self.connect():
                return False
        
        try:
            with self.connection.cursor() as cursor:
                create_table_sql = """
                CREATE TABLE IF NOT EXISTS stock_daily_data (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    stock_code VARCHAR(10) NOT NULL COMMENT '股票代码',
                    stock_name VARCHAR(50) COMMENT '股票名称',
                    industry VARCHAR(50) COMMENT '所属行业',
                    region VARCHAR(20) COMMENT '地域',
                    list_date VARCHAR(8) COMMENT '上市日期',
                    ts_code VARCHAR(20) COMMENT 'TS代码',
                    trade_date VARCHAR(8) NOT NULL COMMENT '交易日期',
                    open_price DECIMAL(10,2) COMMENT '开盘价',
                    high_price DECIMAL(10,2) COMMENT '最高价',
                    low_price DECIMAL(10,2) COMMENT '最低价',
                    close_price DECIMAL(10,2) COMMENT '收盘价',
                    pre_close_price DECIMAL(10,2) COMMENT '前收盘价',
                    price_change DECIMAL(10,4) COMMENT '涨跌额',
                    price_change_pct DECIMAL(10,4) COMMENT '涨跌幅(%)',
                    volume DECIMAL(15,2) COMMENT '成交量(手)',
                    turnover DECIMAL(15,3) COMMENT '成交额(千元)',
                    turnover_rate DECIMAL(10,4) COMMENT '换手率(%)',
                    turnover_rate_free DECIMAL(10,4) COMMENT '换手率(自由流通股)',
                    volume_ratio DECIMAL(20,4) COMMENT '量比',
                    pe DECIMAL(20,4) COMMENT '市盈率',
                    pe_ttm DECIMAL(20,4) COMMENT '市盈率(TTM)',
                    pb DECIMAL(20,4) COMMENT '市净率',
                    ps DECIMAL(20,4) COMMENT '市销率',
                    ps_ttm DECIMAL(20,4) COMMENT '市销率(TTM)',
                    dividend_yield DECIMAL(20,4) COMMENT '股息率(%)',
                    dividend_yield_ttm DECIMAL(20,4) COMMENT '股息率(TTM)(%)',
                    total_share DECIMAL(15,2) COMMENT '总股本(万股)',
                    circulating_share DECIMAL(15,2) COMMENT '流通股本(万股)',
                    free_float_share DECIMAL(15,2) COMMENT '自由流通股本(万股)',
                    total_market_value DECIMAL(15,2) COMMENT '总市值(万元)',
                    circulating_market_value DECIMAL(15,2) COMMENT '流通市值(万元)',
                    upper_limit_price DECIMAL(10,2) COMMENT '今日涨停价',
                    lower_limit_price DECIMAL(10,2) COMMENT '今日跌停价',
                    adjust_factor DECIMAL(10,6) COMMENT '复权因子',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    UNIQUE KEY uk_stock_date (stock_code, trade_date),
                    INDEX idx_stock_code (stock_code),
                    INDEX idx_trade_date (trade_date)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='股票日线数据';
                """
                cursor.execute(create_table_sql)
                self.connection.commit()
                logger.info("数据表创建成功")
                return True
        except Exception as e:
            logger.error(f"创建数据表失败: {e}")
            return False
    
    def update_table_structure(self):
        """更新表结构，扩大数值列的范围"""
        if not self.connection:
            if not self.connect():
                return False
        
        try:
            with self.connection.cursor() as cursor:
                # 需要修改的列及其新定义
                columns_to_update = [
                    ('volume_ratio', 'DECIMAL(20,4)'),
                    ('pe', 'DECIMAL(20,4)'),
                    ('pe_ttm', 'DECIMAL(20,4)'),
                    ('pb', 'DECIMAL(20,4)'),
                    ('ps', 'DECIMAL(20,4)'),
                    ('ps_ttm', 'DECIMAL(20,4)'),
                    ('dividend_yield', 'DECIMAL(20,4)'),
                    ('dividend_yield_ttm', 'DECIMAL(20,4)'),
                    ('turnover_rate', 'DECIMAL(20,4)'),
                    ('turnover_rate_free', 'DECIMAL(20,4)'),
                    ('price_change', 'DECIMAL(20,4)'),
                    ('price_change_pct', 'DECIMAL(20,4)')
                ]
                
                for column_name, new_type in columns_to_update:
                    try:
                        alter_sql = f"ALTER TABLE stock_daily_data MODIFY COLUMN {column_name} {new_type}"
                        cursor.execute(alter_sql)
                        logger.info(f"已更新列 {column_name} 为 {new_type}")
                    except Exception as e:
                        logger.warning(f"更新列 {column_name} 失败: {e}")
                
                self.connection.commit()
                logger.info("表结构更新完成")
                return True
        except Exception as e:
            logger.error(f"更新表结构失败: {e}")
            self.connection.rollback()
            return False
    
    def _prepare_data(self, df):
        # 中文列名映射
        chinese_mapping = {
            '股票代码': 'stock_code',
            '名称': 'stock_name',
            '所属行业': 'industry',
            '地域': 'region',
            '上市日期': 'list_date',
            'TS代码': 'ts_code',
            '交易日期': 'trade_date',
            '开盘价': 'open_price',
            '最高价': 'high_price',
            '最低价': 'low_price',
            '收盘价': 'close_price',
            '前收盘价': 'pre_close_price',
            '涨跌额': 'price_change',
            '涨跌幅(%)': 'price_change_pct',
            '成交量(手)': 'volume',
            '成交额(千元)': 'turnover',
            '换手率(%)': 'turnover_rate',
            '换手率(自由流通股)': 'turnover_rate_free',
            '量比': 'volume_ratio',
            '市盈率': 'pe',
            '市盈率(TTM,亏损的PE为空)': 'pe_ttm',
            '市净率': 'pb',
            '市销率': 'ps',
            '市销率(TTM)': 'ps_ttm',
            '股息率(%)': 'dividend_yield',
            '股息率(TTM)(%)': 'dividend_yield_ttm',
            '总股本(万股)': 'total_share',
            '流通股本(万股)': 'circulating_share',
            '自由流通股本(万股)': 'free_float_share',
            '总市值(万元)': 'total_market_value',
            '流通市值(万元)': 'circulating_market_value',
            '今日涨停价': 'upper_limit_price',
            '今日跌停价': 'lower_limit_price',
            '复权因子': 'adjust_factor'
        }
        
        # 英文列名映射（用于zeng.py传入的数据）
        english_mapping = {
            'code': 'stock_code',
            'date': 'trade_date',
            'open': 'open_price',
            'close': 'close_price',
            'high': 'high_price',
            'low': 'low_price',
            'pre_close': 'pre_close_price',
            'price_change': 'price_change',
            'price_change_pct': 'price_change_pct',
            'volume': 'volume',
            'turnover': 'turnover',
            'turnover_rate': 'turnover_rate',
            'adjust_factor': 'adjust_factor',
            'upper_limit': 'upper_limit_price',
            'lower_limit': 'lower_limit_price',
            'total_market_value': 'total_market_value',
            'circulating_market_value': 'circulating_market_value',
            'pe': 'pe',
            'pe_ttm': 'pe_ttm',
            'pb': 'pb',
            'ps': 'ps',
            'ps_ttm': 'ps_ttm',
            'dividend_yield': 'dividend_yield',
            'dividend_yield_ttm': 'dividend_yield_ttm',
            'total_share': 'total_share',
            'circulating_share': 'circulating_share',
            'stock_name': 'stock_name',
            'industry': 'industry',
            'region': 'region',
            'list_date': 'list_date',
            'ts_code': 'ts_code'
        }
        
        df_clean = df.copy()
        
        # 优先使用中文映射，如果没有则使用英文映射
        rename_dict = {k: v for k, v in chinese_mapping.items() if k in df_clean.columns}
        if not rename_dict:
            rename_dict = {k: v for k, v in english_mapping.items() if k in df_clean.columns}
        
        df_clean = df_clean.rename(columns=rename_dict)
        
        # 确保 stock_code 为 6 位字符串格式
        if 'stock_code' in df_clean.columns:
            # 转换为字符串
            df_clean['stock_code'] = df_clean['stock_code'].astype(str)
            # 去除可能的空格
            df_clean['stock_code'] = df_clean['stock_code'].str.strip()
            # 处理包含交易所前缀的代码，如 SHSE.600000 或 SZSE.300000
            df_clean['stock_code'] = df_clean['stock_code'].apply(lambda x: x.split('.')[1] if '.' in x else x)
            # 填充前导零，确保 6 位
            df_clean['stock_code'] = df_clean['stock_code'].str.zfill(6)
        
        df_clean = df_clean.replace({np.nan: None})
        df_clean = df_clean.where(pd.notnull(df_clean), None)
        
        # 确保交易日期不为空
        if 'trade_date' in df_clean.columns:
            # 1. 过滤掉交易日期为空的行
            df_clean = df_clean.dropna(subset=['trade_date'])
            
            # 2. 确保是字符串格式
            df_clean['trade_date'] = df_clean['trade_date'].astype(str)
            
            # 3. 去除空字符串和空格
            df_clean['trade_date'] = df_clean['trade_date'].str.strip()
            df_clean = df_clean[df_clean['trade_date'] != '']
            
            # 4. 处理日期格式：如果是Timestamp类型，转换为YYYYMMDD字符串
            if pd.api.types.is_datetime64_any_dtype(df_clean['trade_date']):
                df_clean['trade_date'] = df_clean['trade_date'].dt.strftime('%Y%m%d')
            else:
                # 5. 移除所有分隔符
                df_clean['trade_date'] = df_clean['trade_date'].str.replace('-', '').str.replace('/', '')
                # 6. 确保日期长度不超过8位，截取前8位
                df_clean['trade_date'] = df_clean['trade_date'].str.slice(0, 8)
                # 7. 再次过滤掉空字符串
                df_clean = df_clean[df_clean['trade_date'] != '']
        
        return df_clean
    
    def insert_stock_data(self, df, batch_size=500):
        if not self.connection:
            if not self.connect():
                return False
        
        if df is None or len(df) == 0:
            logger.warning("没有数据需要插入")
            return True
        
        try:
            df_clean = self._prepare_data(df)
            
            db_columns = [
                'stock_code', 'stock_name', 'industry', 'region', 'list_date', 
                'ts_code', 'trade_date', 'open_price', 'high_price', 'low_price',
                'close_price', 'pre_close_price', 'price_change', 'price_change_pct',
                'volume', 'turnover', 'turnover_rate', 'turnover_rate_free',
                'volume_ratio', 'pe', 'pe_ttm', 'pb', 'ps', 'ps_ttm',
                'dividend_yield', 'dividend_yield_ttm', 'total_share', 'circulating_share',
                'free_float_share', 'total_market_value', 'circulating_market_value',
                'upper_limit_price', 'lower_limit_price', 'adjust_factor'
            ]
            
            existing_columns = [col for col in db_columns if col in df_clean.columns]
            
            insert_sql = f"""
            INSERT INTO stock_daily_data ({', '.join(existing_columns)})
            VALUES ({', '.join(['%s'] * len(existing_columns))})
            ON DUPLICATE KEY UPDATE
                stock_name = VALUES(stock_name),
                industry = VALUES(industry),
                region = VALUES(region),
                open_price = VALUES(open_price),
                high_price = VALUES(high_price),
                low_price = VALUES(low_price),
                close_price = VALUES(close_price),
                pre_close_price = VALUES(pre_close_price),
                price_change = VALUES(price_change),
                price_change_pct = VALUES(price_change_pct),
                volume = VALUES(volume),
                turnover = VALUES(turnover),
                turnover_rate = VALUES(turnover_rate),
                turnover_rate_free = VALUES(turnover_rate_free),
                volume_ratio = VALUES(volume_ratio),
                pe = VALUES(pe),
                pe_ttm = VALUES(pe_ttm),
                pb = VALUES(pb),
                ps = VALUES(ps),
                ps_ttm = VALUES(ps_ttm),
                dividend_yield = VALUES(dividend_yield),
                dividend_yield_ttm = VALUES(dividend_yield_ttm),
                total_share = VALUES(total_share),
                circulating_share = VALUES(circulating_share),
                free_float_share = VALUES(free_float_share),
                total_market_value = VALUES(total_market_value),
                circulating_market_value = VALUES(circulating_market_value),
                upper_limit_price = VALUES(upper_limit_price),
                lower_limit_price = VALUES(lower_limit_price),
                adjust_factor = VALUES(adjust_factor),
                updated_at = CURRENT_TIMESTAMP
            """
            
            success_count = 0
            error_count = 0
            
            for i in range(0, len(df_clean), batch_size):
                batch_df = df_clean.iloc[i:i+batch_size]
                
                values_list = []
                for _, row in batch_df.iterrows():
                    values = []
                    for col in existing_columns:
                        val = row.get(col)
                        if pd.isna(val):
                            val = None
                        elif isinstance(val, (np.integer, np.int64, np.int32)):
                            val = int(val)
                        elif isinstance(val, (np.floating, np.float64, np.float32)):
                            val = float(val)
                        values.append(val)
                    values_list.append(values)
                
                max_retries = 3
                retry_count = 0
                inserted = False
                
                while retry_count < max_retries and not inserted:
                    try:
                        with self.connection.cursor() as cursor:
                            cursor.executemany(insert_sql, values_list)
                            self.connection.commit()
                            success_count += len(values_list)
                            if success_count % 5000 == 0:
                                logger.info(f"已插入 {success_count} 条数据")
                            inserted = True
                    except Exception as e:
                        retry_count += 1
                        if retry_count < max_retries:
                            logger.warning(f"批量插入失败，第{retry_count}次重试: {e}")
                            import time
                            time.sleep(0.5 * retry_count)  # 递增延迟
                            self.connection.rollback()
                        else:
                            error_count += len(values_list)
                            logger.error(f"批量插入失败，已重试{max_retries}次: {e}")
                            self.connection.rollback()
            
            logger.info(f"数据插入完成: 成功 {success_count} 条, 失败 {error_count} 条")
            return error_count == 0
            
        except Exception as e:
            logger.error(f"插入数据时发生错误: {e}")
            return False
    
    def get_latest_date(self, stock_code):
        if not self.connection:
            if not self.connect():
                return None
        
        try:
            with self.connection.cursor() as cursor:
                sql = "SELECT MAX(trade_date) as latest_date FROM stock_daily_data WHERE stock_code = %s"
                cursor.execute(sql, (stock_code,))
                result = cursor.fetchone()
                if result and result['latest_date']:
                    return pd.to_datetime(result['latest_date'], format='%Y%m%d')
                return None
        except Exception as e:
            logger.error(f"获取最新日期失败: {e}")
            return None
    
    def check_connection(self):
        if not self.connection:
            return False
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                return True
        except:
            return False

db_manager = None

def init_database(host='localhost', port=3306, user='root', password='', database='stock_data'):
    global db_manager
    db_manager = DatabaseManager(host, port, user, password, database)
    if db_manager.connect():
        db_manager.create_tables()
        return True
    return False

def save_to_database(df):
    global db_manager
    if db_manager is None:
        logger.error("数据库未初始化")
        return False
    return db_manager.insert_stock_data(df)

def get_db_manager():
    """获取数据库管理器实例"""
    return db_manager
