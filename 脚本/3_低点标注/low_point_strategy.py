import pymysql
import time

# 数据库连接信息
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG


def create_low_point_table(conn):
    """创建低点策略结果表"""
    cursor = conn.cursor()

    create_table_sql = '''
    CREATE TABLE IF NOT EXISTS low_point_strategy_results (
        id INT AUTO_INCREMENT PRIMARY KEY,
        stock_code VARCHAR(10) NOT NULL,
        stock_name VARCHAR(50) NOT NULL,
        industry VARCHAR(50),
        region VARCHAR(20),
        low_point_date VARCHAR(8) NOT NULL,  -- 低点日期
        low_point_price DECIMAL(10,2) NOT NULL,  -- 低点价格
        left_min_price DECIMAL(10,2) NOT NULL,  -- 左区间最低价格
        right_check_result BOOLEAN NOT NULL,  -- 右区间检查结果
        rising_count TINYINT NOT NULL,  -- 向上均线数量
        MA20 DECIMAL(12,2),
        MA30 DECIMAL(12,2),
        MA60 DECIMAL(12,2),
        MA120 DECIMAL(12,2),
        MA250 DECIMAL(12,2),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE KEY idx_stock_date (stock_code, low_point_date)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    '''

    try:
        cursor.execute(create_table_sql)
        conn.commit()
        print("low_point_strategy_results表创建成功")
    except Exception as e:
        conn.rollback()
        print(f"创建表失败: {e}")
    finally:
        cursor.close()


def get_all_stocks(conn, stock_code=None):
    """获取数据库中的所有股票，如果指定了stock_code，则只返回该股票"""
    cursor = conn.cursor()

    if stock_code:
        query = '''
        SELECT DISTINCT stock_code, stock_name, industry, region
        FROM stock_daily_data
        WHERE stock_code = %s
        '''
        cursor.execute(query, (stock_code,))
    else:
        query = '''
        SELECT DISTINCT stock_code, stock_name, industry, region
        FROM stock_daily_data
        '''
        cursor.execute(query)

    stocks = cursor.fetchall()
    cursor.close()

    return stocks


def get_trading_dates(conn, start_date, end_date):
    """获取指定日期范围内的所有交易日"""
    cursor = conn.cursor()

    query = '''
    SELECT DISTINCT trade_date
    FROM stock_daily_data
    WHERE trade_date BETWEEN %s AND %s
    ORDER BY trade_date
    '''

    cursor.execute(query, (start_date, end_date))
    dates = [row[0] for row in cursor.fetchall()]
    cursor.close()

    return dates


def get_latest_trading_date(conn):
    """获取数据库中的最新交易日"""
    cursor = conn.cursor()

    query = '''
    SELECT MAX(trade_date)
    FROM stock_daily_data
    '''

    cursor.execute(query)
    latest_date = cursor.fetchone()[0]
    cursor.close()

    return latest_date


def is_in_uptrend(conn, stock_code, target_date):
    """检查股票在目标日期当天是否处于向上周期"""
    cursor = conn.cursor()

    # 检查目标日期当天是否满足向上周期条件（3条均线向上）
    query = '''
    SELECT rising_count, MA20, MA30, MA60, MA120, MA250
    FROM step1_results_v1
    WHERE stock_code = %s AND trade_date = %s
    '''

    cursor.execute(query, (stock_code, target_date))
    result = cursor.fetchone()
    cursor.close()

    # 只有当目标日期当天在step1_results_v1表中存在记录，才说明当天处于向上周期
    # step1_results_v1表的主键是(trade_date, stock_code)，确保日期精确匹配
    return result


def get_left_data(conn, stock_code, target_date):
    """获取前一天收盘价和当天收盘价"""
    cursor = conn.cursor()

    # 获取前一天的收盘价
    query_prev_close = '''
    SELECT close_price
    FROM stock_daily_data
    WHERE stock_code = %s AND trade_date < %s
    ORDER BY trade_date DESC
    LIMIT 1
    '''

    cursor.execute(query_prev_close, (stock_code, target_date))
    prev_close = cursor.fetchone()

    if not prev_close:
        cursor.close()
        return None, None

    prev_close = prev_close[0]

    # 获取目标日收盘价
    query_target_close = '''
    SELECT close_price
    FROM stock_daily_data
    WHERE stock_code = %s AND trade_date = %s
    '''

    cursor.execute(query_target_close, (stock_code, target_date))
    target_close = cursor.fetchone()[0]

    cursor.close()

    return prev_close, target_close


def check_consolidation_period(conn, stock_code, target_date):
    """检查目标日期是否处于震荡期（前30天价格波动幅度较小）"""
    cursor = conn.cursor()

    # 获取目标日之前30个交易日的收盘价
    query_consolidation = '''
    SELECT close_price
    FROM stock_daily_data
    WHERE stock_code = %s AND trade_date < %s
    ORDER BY trade_date DESC
    LIMIT 30
    '''

    cursor.execute(query_consolidation, (stock_code, target_date))
    consolidation_days = cursor.fetchall()

    if len(consolidation_days) < 20:
        cursor.close()
        return False  # 数据不足，不认为是震荡期

    # 提取收盘价列表
    prices = [row[0] for row in consolidation_days]
    max_price = max(prices)
    min_price = min(prices)

    # 计算价格波动幅度（最大值与最小值的比率）
    if min_price == 0:
        cursor.close()
        return False

    price_range_ratio = (max_price - min_price) / min_price * 100

    cursor.close()

    # 如果价格波动幅度小于20%，认为是震荡期
    return price_range_ratio <= 20


def check_left_price_change(conn, stock_code, target_date, target_close):
    """检查目标日之前20天的涨幅，过滤已经大幅上涨的点"""
    cursor = conn.cursor()

    # 获取目标日之前20个交易日的最早日期的收盘价
    query_left = '''
    SELECT close_price
    FROM stock_daily_data
    WHERE stock_code = %s AND trade_date < %s
    ORDER BY trade_date DESC
    LIMIT 20
    '''

    cursor.execute(query_left, (stock_code, target_date))
    left_days = cursor.fetchall()

    if len(left_days) < 20:
        cursor.close()
        return True  # 数据不足，不过滤

    # 获取最早一天的收盘价
    earliest_close = left_days[-1][0]

    # 计算前20天涨幅
    left_change_pct = (target_close - earliest_close) / earliest_close * 100

    cursor.close()

    # 如果前20天涨幅超过30%，说明已经大幅上涨，过滤掉
    return left_change_pct <= 30


def check_right_prices(conn, stock_code, target_date, target_close):
    """检查后10天的收盘价是否都大于目标日收盘价，并获取后30天的最大收盘价"""
    cursor = conn.cursor()

    # 获取目标日期的后10个交易日
    query_10_dates = '''
    SELECT trade_date, close_price
    FROM stock_daily_data
    WHERE stock_code = %s AND trade_date > %s
    ORDER BY trade_date ASC
    LIMIT 10
    '''

    cursor.execute(query_10_dates, (stock_code, target_date))
    right_10_days = cursor.fetchall()

    if len(right_10_days) < 10:
        cursor.close()
        return False, None

    # 检查后10天的收盘价是否都大于目标日收盘价
    for date, close in right_10_days:
        if close <= target_close:
            cursor.close()
            return False, None

    # 获取后30天的最大收盘价（使用子查询确保只计算后30天）
    query_30_dates = '''
    SELECT MAX(close_price)
    FROM (
        SELECT close_price
        FROM stock_daily_data
        WHERE stock_code = %s AND trade_date > %s
        ORDER BY trade_date ASC
        LIMIT 30
    ) AS subquery
    '''

    cursor.execute(query_30_dates, (stock_code, target_date))
    max_30_close = cursor.fetchone()[0]

    cursor.close()

    return True, max_30_close


def process_low_point_strategy(stock_code=None):
    """执行低点策略筛选"""
    try:
        conn = pymysql.connect(**DB_CONFIG)
        print("数据库连接成功")

        # 创建结果表
        create_low_point_table(conn)

        # 获取股票列表
        stocks = get_all_stocks(conn, stock_code)
        print(f"\n获取到 {len(stocks)} 只股票")

        # 获取日期范围
        start_date = '20100101'
        end_date = get_latest_trading_date(conn)
        print(f"时间范围: {start_date} 到 {end_date}")

        # 获取交易日
        trading_dates = get_trading_dates(conn, start_date, end_date)
        print(f"获取到 {len(trading_dates)} 个交易日")

        # 清空结果表
        cursor = conn.cursor()
        cursor.execute("TRUNCATE TABLE low_point_strategy_results")
        conn.commit()
        cursor.close()

        # 批量加载数据到内存
        print("\n正在批量加载数据到内存...")
        
        # 批量获取step1_results_v1表数据（用于判断向上周期）
        cursor = conn.cursor()
        query_uptrend = '''
        SELECT stock_code, trade_date, rising_count, MA20, MA30, MA60, MA120, MA250
        FROM step1_results_v1
        WHERE trade_date BETWEEN %s AND %s
        '''
        cursor.execute(query_uptrend, (start_date, end_date))
        uptrend_data = {}
        for row in cursor.fetchall():
            stock_code_row, trade_date, rising_count, MA20, MA30, MA60, MA120, MA250 = row
            key = (stock_code_row, trade_date)
            uptrend_data[key] = (rising_count, MA20, MA30, MA60, MA120, MA250)
        cursor.close()
        print(f"加载了 {len(uptrend_data)} 条向上周期数据")

        # 批量获取股票价格数据
        cursor = conn.cursor()
        query_prices = '''
        SELECT stock_code, trade_date, close_price
        FROM stock_daily_data
        WHERE trade_date BETWEEN %s AND %s
        ORDER BY stock_code, trade_date
        '''
        cursor.execute(query_prices, (start_date, end_date))
        price_data = {}
        for row in cursor.fetchall():
            stock_code_row, trade_date, close_price = row
            if stock_code_row not in price_data:
                price_data[stock_code_row] = {}
            price_data[stock_code_row][trade_date] = close_price
        cursor.close()
        print(f"加载了 {sum(len(v) for v in price_data.values())} 条价格数据")

        total_found = 0
        total_stocks_processed = 0

        # 处理每只股票
        for i, stock in enumerate(stocks):
            stock_code, stock_name, industry, region = stock
            total_stocks_processed += 1

            # 显示进度
            if total_stocks_processed % 10 == 0:
                print(
                    f"\n进度: {total_stocks_processed}/{len(stocks)} ({total_stocks_processed / len(stocks) * 100:.1f}%)")
                print(f"已找到低点: {total_found} 个")
            else:
                # 每处理一只股票显示一个点，保持实时输出
                print(".", end="", flush=True)

            # 如果该股票没有价格数据，跳过
            if stock_code not in price_data:
                continue
                
            stock_prices = price_data[stock_code]
            sorted_dates = sorted(stock_prices.keys())
            
            # 处理每个交易日
            for target_date in trading_dates:
                # 检查是否处于向上周期（从内存中获取）
                key = (stock_code, target_date)
                if key not in uptrend_data:
                    continue
                    
                rising_count, MA20, MA30, MA60, MA120, MA250 = uptrend_data[key]

                # 获取当天收盘价
                if target_date not in stock_prices:
                    continue
                    
                target_close = stock_prices[target_date]

                # 获取前一天收盘价
                date_index = sorted_dates.index(target_date)
                if date_index == 0:
                    continue
                    
                prev_date = sorted_dates[date_index - 1]
                prev_close = stock_prices[prev_date]

                # 条件1：当天收盘价小于前一天
                if target_close >= prev_close:
                    continue

                # 条件4：过滤已经大幅上涨的点（前20天涨幅不超过30%）
                if date_index >= 20:
                    earliest_date = sorted_dates[date_index - 20]
                    earliest_close = stock_prices[earliest_date]
                    left_change_pct = (target_close - earliest_close) / earliest_close * 100
                    if left_change_pct > 30:
                        continue

                # 条件6：检查是否处于震荡期（前30天价格波动幅度较小）
                if date_index >= 30:
                    consolidation_dates = sorted_dates[date_index - 30:date_index]
                    consolidation_prices = [stock_prices[d] for d in consolidation_dates]
                    max_price = max(consolidation_prices)
                    min_price = min(consolidation_prices)
                    if min_price == 0:
                        continue
                    price_range_ratio = (max_price - min_price) / min_price * 100
                    if price_range_ratio > 20:
                        continue
                else:
                    continue

                # 检查右区间条件
                if date_index + 10 >= len(sorted_dates):
                    continue
                    
                right_10_dates = sorted_dates[date_index + 1:date_index + 11]
                right_check_result = True
                for d in right_10_dates:
                    if stock_prices[d] <= target_close:
                        right_check_result = False
                        break
                
                if not right_check_result:
                    continue

                # 条件2：后30天最大涨幅大于30%
                if date_index + 30 >= len(sorted_dates):
                    continue
                    
                right_30_dates = sorted_dates[date_index + 1:date_index + 31]
                max_30_close = max([stock_prices[d] for d in right_30_dates])
                price_change_pct = (max_30_close - target_close) / target_close * 100
                
                if price_change_pct <= 30:
                    continue

                # 满足所有条件，保存结果
                cursor = conn.cursor()
                insert_query = '''
                    INSERT IGNORE INTO low_point_strategy_results (
                        stock_code, stock_name, industry, region, low_point_date,
                        low_point_price, left_min_price, right_check_result,
                        rising_count, MA20, MA30, MA60, MA120, MA250
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                '''
                cursor.execute(insert_query, (
                    stock_code, stock_name, industry, region, target_date,
                    target_close, prev_close, right_check_result,
                    rising_count, MA20, MA30, MA60, MA120, MA250
                ))
                conn.commit()
                cursor.close()

                total_found += 1

        print(f"\n策略执行完成！")
        print(f"共处理 {len(stocks)} 只股票")
        print(f"共处理 {len(trading_dates)} 个交易日")
        print(f"共找到 {total_found} 个符合条件的低点")

        # 验证结果
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM low_point_strategy_results')
        count = cursor.fetchone()[0]
        print(f"结果表记录数: {count}")

        cursor.execute('SELECT * FROM low_point_strategy_results LIMIT 5')
        print("\n样例数据:")
        for row in cursor.fetchall():
            print(row)

        cursor.close()
        conn.close()

    except Exception as e:
        print(f"执行过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    process_low_point_strategy()