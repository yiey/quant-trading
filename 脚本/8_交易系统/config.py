"""
交易系统配置 — 跨平台相对路径版本

路径基准：以本文件 (config.py) 所在目录向上两级为项目根目录 (step3_项目交接/)
目录结构：
    step3_项目交接/
    ├── 模型文件/
    │   ├── low_point_model_train2024/     ← S1 分类模型
    │   ├── stage2_regression_model/       ← S2 回归模型(新)
    │   └── stage2_regression_model_old/   ← S2 回归模型(旧)
    ├── 选股池数据/                         ← 选股池 CSV
    └── 脚本/
        └── 8_交易系统/                     ← 本系统根目录（含本文件）
"""

import os
from pathlib import Path

# ============================================================
#  路径基准：以 config.py 为锚点，向上定位到 step3_项目交接/
#  支持跨平台：Windows / macOS / Linux 均可正常工作
# ============================================================
_CONFIG_DIR = Path(__file__).resolve().parent          # 8_交易系统/
_SCRIPTS_DIR = _CONFIG_DIR.parent                      # 脚本/
PROJECT_ROOT = _SCRIPTS_DIR.parent                     # step3_项目交接/

# 数据子目录（相对于 PROJECT_ROOT）
_DATA_DIR_NAME = '选股池数据'
_MODEL_DIR_NAME = '模型文件'

# 数据库配置（优先从环境变量读取，避免密码硬编码）
DB_CONFIG = {
    'host': os.environ.get('STOCK_DB_HOST', '10.22.90.197'),
    'user': os.environ.get('STOCK_DB_USER', 'stock_user'),
    'password': os.environ.get('STOCK_DB_PASSWORD', '123456'),
    'database': os.environ.get('STOCK_DB_NAME', 'stock_data'),
    'port': int(os.environ.get('STOCK_DB_PORT', '3306')),
    'charset': 'utf8mb4',
}

# 模型路径（基于 PROJECT_ROOT 的相对路径，跨平台兼容）
S1_MODEL_PATH = str(PROJECT_ROOT / _MODEL_DIR_NAME / 'low_point_model_train2024' / 'low_point_model.pkl')
S2_MODEL_PATH = str(PROJECT_ROOT / _MODEL_DIR_NAME / 'stage2_regression_model' / 'stage2_regression.pkl')
S2_OLD_MODEL_PATH = str(PROJECT_ROOT / _MODEL_DIR_NAME / 'stage2_regression_model_old' / 'stage2_regression.pkl')

# 选股池 CSV 路径（基于 PROJECT_ROOT 的相对路径，跨平台兼容）
POOL_NEW_CSV = str(PROJECT_ROOT / _DATA_DIR_NAME / 'daily_stock_pool_2025_new11.csv')
POOL_OLD_CSV = str(PROJECT_ROOT / _DATA_DIR_NAME / 'daily_stock_pool_2025_old12.csv')

# 模型特征
S1_FEATURES = ['rising_count', 'boll_width', 'lower_shadow', 'consecutive_down', 'ma_bullish', 'kdj_k']

S2_FEATURES = [
    'oversold_signal', 'ma20_ratio', 'volume_percentile',
    'amplitude', 'bias_20', 'turnover_ratio_10d',
    'turnover_rate', 'returns_10d', 'rsi_10', 'ma10_ratio', 'bias_60'
]

S2_OLD_FEATURES = [
    'momentum_5d', 'ma10_ratio', 'bias_60', 'kdj_k',
    'ma5_ma10_ratio', 'boll_width', 'momentum_20',
    'amplitude', 'macd_dif', 'rsi_14', 'volume_ratio', 'turnover_rate'
]

# 选股参数
S1_THRESHOLD = 0.5
POOL_SIZE = 30
TOP_K = 10

# 回测默认参数
DEFAULT_TP = 0.08
DEFAULT_SL = None  # 无止损
DEFAULT_MAX_HOLD = 15
COMMISSION_RATE = 0.0015
INITIAL_CAPITAL = 1_000_000
POSITION_SIZE = 100_000


# ============================================================
#  路径验证工具（部署/调试时使用）
# ============================================================
def validate_paths():
    """
    验证所有数据文件路径是否可访问。
    返回 (bool, list)：(是否全部通过, 错误信息列表)
    可在系统启动时调用，快速定位路径问题。
    """
    errors = []
    checks = {
        '项目根目录': PROJECT_ROOT,
        'S1 模型': S1_MODEL_PATH,
        'S2 模型(新)': S2_MODEL_PATH,
        'S2 模型(旧)': S2_OLD_MODEL_PATH,
        '选股池 CSV(新)': POOL_NEW_CSV,
        '选股池 CSV(旧)': POOL_OLD_CSV,
    }
    for label, path in checks.items():
        if not os.path.exists(path):
            errors.append(f"  [缺失] {label}: {path}")
    return len(errors) == 0, errors


def print_path_info():
    """打印当前所有解析后的绝对路径，用于调试和部署验证"""
    print("=" * 60)
    print("交易系统 — 路径配置信息")
    print("=" * 60)
    print(f"  操作系统:       {os.name} ({os.sys.platform})")
    print(f"  config.py 位置: {_CONFIG_DIR}")
    print(f"  项目根目录:     {PROJECT_ROOT}")
    print("-" * 60)
    print("  数据文件路径:")
    ok, errs = validate_paths()
    for label, path in [
        ('S1 模型', S1_MODEL_PATH),
        ('S2 模型(新)', S2_MODEL_PATH),
        ('S2 模型(旧)', S2_OLD_MODEL_PATH),
        ('选股池 CSV(新)', POOL_NEW_CSV),
        ('选股池 CSV(旧)', POOL_OLD_CSV),
    ]:
        exists = "[OK]" if os.path.exists(path) else "[MISSING]"
        print(f"    {exists} {label}:")
        print(f"        {path}")
    if errs:
        print("-" * 60)
        print("  [!] 以下文件缺失，请检查目录结构:")
        for e in errs:
            print(e)
    else:
        print("-" * 60)
        print("  所有路径验证通过 [OK]")
    print("=" * 60)


if __name__ == '__main__':
    # 直接运行 config.py 即可验证路径配置
    print_path_info()
