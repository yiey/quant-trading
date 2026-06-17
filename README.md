# 量化选股策略

## 项目概述

两阶段量化选股策略：阶段1（XGBClassifier）过滤低点股，阶段2（XGBRegressor）预测反弹力度，配合止盈止损回测验证样本外收益。

**数据截至**: 2026-06-05
**选股池覆盖**: 2020-01-02 ~ 2026-06-05（1555个交易日 × 30只）

---

## 目录结构

```
step3_项目交接/
├── 脚本/
│   ├── 1_数据采集/          # zeng.py → 日线行情入MySQL
│   ├── 2_特征构建/          # update_features.py → 54个技术特征
│   ├── 3_低点标注/          # low_point_strategy.py → s1正样本（仅训练需要）
│   ├── 4_模型训练/          # low_point_classifier.py + train_stage2_regression.py
│   ├── 5_选股池生成/        # generate_daily_pool_new.py / old.py → CSV
│   ├── 6_回测/              # backtest_from_pool.py, grid_backtest.py, multi_strategy_v2.py
│   ├── 7_验证/              # evaluate_stage1_recall.py, compare_pool_quality.py
│   └── 8_交易系统/          # Streamlit Web 应用（可视化部分，交接给其他成员）
├── 模型文件/
│   ├── low_point_model_train2024/    # s1 低点分类模型
│   ├── stage2_regression_model/      # s2 新模型(11特征)
│   └── stage2_regression_model_old/  # s2 旧模型(12特征, 对比用)
├── 选股池数据/
│   ├── daily_stock_pool_2025_new11.csv   # 新模型选股池
│   ├── daily_stock_pool_2025_old12.csv   # 旧模型选股池
│   └── grid_search_results.csv          # 网格搜索结果
└── 文档/
    ├── CLAUDE.md             # 完整项目文档
    ├── 选股池报告.md          # 选股池质量对比
    ├── 从零搭建指南.md        # 新机器部署流程
    ├── 多策略对比报告.md      # 多策略回测对比
    └── 多策略回测报告.md      # 网格搜索+动态仓位
```

---

## 数据链路（执行顺序）

```
1_数据采集/seng.py
    ↓ stock_daily_data（MySQL表）
2_特征构建/update_features.py
    ↓ model_features_all_stocks（MySQL表）
3_低点标注/low_point_strategy.py  [仅训练]
    ↓ low_point_features（MySQL表）
4_模型训练/low_point_classifier.py + train_stage2_regression.py
    ↓ .pkl 模型文件
5_选股池生成/generate_daily_pool_new.py
    ↓ .csv 文件
6_回测/backtest_from_pool.py + grid_backtest.py
```

---

## 依赖

```bash
pip install pymysql pandas numpy xgboost scikit-learn
pip install streamlit mplfinance matplotlib  # 可视化
pip install gm                                # 数据采集（需掘金量化终端）
```

## 数据库

| 项目 | 值 |
|------|-----|
| 地址 | 10.22.90.197:3306 |
| 数据库 | stock_data |
| 用户 | stock_user |
| 密码 | 123456 |

## 日常命令

```bash
# 日常三步
cd 脚本/1_数据采集 && python zeng.py
cd ../2_特征构建 && python update_features.py
cd ../5_选股池生成 && python generate_daily_pool_new.py

# 回测
cd ../6_回测 && python backtest_from_pool.py

# 启动交易系统
cd ../8_交易系统 && streamlit run app.py
```

---

## 交接说明

- **脚本目录**: 已按数据链路分好文件夹，每个阶段独立
- **模型文件**: 当前使用的 s1（低点分类）和 s2（反弹回归）模型，直接可加载
- **选股池CSV**: 已预先生成，可直接用于回测和可视化
- **交易系统**: Streamlit Web 应用，包含每日选股、策略回测、K线图等页面，交接给负责可视化的成员继续开发
- **数据库连接**: 密码硬编码在各脚本中，如需切换数据库需同步修改所有脚本和 `交易系统/config.py`
