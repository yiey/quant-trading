"""
方案A：低点二分类模型
输入：6个核心特征 → XGBClassifier → 输出：是低点的概率
"""

import pandas as pd
import numpy as np
import pymysql
import os
import json
import pickle
import warnings
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# ==================== 配置 ====================

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from _env import DB_CONFIG as db_config

# 核心特征（低点验证通过的6个）
FEATURES = ['rising_count', 'boll_width', 'lower_shadow',
            'consecutive_down', 'ma_bullish', 'kdj_k']

RESULT_DIR = 'low_point_model_train2024'
NEG_RATIO = 5  # 负样本:正样本 = 5:1
TRAIN_DATE_END = '20241231'  # 训练数据截止日期


# ==================== 工具函数 ====================

def get_conn():
    return pymysql.connect(
        host=db_config['host'], user=db_config['user'],
        password=db_config['password'], database=db_config['database'],
        port=db_config['port'], charset='utf8mb4',
        cursorclass=pymysql.cursors.DictCursor
    )


# ==================== 数据加载 ====================

def load_positive_samples():
    """加载低点样本（label=1）"""
    print("[1/4] 加载低点样本...")
    conn = get_conn()
    try:
        query = f"""
        SELECT stock_code, low_point_date AS trade_date, market_cap_group,
               {', '.join(FEATURES)}
        FROM low_point_features
        WHERE low_point_date >= '20200101' AND low_point_date <= '{TRAIN_DATE_END}'
        """
        df = pd.read_sql(query, conn)
        print(f"  低点样本: {len(df):,} 条")
        return df
    finally:
        conn.close()


def load_negative_samples(n_pos):
    """加载非低点样本（label=0）"""
    n_neg_target = n_pos * NEG_RATIO
    print(f"[2/4] 加载非低点样本 (目标 {n_neg_target:,} 条, 比例 1:{NEG_RATIO})...")
    conn = get_conn()
    try:
        # 用 LEFT JOIN 排除低点，直接取非低点，避免Python端过滤
        feature_cols = ', '.join([f"m.{f}" for f in FEATURES])
        query = f"""
        SELECT m.stock_code, m.trade_date, m.market_cap_group,
               {feature_cols}
        FROM model_features_all_stocks m
        LEFT JOIN low_point_features l
          ON m.stock_code = l.stock_code AND m.trade_date = l.low_point_date
        WHERE m.trade_date >= '20200101'
          AND m.trade_date <= '{TRAIN_DATE_END}'
          AND l.stock_code IS NULL
        ORDER BY RAND(42)
        LIMIT {n_neg_target}
        """
        df = pd.read_sql(query, conn)
        print(f"  非低点样本: {len(df):,} 条")
        return df
    finally:
        conn.close()


# ==================== 数据准备 ====================

def prepare_data():
    """准备训练数据"""
    pos_df = load_positive_samples()
    neg_df = load_negative_samples(len(pos_df))

    # 统一类型
    for df in [pos_df, neg_df]:
        df['stock_code'] = df['stock_code'].astype(str)
        df['trade_date'] = df['trade_date'].astype(str)
        for f in FEATURES:
            df[f] = pd.to_numeric(df[f], errors='coerce')

    pos_df['label'] = 1
    neg_df['label'] = 0

    all_df = pd.concat([pos_df, neg_df], ignore_index=True)

    X = all_df[FEATURES].fillna(0).values
    y = all_df['label'].values
    dates = all_df['trade_date'].values

    print(f"\n数据集汇总:")
    print(f"  正样本(低点): {int(y.sum()):,}")
    print(f"  负样本(非低点): {int((1 - y).sum()):,}")
    print(f"  正负比: 1:{(1 - y).sum() / max(y.sum(), 1):.1f}")

    return X, y, dates, all_df


# ==================== 模型训练 ====================

def train_and_evaluate(X, y, dates):
    """时间序列交叉验证"""
    print("\n[3/4] 时间序列交叉验证训练...")

    sort_idx = np.argsort(dates)
    X = X[sort_idx]
    y = y[sort_idx]

    tscv = TimeSeriesSplit(n_splits=5)
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        pos_count = y_train.sum()
        neg_count = len(y_train) - pos_count
        spw = neg_count / max(pos_count, 1)

        model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=spw, random_state=42, verbosity=0,
            eval_metric='auc'
        )
        model.fit(X_train_s, y_train, eval_set=[(X_test_s, y_test)], verbose=False)

        y_prob = model.predict_proba(X_test_s)[:, 1]
        y_pred = model.predict(X_test_s)

        auc = roc_auc_score(y_test, y_prob)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        # Top 10% 精准率
        top_k = max(int(len(y_test) * 0.1), 1)
        top_idx = np.argsort(y_prob)[-top_k:]
        prec_top10 = y_test[top_idx].mean()

        print(f"  Fold {fold+1}: AUC={auc:.4f}  P={prec:.4f}  R={rec:.4f}  "
              f"F1={f1:.4f}  P@Top10%={prec_top10:.4f}  "
              f"(train={len(train_idx):,} test={len(test_idx):,})")

        fold_results.append({
            'fold': fold+1, 'auc': auc, 'precision': prec,
            'recall': rec, 'f1': f1, 'prec_top10': prec_top10,
            'train_size': len(train_idx), 'test_size': len(test_idx)
        })

    print("\n  --- 平均指标 ---")
    for metric in ['auc', 'precision', 'recall', 'f1', 'prec_top10']:
        vals = [r[metric] for r in fold_results]
        print(f"  {metric:12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    return fold_results


def train_final_model(X, y):
    """全量数据训练最终模型"""
    print("\n[4/4] 训练最终模型 (全量数据)...")

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    pos_count = y.sum()
    neg_count = len(y) - pos_count
    spw = neg_count / max(pos_count, 1)

    model = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=spw, random_state=42, verbosity=0,
        eval_metric='auc'
    )
    model.fit(X_s, y)
    print("  最终模型训练完成")

    importances = model.feature_importances_
    print("\n  特征重要性:")
    for feat, imp in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
        print(f"    {feat:20s}: {imp:.4f}")

    return model, scaler


# ==================== 保存 ====================

def save_all(model, scaler, fold_results, X, y):
    os.makedirs(RESULT_DIR, exist_ok=True)

    with open(os.path.join(RESULT_DIR, 'low_point_model.pkl'), 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler, 'features': FEATURES}, f)

    with open(os.path.join(RESULT_DIR, 'cv_results.json'), 'w', encoding='utf-8') as f:
        json.dump(fold_results, f, ensure_ascii=False, indent=2)

    importances = model.feature_importances_
    imp_df = pd.DataFrame({'feature': FEATURES, 'importance': importances})
    imp_df = imp_df.sort_values('importance', ascending=False)
    imp_df.to_csv(os.path.join(RESULT_DIR, 'feature_importance.csv'), index=False)

    auc_vals = [r['auc'] for r in fold_results]
    prec10_vals = [r['prec_top10'] for r in fold_results]

    report = f"""# 低点分类模型报告

## 模型配置
- 算法: XGBClassifier
- 特征数: {len(FEATURES)}
- 正样本: {int(y.sum()):,} (低点)
- 负样本: {int((1 - y).sum()):,} (非低点)
- 交叉验证: 5-fold TimeSeriesSplit
- 正负比: 1:{int((1 - y).sum() / max(y.sum(), 1))}

## 交叉验证结果
| 指标 | 均值 | 标准差 |
|------|------|--------|
| AUC | {np.mean(auc_vals):.4f} | {np.std(auc_vals):.4f} |
| Precision@Top10% | {np.mean(prec10_vals):.4f} | {np.std(prec10_vals):.4f} |

## 各Fold详情
"""
    for r in fold_results:
        report += f"- Fold {r['fold']}: AUC={r['auc']:.4f}  P@Top10%={r['prec_top10']:.4f}\n"

    report += "\n## 特征重要性\n\n| 特征 | 重要性 |\n|------|--------|\n"
    for _, row in imp_df.iterrows():
        report += f"| {row['feature']} | {row['importance']:.4f} |\n"

    with open(os.path.join(RESULT_DIR, 'model_report.md'), 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n模型和报告已保存到 {RESULT_DIR}/")


# ==================== 主函数 ====================

def main():
    print("=" * 60)
    print("低点分类模型 (方案A)")
    print("=" * 60)

    X, y, dates, all_df = prepare_data()

    fold_results = train_and_evaluate(X, y, dates)
    model, scaler = train_final_model(X, y)
    save_all(model, scaler, fold_results, X, y)

    print("\n" + "=" * 60)
    print("完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
