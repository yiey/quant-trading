# 低点分类模型报告

## 模型配置
- 算法: XGBClassifier
- 特征数: 6
- 正样本: 11,191 (低点)
- 负样本: 55,955 (非低点)
- 交叉验证: 5-fold TimeSeriesSplit
- 正负比: 1:5

## 交叉验证结果
| 指标 | 均值 | 标准差 |
|------|------|--------|
| AUC | 0.9508 | 0.0086 |
| Precision@Top10% | 0.6436 | 0.0732 |

## 各Fold详情
- Fold 1: AUC=0.9497  P@Top10%=0.7542
- Fold 2: AUC=0.9553  P@Top10%=0.6631
- Fold 3: AUC=0.9364  P@Top10%=0.6014
- Fold 4: AUC=0.9501  P@Top10%=0.5344
- Fold 5: AUC=0.9626  P@Top10%=0.6649

## 特征重要性

| 特征 | 重要性 |
|------|--------|
| rising_count | 0.5112 |
| consecutive_down | 0.3514 |
| boll_width | 0.0690 |
| ma_bullish | 0.0350 |
| lower_shadow | 0.0212 |
| kdj_k | 0.0121 |
