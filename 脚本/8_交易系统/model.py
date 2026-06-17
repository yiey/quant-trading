"""
模型加载与打分
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st
from config import (
    S1_MODEL_PATH, S2_MODEL_PATH, S2_OLD_MODEL_PATH,
    S1_FEATURES, S2_FEATURES, S2_OLD_FEATURES,
    S1_THRESHOLD, POOL_SIZE, TOP_K,
)


@st.cache_resource
def load_s1_model():
    """加载阶段1模型"""
    with open(S1_MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
    return data


@st.cache_resource
def load_s2_model(new=True):
    """加载阶段2模型"""
    path = S2_MODEL_PATH if new else S2_OLD_MODEL_PATH
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data


def score_stocks(feat_df, new_model=True):
    """
    对某天的特征数据进行两阶段打分
    feat_df: 包含 stock_code + 所有特征列的 DataFrame
    返回: DataFrame with stock_code, s1_prob, s2_pred, rank
    """
    s1_data = load_s1_model()
    s2_data = load_s2_model(new_model)

    s1_model = s1_data['model']
    s1_scaler = s1_data['scaler']

    s2_model = s2_data['model']
    s2_scaler = s2_data['scaler']
    s2_features = S2_FEATURES if new_model else S2_OLD_FEATURES

    # 阶段1打分
    X1 = feat_df[S1_FEATURES].fillna(0).values
    X1_scaled = s1_scaler.transform(X1)
    feat_df = feat_df.copy()
    feat_df['s1_prob'] = s1_model.predict_proba(X1_scaled)[:, 1]

    # 阶段1过滤
    filtered = feat_df[feat_df['s1_prob'] >= S1_THRESHOLD].copy()
    if filtered.empty:
        return pd.DataFrame(columns=['stock_code', 's1_prob', 's2_pred', 'rank'])

    # 阶段2打分
    X2 = filtered[s2_features].fillna(0).values
    X2_scaled = s2_scaler.transform(X2)
    filtered['s2_pred'] = s2_model.predict(X2_scaled)

    # 排序取 Top
    filtered = filtered.sort_values('s2_pred', ascending=False).head(POOL_SIZE)
    filtered['rank'] = range(1, len(filtered) + 1)

    return filtered[['stock_code', 's1_prob', 's2_pred', 'rank']].reset_index(drop=True)
