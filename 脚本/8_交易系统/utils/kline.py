"""
K线绘图工具 — 基于 mplfinance
"""

import os
import pandas as pd
import numpy as np
import mplfinance as mpf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ── 中文字体：用 FontProperties 绑定，不依赖 rcParams ──
_ZH_FONT_PATH = None
for _name in ['SimHei', 'Microsoft YaHei', 'KaiTi']:
    _hits = [f.fname for f in fm.fontManager.ttflist if f.name == _name]
    if _hits and os.path.exists(_hits[0]):
        _ZH_FONT_PATH = _hits[0]
        break

if _ZH_FONT_PATH:
    _ZH_FP = fm.FontProperties(fname=_ZH_FONT_PATH)
    _ZH_FONT_NAME = _ZH_FP.get_name()
else:
    _ZH_FP = None
    _ZH_FONT_NAME = 'SimHei'

# 同时设置 rcParams（兜底）
matplotlib.rcParams['font.sans-serif'] = [_ZH_FONT_NAME, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def _make_mpf_style(marketcolor_up='#ef5350', marketcolor_down='#26a69a'):
    """创建自定义样式，适配中国市场（红涨绿跌），内嵌中文字体"""
    mc = mpf.make_marketcolors(
        up=marketcolor_up, down=marketcolor_down,
        edge='inherit', wick='inherit',
        volume={'up': marketcolor_up, 'down': marketcolor_down},
    )
    return mpf.make_mpf_style(
        marketcolors=mc,
        gridstyle='--',
        gridcolor='#e0e0e0',
        rc={'font.sans-serif': [_ZH_FONT_NAME, 'DejaVu Sans'],
            'axes.unicode_minus': False},
    )


def _apply_zh_labels(fig, axes, title='', xlabel='', ylabel=''):
    """对 figure 的标题和轴标签强制应用中文字体"""
    if _ZH_FP is None:
        return
    if title:
        fig.suptitle(title, fontproperties=_ZH_FP, fontsize=14)
    for ax in (axes if hasattr(axes, '__iter__') else [axes]):
        if xlabel:
            ax.set_xlabel(xlabel, fontproperties=_ZH_FP)
        if ylabel:
            ax.set_ylabel(ylabel, fontproperties=_ZH_FP)


def prepare_kline_data(df):
    """
    将 stock_daily_data 查询结果转为 mplfinance 格式
    输入 df 需要有: trade_date, open_price, high_price, low_price, close_price, volume
    """
    df = df.copy()
    df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
    df = df.set_index('trade_date')
    df = df.rename(columns={
        'open_price': 'Open',
        'high_price': 'High',
        'low_price': 'Low',
        'close_price': 'Close',
        'volume': 'Volume',
    })
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df[['Open', 'High', 'Low', 'Close', 'Volume']]


def plot_kline(df, title='', mark_dates=None, mav=(5, 10, 20, 60),
               show_volume=True, figsize=(14, 8)):
    """绘制K线图"""
    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=20)
        return fig

    style = _make_mpf_style()
    kwargs = dict(
        type='candle', mav=mav, volume=show_volume,
        figsize=figsize, style=style, title='',
        warn_too_much_data=9999,
    )

    if mark_dates:
        pts = []
        for d in mark_dates:
            if isinstance(d, str):
                d = pd.to_datetime(d, format='%Y%m%d')
            if d in df.index:
                pts.append(d)
        if pts:
            kwargs['vlines'] = dict(vlines=pts, colors='red', linewidths=1.5)

    fig, axes = mpf.plot(df, returnfig=True, **kwargs)
    if title:
        _apply_zh_labels(fig, axes[0], title=title)
    return fig


def plot_kline_with_macd(df, title='', mark_dates=None, figsize=(14, 10)):
    """K线 + MACD 副图"""
    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=20)
        return fig

    close = df['Close']
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    macd_hist = (dif - dea) * 2

    macd_pos = macd_hist.clip(lower=0)
    macd_neg = macd_hist.clip(upper=0)

    addplots = [
        mpf.make_addplot(dif, panel=2, color='#1976d2', width=0.8),
        mpf.make_addplot(dea, panel=2, color='#ff9800', width=0.8),
        mpf.make_addplot(macd_pos, type='bar', panel=2, color='#ef5350', width=0.7),
        mpf.make_addplot(macd_neg, type='bar', panel=2, color='#26a69a', width=0.7),
    ]

    style = _make_mpf_style()
    kwargs = dict(
        type='candle', mav=(5, 10, 20), volume=True,
        figsize=figsize, style=style, title='',
        addplot=addplots, warn_too_much_data=9999,
    )

    if mark_dates:
        vlines_list = []
        for d in mark_dates:
            if isinstance(d, str):
                d = pd.to_datetime(d, format='%Y%m%d')
            if d in df.index:
                vlines_list.append(d)
        if vlines_list:
            kwargs['vlines'] = dict(vlines=vlines_list, colors='red', linewidths=1.5)

    fig, axes = mpf.plot(df, returnfig=True, **kwargs)
    if title:
        _apply_zh_labels(fig, axes[0], title=title)
    return fig


def plot_kline_with_boll(df, title='', mark_dates=None, figsize=(14, 8)):
    """K线 + 布林带"""
    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=20)
        return fig

    close = df['Close']
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    upper = mid + 2 * std
    lower = mid - 2 * std

    addplots = [
        mpf.make_addplot(upper, color='purple', width=0.8, linestyle='--'),
        mpf.make_addplot(mid, color='purple', width=0.8),
        mpf.make_addplot(lower, color='purple', width=0.8, linestyle='--'),
    ]

    style = _make_mpf_style()
    kwargs = dict(
        type='candle', mav=(5, 10, 20), volume=True,
        figsize=figsize, style=style, title='',
        addplot=addplots, warn_too_much_data=9999,
    )

    if mark_dates:
        vlines_list = []
        for d in mark_dates:
            if isinstance(d, str):
                d = pd.to_datetime(d, format='%Y%m%d')
            if d in df.index:
                vlines_list.append(d)
        if vlines_list:
            kwargs['vlines'] = dict(vlines=vlines_list, colors='red', linewidths=1.5)

    fig, axes = mpf.plot(df, returnfig=True, **kwargs)
    if title:
        _apply_zh_labels(fig, axes[0], title=title)
    return fig
