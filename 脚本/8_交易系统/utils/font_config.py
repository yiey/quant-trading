"""
中文字体配置 — 所有用到 matplotlib 的地方必须先 import 这个模块
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 手动注册 SimHei 并设置为默认字体
_font_path = None
for _candidate in ['SimHei', 'Microsoft YaHei', 'KaiTi']:
    _matches = [f.fname for f in fm.fontManager.ttflist if f.name == _candidate]
    if _matches:
        _font_path = _matches[0]
        break

if _font_path:
    fm.fontManager.addfont(_font_path)
    _font_name = fm.FontProperties(fname=_font_path).get_name()
    matplotlib.rcParams['font.sans-serif'] = [_font_name] + matplotlib.rcParams.get('font.sans-serif', [])
    matplotlib.rcParams['font.family'] = 'sans-serif'

matplotlib.rcParams['axes.unicode_minus'] = False
