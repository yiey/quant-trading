"""
交易系统 — 统一主题样式模块

提供全局 CSS 样式、颜色常量、通用 UI 组件函数。
所有页面通过 import 使用，确保视觉一致性。

使用方式:
    from utils.theme import apply_theme, card_container, section_header, metric_row
    apply_theme()                    # 注入全局 CSS
    card_container("内容")           # 卡片容器
    section_header("标题", "图标")   # 统一节标题
"""

import streamlit as st

# ============================================================
#  设计规范 / Design Tokens
# ============================================================

# 主色调
PRIMARY = "#1976d2"       # 蓝色（主按钮、链接）
PRIMARY_LIGHT = "#42a5f5"
PRIMARY_DARK = "#1565c0"

# 语义色
SUCCESS = "#26a69a"        # 绿色（盈利、上涨、成功）
WARNING = "#ff9800"        # 橙色（警告、关注）
DANGER = "#ef5350"         # 红色（亏损、下跌、错误）
INFO = "#03a9f4"           # 信息蓝

# 中性色
TEXT_PRIMARY = "#1f2937"
TEXT_SECONDARY = "#6b7280"
TEXT_MUTED = "#9ca3af"
BORDER_COLOR = "#e5e7eb"
BG_CARD = "#ffffff"
BG_PAGE = "#f8fafc"
BG_SIDEBAR = "#f1f5f9"
BG_HOVER = "#f0f4ff"
BG_DARK = "#1e293b"


# ============================================================
#  全局 CSS 样式表
# ============================================================
def _get_css():
    """生成完整的内联 CSS 样式"""
    return """
    /* ===== 全局基础 ===== */
    [data-testid="stAppViewBlockContainer"] {
        background-color: """ + BG_PAGE + """;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #334155 100%);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stHeader"] {
        color: #f1f5f9;
    }

    /* ===== 侧边栏导航（页面切换） ===== */
    [data-testid="stSidebarNav"]::before {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebarNav"] span,
    [data-testid="stSidebarNav"] a {
        color: #e2e8f0 !important;
        font-size: 0.9rem !important;
    }
    [data-testid="stSidebarNav"] a:hover {
        color: #ffffff !important;
        background: rgba(255,255,255,0.08) !important;
    }
    [data-testid="stSidebarNav"] a:active,
    [data-testid="stSidebarNav"] a:focus {
        color: #ffffff !important;
        background: rgba(255,255,255,0.12) !important;
    }

    /* ===== 侧边栏标题 ===== */
    [data-testid="stSidebar"] h2 {
        color: #ffffff !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        padding-bottom: 0.5rem !important;
        border-bottom: 2px solid """ + PRIMARY + """ !important;
        margin-bottom: 1rem !important;
    }
    [data-testid="stSidebar"] h3 {
        color: #f1f5f9 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 1.25rem !important;
    }
    [data-testid="stSidebar"] label {
        color: #e2e8f0 !important;
        font-size: 0.88rem !important;
    }
    [data-testid="stSidebar"] .stSelectbox > label > div,
    [data-testid="stSidebar"] .stCheckbox > label > div,
    [data-testid="stSidebar"] .stSlider > label > div,
    [data-testid="stSidebar"] .stTextInput > label > div,
    [data-testid="stSidebar"] .stDateInput > label > div,
    [data-testid="stSidebar"] .stRadio > label > div,
    [data-testid="stSidebar"] .stNumberInput > label > div,
    [data-testid="stSidebar"] .stMultiselect > label > div {
        color: #e2e8f0 !important;
        font-size: 0.87rem !important;
    }

    /* ===== 页面主标题 ===== */
    .main-title {
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        color: """ + TEXT_PRIMARY + """ !important;
        border-left: 4px solid """ + PRIMARY + """ !important;
        padding-left: 1rem !important;
        margin-bottom: 0.25rem !important;
    }

    /* ===== 面包屑导航 ===== */
    .breadcrumb {
        color: """ + TEXT_SECONDARY + """;
        font-size: 0.85rem;
        padding: 0.4rem 0;
        margin-bottom: 1rem;
        border-bottom: 1px solid """ + BORDER_COLOR + """;
    }

    /* ===== 节标题 (section-header) ===== */
    .section-title {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
        color: """ + TEXT_PRIMARY + """ !important;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.6rem 0;
        margin-top: 1rem;
        border-bottom: 1px solid """ + BORDER_COLOR + """;
    }
    .section-title .section-icon {
        font-size: 1.3rem;
    }

    /* ===== 卡片容器 (card-container) ===== */
    .card-box {
        background: """ + BG_CARD + """;
        border: 1px solid """ + BORDER_COLOR + """;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
        transition: box-shadow 0.2s ease;
    }
    .card-box:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }

    /* ===== Metric 卡片增强 ===== */
    [data-testid="stMetric"] {
        background-color: """ + BG_CARD + """ !important;
        border: 1px solid """ + BORDER_COLOR + """ !important;
        border-radius: 10px !important;
        padding: 0.75rem 1rem !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 10px rgba(0,0,0,0.1) !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricLabel"] {
        color: """ + TEXT_SECONDARY + """ !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 1.25rem !important;
        font-weight: 700 !important;
    }

    /* ===== 数据表格优化 ===== */
    [data-testid="stDataFrame"] {
        border-radius: 8px !important;
        overflow: hidden !important;
    }
    [data-testid="stDataFrame"] table {
        font-size: 0.86rem !important;
    }
    [data-testid="stDataFrame"] th {
        background-color: #f1f5f9 !important;
        color: """ + TEXT_PRIMARY + """ !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
        text-align: left !important;
        padding: 0.6rem 0.75rem !important;
        border-bottom: 2px solid """ + PRIMARY + """ !important;
    }
    [data-testid="stDataFrame"] td {
        padding: 0.5rem 0.75rem !important;
        border-bottom: 1px solid #f1f5f9 !important;
    }
    [data-testid="stDataFrame"] tr:hover td {
        background-color: """ + BG_HOVER + """ !important;
    }

    /* ===== 按钮美化 ===== */
    [data-testid="stButton"] button {
        border-radius: 8px !important;
        font-weight: 500 !important;
        transition: all 0.15s ease !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1) !important;
    }
    [data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(135deg, """ + PRIMARY + """ 0%, """ + PRIMARY_DARK + """ 100%) !important;
        border: none !important;
    }
    [data-testid="stButton"] button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(25,118,210,0.35) !important;
    }

    /* ===== Tab 标签页美化 ===== */
    [data-testid="stTabs"] [role="tablist"] {
        background-color: #f1f5f9;
        border-radius: 8px;
        padding: 4px;
        gap: 4px;
    }
    [data-testid="stTabs"] [role="tab"] {
        border-radius: 6px !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background-color: """ + BG_CARD + """ !important;
        color: """ + PRIMARY + """ !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1) !important;
    }

    /* ===== Expander 美化 ===== */
    [data-testid="stExpander"] {
        border: 1px solid """ + BORDER_COLOR + """ !important;
        border-radius: 8px !important;
    }

    /* ===== 分隔线优化 ===== */
    hr[data-testid="stHorizontalRule"] {
        border: none;
        height: 1px;
        background: linear-gradient(to right, transparent, """ + BORDER_COLOR + """, transparent);
        margin: 1.5rem 0 !important;
    }

    /* ===== Info/Success/Warning/Error 消息框 ===== */
    [data-testid="stAlert"],
    [data-testid="stException"] {
        border-radius: 8px !important;
        padding: 0.85rem 1.25rem !important;
    }

    /* ===== Slider 滑块 ===== */
    [data-testid="stSlider"] [role="slider"] {
        background-color: """ + PRIMARY + """ !important;
    }

    /* ===== Selectbox 下拉框 ===== */
    [data-testid="stSelectbox"] > div > div {
        background-color: """ + BG_CARD + """ !important;
        border-radius: 8px !important;
        border: 1px solid """ + BORDER_COLOR + """ !important;
    }

    /* ===== DateInput 日期选择 ===== */
    [data-testid="stDateInput"] > div > div {
        background-color: """ + BG_CARD + """ !important;
        border-radius: 8px !important;
        border: 1px solid """ + BORDER_COLOR + """ !important;
    }

    /* ===== TextInput 文本输入 ===== */
    [data-testid="stTextInput"] > div > div {
        background-color: """ + BG_CARD + """ !important;
        border-radius: 8px !important;
        border: 1px solid """ + BORDER_COLOR + """ !important;
    }

    /* ===== Radio 单选组 ===== */
    [data-testid="stRadio"] [role="radiogroup"] {
        background-color: """ + BG_CARD + """ !important;
        border-radius: 8px !important;
        border: 1px solid """ + BORDER_COLOR + """ !important;
        padding: 0.5rem 1rem !important;
    }

    /* ===== Checkbox 复选框 ===== */
    [data-testid="stCheckbox"] label {
        font-size: 0.88rem !important;
    }

    /* ===== DownloadButton ===== */
    [data-testid="stDownloadButton"] button {
        border-radius: 8px !important;
        font-weight: 500 !important;
    }

    /* ===== 隐藏 Streamlit 默认菜单和 footer ===== */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* ===== 响应式：小屏适配 ===== */
    @media (max-width: 768px) {
        .main-title {
            font-size: 1.4rem !important;
        }
        [data-testid="stMetric"] {
            padding: 0.5rem 0.6rem !important;
        }
        [data-testid="stMetric"] [data-testid="stMetricValue"] {
            font-size: 1.05rem !important;
        }
    }
    """


# ============================================================
#  公共 API 函数
# ============================================================

def apply_theme():
    """注入全局主题 CSS。每个页面顶部调用一次即可。"""
    st.markdown(f"<style>{_get_css()}</style>", unsafe_allow_html=True)


def page_header(title: str, breadcrumb: str, icon: str = ""):
    """
    渲染统一的页面头部：标题 + 面包屑

    Args:
        title: 页面标题文字
        breadcrumb: 面包屑文本，如 "首页 > 每日选股"
        icon: 标题前的 emoji 图标
    """
    icon_text = f"{icon} " if icon else ""
    st.markdown(
        f'<div class="main-title">{icon_text}{title}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="breadcrumb">{breadcrumb}</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, icon: str = "", help_text: str = ""):
    """
    渲染统一的节标题（带图标和可选帮助文本）

    Args:
        title: 节标题文字
        icon: emoji 图标
        help_text: 可选的说明文字
    """
    icon_html = f'<span class="section-icon">{icon}</span>' if icon else ""
    html = f'<div class="section-title">{icon_html}{title}</div>'
    st.markdown(html, unsafe_allow_html=True)
    if help_text:
        st.caption(help_text)


def card_container(content_html: str, key: str = "", border_color: str = ""):
    """
    渲染卡片式容器，用于包裹一组相关元素

    Args:
        content_html: 容器内的 HTML 内容
        key: 唯一标识（Streamlit 用）
        border_color: 自定义边框颜色，留空用默认色
    """
    style = f'border-color: {border_color};' if border_color else ""
    st.markdown(
        f'<div class="card-box" style="{style}">{content_html}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, delta: str = "",
                delta_color: str = "normal", prefix: str = "",
                bg_color: str = ""):
    """
    渲染一个自定义指标卡片（纯 HTML 版本，可嵌入 card_container）

    Args:
        label: 指标名称
        value: 指标值
        delta: 变化量/说明
        delta_color: normal/inverse/off/normal
        prefix: 值前缀
        bg_color: 自定义背景色
    """
    bg_style = f'background:{bg_color};' if bg_color else ""
    delta_map = {"normal": SUCCESS, "inverse": DANGER, "off": TEXT_SECONDARY}
    dc = delta_map.get(delta_color, TEXT_SECONDARY)
    delta_html = f'<span style="color:{dc};font-size:0.78rem;margin-left:4px;">{delta}</span>' if delta else ""
    st.markdown(
        f'''
        <div class="card-box" style="{bg_style}">
            <div style="color:{TEXT_SECONDARY};font-size:0.8rem;font-weight:500;">{label}</div>
            <div style="color:{TEXT_PRIMARY};font-size:1.3rem;font-weight:700;margin-top:2px;">
                {prefix}{value}{delta_html}
            </div>
        </div>
        ''',
        unsafe_allow_html=True,
    )


def empty_state(message: str, icon: str = "", subtext: str = ""):
    """
    渲染美观的空状态提示

    Args:
        message: 主要提示文字
        icon: emoji 图标
        subtext: 辅助说明
    """
    icon_html = f"<div style='font-size:3rem;text-align:center;margin-bottom:0.75rem;'>{icon}</div>" if icon else ""
    sub_html = f"<div style='color:{TEXT_SECONDARY};font-size:0.88rem;text-align:center;'>{subtext}</div>" if subtext else ""
    st.markdown(
        f'''
        <div class="card-box" style="text-align:center;padding:2.5rem 1.5rem;">
            {icon_html}
            <div style="color:{TEXT_PRIMARY};font-size:1.05rem;font-weight:500;">{message}</div>
            {sub_html}
        </div>
        ''',
        unsafe_allow_html=True,
    )


def spacer(height_px: int = 16):
    """插入指定高度的空白占位"""
    st.markdown(f'<div style="height:{height_px}px;"></div>', unsafe_allow_html=True)


def divider():
    """渲染一条美化的分隔线"""
    st.markdown('<hr style="border:none;height:1px;background:linear-gradient(to right,transparent,#e5e7eb,transparent);margin:1.5rem 0;">', unsafe_allow_html=True)
