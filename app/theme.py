"""
Theme Configuration & Custom CSS for Library Member Usage Group Explorer
------------------------------------------------------------------------
Provides two coordinated palettes:
- Light Mode: Blush & Rose (default)
- Dark Mode: Midnight Blue
"""

import streamlit as st


THEMES = {
    "light": {
        "name": "Blush & Rose",
        "bg": "#FFF1F3",
        "sidebar": "#FCE4EA",
        "card": "#FFFFFF",
        "secondary_bg": "#FCE4EA",
        "primary": "#C76B86",
        "accent": "#E9A1B5",
        "badge_text": "#FFFFFF",
        "text": "#49313B",
        "muted": "#947484",
        "border": "#F2D4DD",
        "color_scheme": "light",
        "palette": ["#C76B86", "#7E57C2", "#2F855A", "#D97706", "#3182CE", "#E53E3E", "#319795", "#B7791F"],
        "plotly_template": "plotly_white",
    },
    "dark": {
        "name": "Midnight Blue",
        "bg": "#101B35",
        "sidebar": "#1B2948",
        "card": "#1B2948",
        "secondary_bg": "#243656",
        "primary": "#91B5FF",
        "accent": "#6F91D5",
        "badge_text": "#101B35",
        "text": "#F4F6FC",
        "muted": "#B0BED8",
        "border": "#304363",
        "color_scheme": "dark",
        "palette": ["#91B5FF", "#F48FB1", "#68D391", "#F6AD55", "#63B3ED", "#FC8181", "#4FD1C5", "#F6E05E"],
        "plotly_template": "plotly_dark",
    },
}


def get_theme():
    """Return the active theme dictionary from session state."""
    mode = st.session_state.get("theme_mode", "light")
    return THEMES.get(mode, THEMES["light"])


def apply_custom_css(theme):
    """Inject coordinated CSS styling for every Streamlit component in the active theme."""
    st.markdown(
        f"""
        <style>
        /* Root colour scheme and Streamlit theme variables */
        :root, .stApp {{
            color-scheme: {theme["color_scheme"]};
            --primary-color: {theme["primary"]};
            --background-color: {theme["bg"]};
            --secondary-background-color: {theme["card"]};
            --text-color: {theme["text"]};
        }}

        /* Main application background and body typography */
        html, body, .stApp, div[data-testid="stAppViewContainer"], section[data-testid="stMain"] {{
            background-color: {theme["bg"]} !important;
            color: {theme["text"]} !important;
        }}

        /* Streamlit top header, toolbar, and decoration strip */
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        div[data-testid="stStatusWidget"] {{
            background-color: {theme["bg"]} !important;
            color: {theme["text"]} !important;
            border-bottom: 1px solid {theme["border"]} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        div[data-testid="stToolbar"] button,
        div[data-testid="stToolbar"] svg {{
            color: {theme["text"]} !important;
            fill: {theme["text"]} !important;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div {{
            background-color: {theme["sidebar"]} !important;
            border-right: 1px solid {theme["border"]} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {theme["text"]} !important;
        }}

        /* Headings and body text */
        h1, h2, h3, h4, h5, h6, p, li, label, span, div[data-testid="stMarkdownContainer"] {{
            color: {theme["text"]};
        }}
        div[data-testid="stCaptionContainer"], .stCaption {{
            color: {theme["muted"]} !important;
        }}

        /* Selectbox & Text Inputs (inside main area and sidebar) */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > div,
        input,
        textarea {{
            background-color: {theme["secondary_bg"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="select"] input {{
            color: {theme["text"]} !important;
            background-color: transparent !important;
        }}
        div[data-baseweb="select"] svg {{
            color: {theme["text"]} !important;
            fill: {theme["text"]} !important;
        }}

        /* Selectbox Dropdown Popover & Menu Options (rendered in body portal) */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {theme["card"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 10px !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22) !important;
        }}
        li[role="option"],
        ul[role="listbox"] li,
        div[data-baseweb="menu"] li {{
            background-color: {theme["card"]} !important;
            color: {theme["text"]} !important;
        }}
        li[role="option"]:hover,
        ul[role="listbox"] li:hover,
        li[role="option"][aria-selected="true"],
        ul[role="listbox"] li[aria-selected="true"] {{
            background-color: {theme["secondary_bg"]} !important;
            color: {theme["primary"]} !important;
            font-weight: 600 !important;
        }}

        /* Tooltips */
        div[data-baseweb="tooltip"],
        div[role="tooltip"] {{
            background-color: {theme["secondary_bg"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
        }}

        /* Radio buttons and Sliders */
        div[data-testid="stRadio"] label,
        div[data-testid="stSlider"] label,
        div[data-testid="stSlider"] div {{
            color: {theme["text"]} !important;
        }}

        /* Custom card container */
        .custom-card {{
            background-color: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);
        }}
        .custom-card h4 {{
            margin-top: 0;
            color: {theme["primary"]} !important;
        }}

        /* Hero banner */
        .hero-banner {{
            background: linear-gradient(135deg, {theme["card"]} 0%, {theme["secondary_bg"]} 100%);
            border: 1px solid {theme["border"]};
            border-left: 6px solid {theme["primary"]};
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.25rem;
        }}
        .hero-badge {{
            display: inline-block;
            background-color: {theme["primary"]};
            color: {theme["badge_text"]} !important;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }}

        /* Metric cards */
        div[data-testid="stMetric"] {{
            background-color: {theme["card"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
        }}
        div[data-testid="stMetricValue"] {{
            color: {theme["primary"]} !important;
            font-weight: 700;
        }}
        div[data-testid="stMetricLabel"] {{
            color: {theme["muted"]} !important;
        }}

        /* Buttons */
        .stButton > button {{
            background-color: {theme["card"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.2s ease;
        }}
        .stButton > button:hover {{
            border-color: {theme["primary"]} !important;
            color: {theme["primary"]} !important;
            background-color: {theme["secondary_bg"]} !important;
        }}

        /* Expanders and Alerts */
        div[data-testid="stExpander"],
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary:hover {{
            background-color: {theme["card"]} !important;
            color: {theme["text"]} !important;
            border-color: {theme["border"]} !important;
            border-radius: 12px;
        }}
        div[data-testid="stAlert"] {{
            background-color: {theme["secondary_bg"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 10px;
        }}

        /* Tabs */
        div[data-baseweb="tab-list"] {{
            background-color: transparent !important;
            border-bottom: 1px solid {theme["border"]} !important;
        }}
        button[data-baseweb="tab"] {{
            background-color: transparent !important;
            color: {theme["muted"]} !important;
            font-weight: 600;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {theme["primary"]} !important;
            border-bottom-color: {theme["primary"]} !important;
        }}

        /* DataFrames & Tables */
        div[data-testid="stDataFrame"],
        div[data-testid="stTable"] {{
            background-color: {theme["card"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 10px;
            overflow: hidden;
        }}
        div[data-testid="stTable"] th {{
            background-color: {theme["secondary_bg"]} !important;
            color: {theme["text"]} !important;
        }}
        div[data-testid="stTable"] td {{
            background-color: {theme["card"]} !important;
            color: {theme["text"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig, theme):
    """Apply active theme colours to any Plotly figure."""
    fig.update_layout(
        template=theme["plotly_template"],
        paper_bgcolor=theme["card"],
        plot_bgcolor=theme["card"],
        font=dict(color=theme["text"]),
        title_font=dict(color=theme["text"], size=16),
        legend=dict(
            bgcolor=theme["card"],
            bordercolor=theme["border"],
            borderwidth=1,
            font=dict(color=theme["text"]),
        ),
        margin=dict(l=40, r=25, t=50, b=40),
    )
    fig.update_xaxes(gridcolor=theme["border"], zerolinecolor=theme["border"])
    fig.update_yaxes(gridcolor=theme["border"], zerolinecolor=theme["border"])
    return fig
