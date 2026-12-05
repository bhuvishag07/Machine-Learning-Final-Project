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
        "card": "#FFFFFF",
        "secondary_bg": "#FCE4EA",
        "primary": "#C76B86",
        "accent": "#E9A1B5",
        "text": "#49313B",
        "muted": "#947484",
        "border": "#F2D4DD",
        "palette": ["#C76B86", "#7E57C2", "#2F855A", "#D97706", "#3182CE", "#E53E3E", "#319795", "#B7791F"],
        "plotly_template": "plotly_white",
    },
    "dark": {
        "name": "Midnight Blue",
        "bg": "#101B35",
        "card": "#1B2948",
        "secondary_bg": "#243656",
        "primary": "#91B5FF",
        "accent": "#6F91D5",
        "text": "#F4F6FC",
        "muted": "#B0BED8",
        "border": "#304363",
        "palette": ["#91B5FF", "#F48FB1", "#68D391", "#F6AD55", "#63B3ED", "#FC8181", "#4FD1C5", "#F6E05E"],
        "plotly_template": "plotly_dark",
    },
}


def get_theme():
    """Return the active theme dictionary from session state."""
    mode = st.session_state.get("theme_mode", "light")
    return THEMES.get(mode, THEMES["light"])


def apply_custom_css(theme):
    """Inject coordinated CSS styling for the active light or dark theme."""
    st.markdown(
        f"""
        <style>
        /* Main application background and typography */
        .stApp {{
            background-color: {theme["bg"]};
            color: {theme["text"]};
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {theme["secondary_bg"]};
            border-right: 1px solid {theme["border"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: {theme["text"]};
        }}

        /* Headings and body text */
        h1, h2, h3, h4, p, li, label, span {{
            color: {theme["text"]};
        }}

        /* Custom card container */
        .custom-card {{
            background-color: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
        }}
        .custom-card h4 {{
            margin-top: 0;
            color: {theme["primary"]};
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
            color: #FFFFFF !important;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }}

        /* Metric cards */
        div[data-testid="stMetric"] {{
            background-color: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        }}
        div[data-testid="stMetricValue"] {{
            color: {theme["primary"]};
            font-weight: 700;
        }}
        div[data-testid="stMetricLabel"] {{
            color: {theme["muted"]};
        }}

        /* Buttons */
        .stButton > button {{
            background-color: {theme["card"]};
            color: {theme["text"]};
            border: 1px solid {theme["border"]};
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.2s ease;
        }}
        .stButton > button:hover {{
            border-color: {theme["primary"]};
            color: {theme["primary"]};
            background-color: {theme["secondary_bg"]};
        }}

        /* Tabs and Expanders */
        div[data-testid="stExpander"] {{
            background-color: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 12px;
        }}
        button[data-baseweb="tab"] {{
            color: {theme["muted"]};
            font-weight: 600;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {theme["primary"]};
            border-bottom-color: {theme["primary"]};
        }}

        /* DataFrames */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {theme["border"]};
            border-radius: 10px;
            overflow: hidden;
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
