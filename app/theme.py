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
        "muted": "#7D5E6D",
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
    """Inject coordinated CSS styling for layout, sidebar navigation, and theme consistency."""
    st.markdown(
        f"""
        <style>
        /* Root colour scheme, Streamlit variables, and Glide DataFrame variables */
        :root, .stApp {{
            color-scheme: {theme["color_scheme"]};
            --primary-color: {theme["primary"]};
            --background-color: {theme["bg"]};
            --secondary-background-color: {theme["card"]};
            --text-color: {theme["text"]};
            --gdg-bg-cell: {theme["card"]};
            --gdg-bg-cell-medium: {theme["secondary_bg"]};
            --gdg-bg-header: {theme["secondary_bg"]};
            --gdg-bg-header-has-focus: {theme["secondary_bg"]};
            --gdg-bg-header-hovered: {theme["border"]};
            --gdg-text-dark: {theme["text"]};
            --gdg-text-medium: {theme["muted"]};
            --gdg-text-light: {theme["muted"]};
            --gdg-text-header: {theme["text"]};
            --gdg-border-color: {theme["border"]};
            --gdg-horizontal-border-color: {theme["border"]};
            --gdg-accent-color: {theme["primary"]};
        }}

        /* Main application background and body typography */
        html, body, .stApp, div[data-testid="stAppViewContainer"], section[data-testid="stMain"] {{
            background-color: {theme["bg"]} !important;
            color: {theme["text"]} !important;
        }}
        section[data-testid="stMain"] .block-container {{
            padding-top: 2rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1280px;
        }}

        /* Streamlit top header, toolbar, and sidebar toggle button */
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
        button[data-testid="stExpandSidebarButton"],
        button[data-testid="stSidebarCollapseButton"] {{
            background-color: {theme["card"]} !important;
            color: {theme["primary"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 8px !important;
        }}

        /* Sidebar positioning, scrolling, and navigation styling */
        section[data-testid="stSidebar"] {{
            background-color: {theme["sidebar"]} !important;
            border-right: 1px solid {theme["border"]} !important;
            min-width: 260px;
        }}
        section[data-testid="stSidebar"] > div {{
            background-color: {theme["sidebar"]} !important;
            overflow-y: auto !important;
            padding-top: 1rem !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {theme["text"]} !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stRadio"] > div {{
            gap: 0.25rem !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label {{
            padding: 0.42rem 0.65rem !important;
            border-radius: 8px !important;
            width: 100% !important;
            transition: background-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {{
            background-color: {theme["card"]} !important;
        }}

        /* Headings, body text, and captions */
        h1, h2, h3, h4, h5, h6, p, li, label, span, div[data-testid="stMarkdownContainer"] {{
            color: {theme["text"]};
        }}
        div[data-testid="stCaptionContainer"], .stCaption {{
            color: {theme["muted"]} !important;
        }}

        /* Selectbox & Text Inputs */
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

        /* Selectbox Dropdown Popover & Menu Options */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {theme["card"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
            border-radius: 10px !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2) !important;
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

        /* Tooltips, Radio buttons, and Sliders */
        div[data-baseweb="tooltip"],
        div[role="tooltip"] {{
            background-color: {theme["secondary_bg"]} !important;
            color: {theme["text"]} !important;
            border: 1px solid {theme["border"]} !important;
        }}
        div[data-testid="stRadio"] label,
        div[data-testid="stSlider"] label,
        div[data-testid="stSlider"] div {{
            color: {theme["text"]} !important;
        }}

        /* Custom cards and Hero banner */
        .custom-card {{
            background-color: {theme["card"]};
            border: 1px solid {theme["border"]};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
        }}
        .custom-card h4 {{
            margin-top: 0;
            color: {theme["primary"]} !important;
        }}
        .hero-banner {{
            background: linear-gradient(135deg, {theme["card"]} 0%, {theme["secondary_bg"]} 100%);
            border: 1px solid {theme["border"]};
            border-left: 6px solid {theme["primary"]};
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.1rem;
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
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
            overflow: visible !important;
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
        div[data-testid="stExpander"] summary:hover,
        div[data-testid="stExpanderDetails"] {{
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
    """Apply active theme colours to any Plotly figure (axes, legend, hover, and backgrounds)."""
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
            title_font=dict(color=theme["text"]),
        ),
        hoverlabel=dict(
            bgcolor=theme["card"],
            bordercolor=theme["border"],
            font=dict(color=theme["text"]),
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color=theme["text"]),
            title_font=dict(color=theme["text"]),
        ),
        margin=dict(l=40, r=25, t=55, b=40),
    )
    fig.update_xaxes(
        gridcolor=theme["border"],
        linecolor=theme["border"],
        zerolinecolor=theme["border"],
        tickfont=dict(color=theme["text"]),
        title_font=dict(color=theme["text"]),
    )
    fig.update_yaxes(
        gridcolor=theme["border"],
        linecolor=theme["border"],
        zerolinecolor=theme["border"],
        tickfont=dict(color=theme["text"]),
        title_font=dict(color=theme["text"]),
    )
    return fig


def render_plotly_chart(fig, theme):
    """Style a Plotly figure for the active theme and render it with theme=None."""
    styled_fig = style_plotly_figure(fig, theme)
    st.plotly_chart(styled_fig, theme=None, width="stretch")
