"""CultureRoute Editorial UI Presentation Components.

Implements the editorial design system matching the demo prototype (site/dist):
- Palette: Paper #f7f3e9, Charcoal Ink #292925, Oxblood #982b32, Quiet Blue #365376,
  Muted Ink #5c5852 (WCAG 2.2 AA compliant contrast > 4.5:1), Pale Yellow Note #eee3a6.
- Typography: Hand-lettered display headings ("Segoe Print", "Comic Sans MS", "Trebuchet MS", cursive),
  editorial body ("Trebuchet MS", "Segoe UI", sans-serif).
- Dot-matrix tactile paper overlay texture.
- Hand-drawn SVG accents: wavy hero underline, 16-point doodle star, looping indicator arrow.
- Photographed cards with white framing borders, lifted layout, and golden glow hover transitions.
- Tactile pressed buttons, taped sticky notes, and styled editorial navigation.
- Real semantic link navigation with aligned local SVG line icons, grouped by Explore, Study, Help.
- Full reduced-motion compliance honoring both OS settings and in-app preferences.
- Zero emojis and zero unverified real-world travel claims.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

ASSETS_DIR = Path(__file__).resolve().parent.parent / "site" / "dist" / "assets"

SECTION_ICONS: dict[str, str] = {
    "overview": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
        '<polyline points="9 22 9 12 15 12 15 22"/>'
        '</svg>'
    ),
    "discover": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/>'
        '<polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>'
        '</svg>'
    ),
    "planner": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="6" cy="19" r="3"/>'
        '<circle cx="18" cy="5" r="3"/>'
        '<path d="M12 19h4.5a3.5 3.5 0 0 0 0-7h-9a3.5 3.5 0 0 1 0-7H12"/>'
        '</svg>'
    ),
    "compare": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="18" y1="20" x2="18" y2="10"/>'
        '<line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/>'
        '<path d="M2 20h20"/>'
        '</svg>'
    ),
    "datasets": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
        '</svg>'
    ),
    "insights": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/>'
        '<polyline points="17 6 23 6 23 12"/>'
        '</svg>'
    ),
    "devlab": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M10 2v7.31L4.1 20.1A2 2 0 0 0 5.8 23h12.4a2 2 0 0 0 1.7-2.9L14 9.31V2"/>'
        '<line x1="8.5" y1="2" x2="15.5" y2="2"/>'
        '<line x1="6.8" y1="15" x2="17.2" y2="15"/>'
        '</svg>'
    ),
    "model": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/>'
        '<circle cx="12" cy="12" r="6"/>'
        '<circle cx="12" cy="12" r="2"/>'
        '</svg>'
    ),
    "settings": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="4" y1="21" x2="4" y2="14"/>'
        '<line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/>'
        '<line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/>'
        '<line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/>'
        '</svg>'
    ),
    "information": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
        '<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>'
        '<line x1="9" y1="7" x2="15" y2="7"/>'
        '<line x1="9" y1="11" x2="15" y2="11"/>'
        '</svg>'
    ),
}

RAIL_TOGGLE_ICONS: dict[str, str] = {
    "collapse": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<line x1="9" y1="3" x2="9" y2="21"/>'
        '<polyline points="15 9 12 12 15 15"/>'
        '</svg>'
    ),
    "expand": (
        '<svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" stroke-width="1.8" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<line x1="9" y1="3" x2="9" y2="21"/>'
        '<polyline points="13 9 16 12 13 15"/>'
        '</svg>'
    ),
}


def _svg_mask_uri(svg_markup: str) -> str:
    """Convert inline SVG markup into a URL-encoded CSS mask data URI."""
    clean = svg_markup.replace('stroke="currentColor"', 'stroke="#000000"')
    if 'xmlns=' not in clean:
        clean = clean.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return f'url("data:image/svg+xml,{quote(clean)}")'


def _build_sidebar_svg_css(is_rail: bool) -> str:
    """Generate unified SVG mask-image CSS rules for every sidebar route and rail toggle."""
    toggle_svg = RAIL_TOGGLE_ICONS["expand"] if is_rail else RAIL_TOGGLE_ICONS["collapse"]
    rules = [
        "[data-testid='stSidebar'] [class*='st-key-nav_btn_'] button::before,"
        "[data-testid='stSidebar'] .st-key-btn_sidebar_rail_toggle button::before {"
        "content: ''; display: inline-block; flex-shrink: 0; width: 18px; height: 18px;"
        "background-color: currentColor; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;"
        "-webkit-mask-position: center; mask-position: center;"
        "-webkit-mask-size: 18px 18px; mask-size: 18px 18px; }",
        f"[data-testid='stSidebar'] .st-key-btn_sidebar_rail_toggle button::before {{"
        f"-webkit-mask-image: {_svg_mask_uri(toggle_svg)}; mask-image: {_svg_mask_uri(toggle_svg)}; }}",
    ]
    for route_key, svg in SECTION_ICONS.items():
        mask_uri = _svg_mask_uri(svg)
        rules.append(
            f"[data-testid='stSidebar'] .st-key-nav_btn_{route_key} button::before {{"
            f"-webkit-mask-image: {mask_uri}; mask-image: {mask_uri}; }}"
        )
    return "\n    ".join(rules)


@lru_cache(maxsize=1)
def configure_editorial_plotly_theme() -> None:
    """Register and activate a light warm-paper Plotly template immune to OS dark mode."""
    base_tmpl = pio.templates["plotly_white"]
    custom_tmpl = base_tmpl.to_plotly_json()
    layout = custom_tmpl.setdefault("layout", {})
    layout["paper_bgcolor"] = "#f7f3e9"
    layout["plot_bgcolor"] = "#ffffff"
    layout["font"] = {"color": "#292925", "family": "Trebuchet MS, Segoe UI, sans-serif", "size": 12}
    layout["title"] = {"font": {"color": "#292925", "size": 15}}
    layout["legend"] = {"font": {"color": "#292925", "size": 11}, "bgcolor": "rgba(255,255,255,0)"}
    layout["hoverlabel"] = {
        "bgcolor": "#ffffff",
        "bordercolor": "#b6afa3",
        "font": {"color": "#292925", "family": "Trebuchet MS, Segoe UI, sans-serif", "size": 12},
    }
    axis_style = {
        "color": "#292925",
        "gridcolor": "#ede8dc",
        "linecolor": "#b6afa3",
        "zerolinecolor": "#d5cebf",
        "tickfont": {"color": "#5c5852", "size": 11},
        "title": {"font": {"color": "#292925", "size": 12}},
    }
    layout["xaxis"] = {**layout.get("xaxis", {}), **axis_style}
    layout["yaxis"] = {**layout.get("yaxis", {}), **axis_style}
    pio.templates["cultureroute_paper"] = custom_tmpl
    pio.templates.default = "cultureroute_paper"


def apply_editorial_chart_theme(fig):
    """Explicitly enforce warm-paper or high-contrast compact Plotly theme per Settings."""
    is_hc = st.session_state.get("chart_default_mode") == "High-Contrast Compact"
    ink_col = "#111111" if is_hc else "#292925"
    muted_col = "#292925" if is_hc else "#5c5852"
    grid_col = "#d5cebf" if is_hc else "#ede8dc"
    line_col = "#292925" if is_hc else "#b6afa3"
    bg_updates = {}
    if getattr(fig.layout, "paper_bgcolor", None) is None or is_hc:
        bg_updates["paper_bgcolor"] = "#ffffff" if is_hc else "#f7f3e9"
    if getattr(fig.layout, "plot_bgcolor", None) is None:
        bg_updates["plot_bgcolor"] = "#ffffff"
    if is_hc:
        cur_h = getattr(fig.layout, "height", None)
        if isinstance(cur_h, (int, float)) and cur_h > 300:
            bg_updates["height"] = 300
    fig.update_layout(
        autosize=True,
        font=dict(color=ink_col, family="Trebuchet MS, Segoe UI, sans-serif"),
        title_font=dict(color=ink_col, size=14),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=line_col, font=dict(color=ink_col)),
        legend=dict(font=dict(color=ink_col)),
        **bg_updates,
    )
    fig.update_xaxes(
        tickfont=dict(color=muted_col),
        title_font=dict(color=ink_col),
        gridcolor=grid_col,
        linecolor=line_col,
        automargin=True,
    )
    fig.update_yaxes(
        tickfont=dict(color=muted_col),
        title_font=dict(color=ink_col),
        gridcolor=grid_col,
        linecolor=line_col,
        automargin=True,
    )
    return fig


@lru_cache(maxsize=16)
def get_asset_base64(filename: str) -> str:
    """Read an image file from site/dist/assets and return data URL."""
    filepath = ASSETS_DIR / filename
    if not filepath.exists():
        return ""
    data = filepath.read_bytes()
    suffix = filepath.suffix.lower().lstrip(".")
    if suffix in ["jpg", "jpeg"]:
        mime = "image/jpeg"
    elif suffix == "avif":
        mime = "image/avif"
    else:
        mime = f"image/{suffix}"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def inject_editorial_css() -> None:
    """Inject global editorial stylesheet matching site/dist prototype into Streamlit."""
    configure_editorial_plotly_theme()
    is_reduced = st.session_state.get("motion_preference") == "Reduced Motion (Accessibility)"
    is_rail = bool(st.session_state.get("sidebar_rail_mode", False))
    st.markdown(_build_editorial_css(is_reduced, is_rail=is_rail), unsafe_allow_html=True)


def _build_editorial_css(is_reduced: bool, is_rail: bool = False) -> str:
    sidebar_svg_css = _build_sidebar_svg_css(is_rail)
    desktop_sidebar_width = "72px" if is_rail else "clamp(208px, 16vw, 248px)"
    rail_desktop_only_css = (
        """
        [data-testid="stSidebar"] .cr-brand-full,
        [data-testid="stSidebar"] .cr-brand-subtitle,
        [data-testid="stSidebar"] .cr-nav-group-title,
        [data-testid="stSidebar"] .sticky {
            display: none !important;
        }
        [data-testid="stSidebar"] .cr-brand-mini {
            display: inline-block !important;
            font-family: var(--display) !important;
            font-size: 1.1rem !important;
            font-weight: 700 !important;
            line-height: 1.25 !important;
            margin-bottom: 4px !important;
            color: var(--red) !important;
        }
        /* Keep button text visually hidden for rail while preserving accessible name & tooltip */
        [data-testid="stSidebar"] [class*="st-key-nav_btn_"] button [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [class*="st-key-nav_btn_"] button p,
        [data-testid="stSidebar"] .st-key-btn_sidebar_rail_toggle button [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] .st-key-btn_sidebar_rail_toggle button p {
            position: absolute !important;
            width: 1px !important;
            height: 1px !important;
            padding: 0 !important;
            margin: -1px !important;
            overflow: hidden !important;
            clip: rect(0, 0, 0, 0) !important;
            white-space: nowrap !important;
            border: 0 !important;
        }
        [data-testid="stSidebar"] [class*="st-key-nav_btn_"] button,
        [data-testid="stSidebar"] .st-key-btn_sidebar_rail_toggle button {
            justify-content: center !important;
            padding: 6px !important;
            gap: 0 !important;
        }
        """
        if is_rail
        else ""
    )

    reduced_motion_css = """
    html {
        scroll-behavior: auto !important;
    }
    *, *:before, *:after {
        transition: none !important;
        animation: none !important;
    }
    .cr-nav-link:hover,
    .cr-nav-link.is-active,
    [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,
    [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"]:hover,
    .hero-photo:hover,
    .hero-photo:hover img,
    .place-card:hover .place-art,
    .place-card:hover .place-art img,
    .button:hover,
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stPills"] button:hover,
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stExpandSidebarButton"]:hover {
        transform: none !important;
    }
    """ if is_reduced else ""

    css = f"""
<style>
    /* Consolidated Design Tokens (Canvas, Ink, Accent, Line, Card, Spacing, Type, Focus, Motion) */
    :root {{
        color-scheme: light !important;
        --paper: #f7f3e9;
        --panel: #eee9dd;
        --surface-sidebar: #f0ebe0;
        --surface-input: #fffdfa;
        --card-white: #ffffff;
        --ink: #292925;
        --muted: #5c5852;
        --red: #982b32;
        --blue: #365376;
        --yellow: #eee3a6;
        --line: #b6afa3;
        --grid-line: #ede8dc;
        /* Compatibility aliases */
        --oxblood: var(--red);
        --muted-ink: var(--muted);
        --border-line: var(--line);
        --pale-yellow: var(--yellow);
        --quiet-blue: var(--blue);
        --panel-bg: var(--panel);
        /* Spacing, Card, Focus & Transition Tokens */
        --space-xs: 4px;
        --space-sm: 8px;
        --space-md: 16px;
        --space-lg: 24px;
        --space-xl: 36px;
        --radius-none: 0px;
        --radius-sm: 4px;
        --radius-pill: 20px;
        --card-border: 1.5px solid var(--line);
        --shadow-card: 4px 4px 0 rgba(41, 41, 37, 0.08);
        --shadow-press: 2px 2px 0 var(--red);
        --focus-ring: 3px solid var(--blue);
        --focus-offset: 2px;
        --transition-fast: 0.16s ease;
        --transition-base: 0.2s ease;
        --display: "Segoe Print", "Comic Sans MS", "Trebuchet MS", cursive;
        --body: "Trebuchet MS", "Segoe UI", sans-serif;
    }}

    /* Base Paper Canvas */
    html {{
        scroll-behavior: smooth;
        color-scheme: light !important;
        overflow-x: clip !important;
    }}
    body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: var(--paper) !important;
        color: var(--ink) !important;
        font-family: var(--body) !important;
        font-size: 16px;
        line-height: 1.55;
        color-scheme: light !important;
        max-width: 100% !important;
        overflow-x: clip !important;
    }}

    /* Hide Deploy button and Streamlit menu clutter while preserving sidebar collapse and expand buttons */
    .stDeployButton,
    [data-testid="stDeployButton"],
    .stAppDeployButton,
    [data-testid="stAppDeployButton"],
    button[data-testid="stAppDeployButton"],
    .stToolbarActions,
    [data-testid="stToolbarActions"],
    [data-testid="stHeaderActionElements"],
    [data-testid="stDecoration"],
    #MainMenu,
    footer {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
        width: 0 !important;
        height: 0 !important;
        min-height: 0 !important;
    }}

    /* Hide 1px accessibility listener iframe visually without display:none (so Chromium executes srcdoc JS) */
    .stElementContainer:has(iframe[height="1"]),
    div.element-container:has(iframe[height="1"]) {{
        height: 0 !important;
        min-height: 0 !important;
        overflow: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
        margin: 0 !important;
        padding: 0 !important;
        border: 0 !important;
    }}

    header[data-testid="stHeader"],
    [data-testid="stHeader"] {{
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        z-index: 99999 !important;
    }}

    /* =========================================================================
       SIDEBAR THEME & CONTROLS: UNIFIED DESKTOP RAIL + MOBILE ACCESSIBLE DRAWER
       ========================================================================= */

    [data-testid="stSidebar"],
    section[data-testid="stSidebar"] {{
        background-color: var(--surface-sidebar) !important;
        border-right: var(--card-border) !important;
        box-shadow: 2px 0 12px rgba(41, 41, 37, 0.06) !important;
        overflow: hidden !important;
    }}

    [data-testid="stSidebarContent"] {{
        overflow-x: hidden !important;
        overflow-y: auto !important;
        scrollbar-width: none !important;
        -ms-overflow-style: none !important;
    }}
    [data-testid="stSidebarContent"]::-webkit-scrollbar {{
        display: none !important;
        width: 0 !important;
        height: 0 !important;
    }}

    [data-testid="stSidebarUserContent"] {{
        overflow: visible !important;
        padding-bottom: 4px !important;
        padding-top: 0 !important;
    }}

    [data-testid="stLogoSpacer"] {{
        display: none !important;
    }}
    [data-testid="stSidebarHeader"] {{
        padding: 2px 10px 0 !important;
        min-height: 0 !important;
        height: 12px !important;
        margin-bottom: 0 !important;
    }}

    @media (min-width: 768px) {{
        [data-testid="stSidebar"],
        section[data-testid="stSidebar"] {{
            width: {desktop_sidebar_width} !important;
            min-width: {desktop_sidebar_width} !important;
            max-width: {desktop_sidebar_width} !important;
            transform: none !important;
            margin-left: 0 !important;
            visibility: visible !important;
            display: flex !important;
            transition: width var(--transition-fast), min-width var(--transition-fast), max-width var(--transition-fast) !important;
        }}
        /* Desktop uses unified btn_sidebar_rail_toggle; hide native collapse/expand arrows so only one toggle exists */
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"],
        button[data-testid="stExpandSidebarButton"] {{
            display: none !important;
        }}
        {rail_desktop_only_css}
    }}

    @media (max-width: 767.98px) {{
        [data-testid="stSidebar"],
        section[data-testid="stSidebar"] {{
            transition: none !important;
            max-width: min(280px, 84vw) !important;
        }}
        [data-testid="stSidebar"][aria-expanded="true"],
        section[data-testid="stSidebar"][aria-expanded="true"],
        section[data-testid="stSidebar"]:has([data-testid="stSidebarCollapseButton"]) {{
            width: min(280px, 84vw) !important;
            min-width: min(280px, 84vw) !important;
            max-width: min(280px, 84vw) !important;
        }}
        [data-testid="stSidebarHeader"] {{
            height: auto !important;
            min-height: 44px !important;
            padding: 8px 12px 4px !important;
            margin-bottom: 4px !important;
        }}
        [data-testid="stSidebar"] .st-key-btn_sidebar_rail_toggle {{
            display: none !important;
        }}
        [data-testid="stSidebar"] .stButton button p {{
            white-space: nowrap !important;
        }}
        [data-testid="stExpandSidebarButton"],
        button[data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"] button {{
            min-width: 36px !important;
            min-height: 36px !important;
        }}
    }}

    {sidebar_svg_css}

    .cr-brand-mini {{
        display: none;
    }}
    .cr-brand-full {{
        display: inline;
    }}

    /* Mobile drawer collapse/expand controls */
    [data-testid="stExpandSidebarButton"],
    button[data-testid="stExpandSidebarButton"] {{
        border-radius: 50% !important;
        background: var(--red) !important;
        color: var(--card-white) !important;
        border: 2px solid var(--card-white) !important;
        box-shadow: 0 2px 6px rgba(41, 41, 37, 0.25) !important;
        cursor: pointer !important;
    }}
    [data-testid="stExpandSidebarButton"] span,
    button[data-testid="stExpandSidebarButton"] span {{
        color: var(--card-white) !important;
    }}

    [data-testid="stSidebarCollapseButton"] button {{
        border-radius: 50% !important;
        background: var(--red) !important;
        color: var(--card-white) !important;
        border: 2px solid var(--card-white) !important;
        box-shadow: 0 2px 6px rgba(41, 41, 37, 0.25) !important;
        cursor: pointer !important;
    }}
    [data-testid="stSidebarCollapseButton"] button span {{
        color: var(--card-white) !important;
    }}

    /* Accessible Focus Ring for Keyboard Navigation */
    [data-testid="stSidebar"] .stButton button:focus-visible,
    .stButton > button:focus-visible,
    .stDownloadButton > button:focus-visible,
    [data-baseweb="tab"]:focus-visible,
    [data-testid="stExpandSidebarButton"]:focus-visible,
    [data-testid="stSidebarCollapseButton"] button:focus-visible,
    [data-testid="stExpander"] summary:focus-visible,
    input:focus-visible,
    textarea:focus-visible,
    select:focus-visible,
    [tabindex]:focus-visible {{
        outline: var(--focus-ring) !important;
        outline-offset: var(--focus-offset) !important;
    }}

    /* =========================================================================
       FLUID FLEX SHELL & STABLE CHART CONTAINER (NO DELAYED WIDTH JUMP)
       ========================================================================= */
    .main,
    [data-testid="stMain"] {{
        flex: 1 1 auto !important;
        min-width: 0 !important;
        max-width: 100% !important;
        overflow-x: hidden !important;
    }}

    .main .block-container,
    [data-testid="stAppViewBlockContainer"] {{
        max-width: 100% !important;
        width: 100% !important;
        padding-top: 0.9rem !important;
        padding-bottom: 2rem !important;
        padding-left: clamp(0.9rem, 2vw, 2.2rem) !important;
        padding-right: clamp(0.9rem, 2vw, 2.2rem) !important;
        box-sizing: border-box !important;
    }}

    /* Responsive column stabilization preventing squished cards and wrapped badges */
    [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap !important;
        gap: 0.85rem !important;
        align-items: stretch !important;
    }}

    .cr-card, .plan-card, .metric-card {{
        box-sizing: border-box !important;
        max-width: 100% !important;
    }}

    /* Flat Paper Surface (Dot texture removed per Stage F1) */
    body:before,
    .stApp:before,
    [data-testid="stAppViewContainer"]:before {{
        display: none !important;
        content: none !important;
    }}

    /* Typography */
    h1, h2, h3, .editorial-heading,
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3,
    [data-testid="stSubheader"] {{
        font-family: var(--display) !important;
        font-weight: 500 !important;
        letter-spacing: -0.055em !important;
        line-height: 1.13 !important;
        color: var(--ink) !important;
    }}

    h1, [data-testid="stHeading"] h1 {{
        font-size: clamp(1.85rem, 3.2vw, 3.0rem) !important;
        margin-bottom: 0.2rem !important;
    }}

    h2, [data-testid="stHeading"] h2 {{
        font-size: clamp(1.4rem, 2.4vw, 2.15rem) !important;
        margin-top: 1.1rem !important;
        margin-bottom: 0.4rem !important;
    }}

    h3, [data-testid="stHeading"] h3, [data-testid="stSubheader"] {{
        font-size: clamp(1.2rem, 2.0vw, 1.6rem) !important;
    }}

    em {{
        font-style: normal !important;
        color: var(--red) !important;
    }}

    /* Sidebar Navigation System */



    .cr-sidebar-brand {{
        padding: 0 0 4px;
        border-bottom: 1.5px solid var(--line);
        margin-bottom: 2px;
    }}

    .cr-brand-title {{
        font-family: var(--display);
        font-size: 1.2rem;
        font-weight: 500;
        letter-spacing: -0.05em;
        line-height: 1.05;
        color: var(--ink);
        margin: 0;
    }}

    .cr-brand-title span {{
        color: var(--red);
    }}

    .cr-brand-subtitle {{
        font-family: var(--body);
        font-size: 0.65rem;
        font-weight: 700;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 2px;
    }}

    .cr-nav-group {{
        margin-bottom: 6px;
    }}

    .cr-nav-group-title {{
        font-family: var(--body);
        font-size: 0.60rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--muted);
        padding: 0 4px 2px;
        border-bottom: 1px solid rgba(182, 175, 163, 0.4);
        margin-bottom: 2px;
    }}

    /* High Specificity: Strip default blue link colors and underlines from sidebar */
    [data-testid="stSidebar"] a,
    [data-testid="stSidebar"] a:link,
    [data-testid="stSidebar"] a:visited,
    [data-testid="stSidebar"] .stMarkdown a,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a,
    [data-testid="stSidebar"] a.cr-nav-link,
    a.cr-nav-link,
    .cr-nav-link {{
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
        padding: 5px 10px !important;
        margin: 1px 0 !important;
        text-decoration: none !important;
        color: var(--ink) !important;
        font-family: var(--display) !important;
        font-size: 0.88rem !important;
        line-height: 1.25 !important;
        font-weight: 500 !important;
        letter-spacing: -0.02em !important;
        border-radius: 4px !important;
        border: 1px solid transparent !important;
        border-bottom: 1px dashed var(--line) !important;
        background-color: transparent !important;
        transition: transform 0.2s ease, background-color 0.2s ease, color 0.2s ease, border-left-color 0.2s ease !important;
        cursor: pointer !important;
    }}

    [data-testid="stSidebar"] a:hover,
    [data-testid="stSidebar"] .stMarkdown a:hover,
    [data-testid="stSidebar"] a.cr-nav-link:hover,
    a.cr-nav-link:hover,
    .cr-nav-link:hover {{
        transform: translateX(6px) !important;
        background-color: rgba(238, 227, 166, 0.45) !important;
        color: var(--red) !important;
        text-decoration: none !important;
        border-bottom: 1px solid var(--red) !important;
        border-left: 4px solid var(--red) !important;
    }}

    [data-testid="stSidebar"] a.cr-nav-link.is-active,
    [data-testid="stSidebar"] a.cr-nav-link[aria-current="page"],
    [data-testid="stSidebar"] .stMarkdown a.is-active,
    a.cr-nav-link.is-active,
    .cr-nav-link.is-active,
    .cr-nav-link[aria-current="page"] {{
        background-color: var(--yellow) !important;
        border-left: 5px solid var(--red) !important;
        border-bottom: 1px solid var(--line) !important;
        border-top: 1px solid rgba(182, 175, 163, 0.4) !important;
        border-right: 1px solid rgba(182, 175, 163, 0.4) !important;
        box-shadow: 2px 3px 6px rgba(50, 43, 28, 0.14) !important;
        transform: rotate(-0.8deg) scale(1.02) !important;
        color: var(--red) !important;
        font-weight: 700 !important;
        text-decoration: none !important;
    }}

    [data-testid="stSidebar"] a svg,
    [data-testid="stSidebar"] .cr-nav-link svg,
    .cr-nav-link svg {{
        flex-shrink: 0 !important;
        width: 20px !important;
        height: 20px !important;
        stroke: currentColor !important;
        stroke-width: 1.8 !important;
        fill: none !important;
        color: var(--muted) !important;
        transition: stroke 0.2s ease, color 0.2s ease, transform 0.2s ease !important;
    }}

    [data-testid="stSidebar"] a:hover svg,
    [data-testid="stSidebar"] a.cr-nav-link:hover svg,
    .cr-nav-link:hover svg {{
        color: var(--red) !important;
        stroke: var(--red) !important;
        transform: scale(1.1) !important;
    }}

    [data-testid="stSidebar"] a.cr-nav-link.is-active svg,
    .cr-nav-link.is-active svg {{
        color: var(--red) !important;
        stroke: var(--red) !important;
        transform: scale(1.05) !important;
    }}

    /* Native SPA Sidebar Buttons (Zero-Flicker Navigation, compact vertical rhythm without negative-margin overlap) */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        gap: 5px !important;
    }}

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] > p,
    [data-testid="stSidebar"] .stElementContainer,
    [data-testid="stSidebar"] [data-testid="stElementContainer"] {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
    }}

    [data-testid="stSidebar"] div[data-testid="stVerticalBlock"] > div.element-container:has(button) {{
        margin-bottom: 0 !important;
    }}

    [data-testid="stSidebar"] .stButton {{
        margin: 0 !important;
    }}

    [data-testid="stSidebar"] .stButton button {{
        width: 100% !important;
        justify-content: flex-start !important;
        text-align: left !important;
        gap: 8px !important;
        padding: 2px 10px !important;
        min-height: 25px !important;
        margin: 0 !important;
        font-family: var(--display) !important;
        font-size: 0.82rem !important;
        line-height: 1.12 !important;
        font-weight: 500 !important;
        letter-spacing: -0.02em !important;
        border-radius: var(--radius-sm) !important;
        box-shadow: none !important;
        white-space: nowrap !important;
        transition: transform var(--transition-fast), background-color var(--transition-fast), color var(--transition-fast), border-left-color var(--transition-fast) !important;
    }}

    [data-testid="stSidebar"] .stButton button[kind="secondary"],
    [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"] {{
        background-color: transparent !important;
        color: var(--ink) !important;
        border: 1px solid transparent !important;
        border-bottom: 1px dashed var(--line) !important;
    }}

    [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,
    [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"]:hover {{
        transform: translateX(5px) !important;
        background-color: rgba(238, 227, 166, 0.48) !important;
        color: var(--red) !important;
        border-bottom: 1px solid var(--red) !important;
        border-left: 4px solid var(--red) !important;
        box-shadow: none !important;
    }}

    [data-testid="stSidebar"] .stButton button[kind="primary"],
    [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] {{
        background-color: var(--yellow) !important;
        color: var(--red) !important;
        font-weight: 700 !important;
        border: 1px solid rgba(182, 175, 163, 0.45) !important;
        border-left: 5px solid var(--red) !important;
        box-shadow: 2px 3px 6px rgba(50, 43, 28, 0.14) !important;
        transform: rotate(-0.6deg) scale(1.01) !important;
    }}

    .cr-nav-link:focus-visible {{
        outline: 3px solid var(--blue) !important;
        outline-offset: 2px !important;
    }}

    /* Section Banner System with Aligned Local SVG Icon Badge */
    .cr-section-banner {{
        padding: 2px 0 12px;
        margin-bottom: 14px;
        border-bottom: 1.5px solid var(--line);
        position: relative;
    }}

    .cr-section-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
    }}

    .cr-section-icon {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background-color: rgba(152, 43, 50, 0.08);
        border: 1.5px solid var(--red);
        color: var(--red);
        flex-shrink: 0;
        box-shadow: 1px 2px 4px rgba(50, 43, 28, 0.1);
    }}

    .cr-section-icon svg {{
        width: 18px;
        height: 18px;
        stroke: var(--red);
        fill: none;
        stroke-width: 1.8;
    }}

    .cr-eyebrow-text {{
        font-family: var(--body);
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: var(--red);
    }}

    .cr-section-title {{
        margin: 4px 0 6px !important;
        line-height: 1.15 !important;
    }}

    .cr-section-subtitle {{
        font-family: var(--body);
        font-size: 0.96rem;
        color: var(--muted);
        max-width: 800px;
        margin: 0;
        line-height: 1.5;
    }}

    /* Tactile Buttons */
    .button,
    button[kind="primary"],
    .stButton > button {{
        display: inline-flex !important;
        align-items: center !important;
        gap: 15px !important;
        text-decoration: none !important;
        border: 2px solid var(--red) !important;
        padding: 10px 22px !important;
        font-family: var(--display) !important;
        font-size: 0.98rem !important;
        font-weight: 600 !important;
        background-color: var(--paper) !important;
        color: var(--red) !important;
        border-radius: 0 !important;
        box-shadow: 4px 4px 0 var(--red) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        cursor: pointer !important;
    }}

    .button:hover,
    button[kind="primary"]:hover,
    .stButton > button:hover {{
        transform: translate(2px, 2px) !important;
        box-shadow: 2px 2px 0 var(--red) !important;
        background-color: #fff9ee !important;
        color: var(--red) !important;
    }}

    .button:active,
    button[kind="primary"]:active,
    .stButton > button:active {{
        transform: translate(2px, 2px) !important;
        box-shadow: 2px 2px 0 var(--red) !important;
    }}

    .stDownloadButton > button {{
        display: inline-flex !important;
        align-items: center !important;
        text-decoration: none !important;
        border: 2px solid var(--blue) !important;
        padding: 10px 22px !important;
        font-family: var(--display) !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        background-color: var(--paper) !important;
        color: var(--blue) !important;
        border-radius: 0 !important;
        box-shadow: 4px 4px 0 var(--blue) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }}

    .stDownloadButton > button:hover {{
        transform: translate(2px, 2px) !important;
        box-shadow: 2px 2px 0 var(--blue) !important;
        background-color: #f0f4f8 !important;
        color: var(--blue) !important;
    }}

    .text-link, .under-link {{
        font-family: var(--display);
        text-decoration: none;
        border-bottom: 1px solid var(--line);
        padding-bottom: 3px;
        color: var(--ink);
        transition: color 0.2s ease, border-color 0.2s ease;
    }}

    .text-link:hover, .under-link:hover {{
        color: var(--red);
        border-color: var(--red);
    }}

    /* Tabs */
    [data-baseweb="tab-list"] {{
        background-color: transparent !important;
        border-bottom: 2px solid var(--line) !important;
        gap: 10px !important;
    }}

    [data-baseweb="tab"] {{
        font-family: var(--display) !important;
        font-size: 1.05rem !important;
        color: var(--muted) !important;
        background-color: transparent !important;
        border: none !important;
        padding: 10px 18px !important;
        transition: all 0.2s ease !important;
    }}

    [data-baseweb="tab"]:hover {{
        color: var(--red) !important;
        background-color: rgba(238, 227, 166, 0.25) !important;
    }}

    [data-baseweb="tab"][aria-selected="true"] {{
        color: var(--red) !important;
        font-weight: 700 !important;
        border-bottom: 3px solid var(--red) !important;
    }}


    /* Screen Auto-Stabilization: eliminate layout shifts, stale dimming, and running flicker */
    [data-stale="true"],
    .stApp [data-stale="true"],
    .stApp [data-stale="true"] *,
    [data-testid="stAppViewBlockContainer"] [data-stale="true"],
    [data-test-script-state="running"] [data-testid="stMain"],
    [data-test-script-state="running"] .main,
    [data-test-script-state="running"] [data-testid="stSidebar"],
    .stApp[data-test-script-state="running"] [data-testid="stAppViewBlockContainer"] {{
        opacity: 1 !important;
        filter: none !important;
        transition: none !important;
    }}

    /* Stabilize tab transitions and eliminate fadeIn blinking */
    [data-testid="stTabs"] {{
        min-height: 480px;
    }}
    [data-testid="stTabContent"] {{
        animation: none !important;
        transition: none !important;
    }}

    /* Innovative Pill styling */
    [data-testid="stPills"] {{
        margin: 6px 0 10px !important;
    }}
    [data-testid="stPills"] button,
    button[data-testid="stBaseButton-pills"] {{
        border-radius: 20px !important;
        border: 1.5px solid var(--line) !important;
        background-color: #ffffff !important;
        color: var(--ink) !important;
        font-family: var(--body) !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        padding: 4px 14px !important;
        box-shadow: 1px 1px 0 rgba(41, 41, 37, 0.08) !important;
        transition: all 0.12s ease-in-out !important;
    }}
    [data-testid="stPills"] button:hover,
    button[data-testid="stBaseButton-pills"]:hover {{
        border-color: var(--red) !important;
        color: var(--red) !important;
        background-color: #fffaf7 !important;
        transform: translateY(-1px) !important;
        box-shadow: 1px 2px 4px rgba(152, 43, 50, 0.15) !important;
    }}
    [data-testid="stPills"] button[aria-pressed="true"],
    button[data-testid="stBaseButton-pills"][aria-pressed="true"] {{
        background-color: var(--red) !important;
        color: #ffffff !important;
        border-color: var(--red) !important;
        box-shadow: 2px 2px 0 #6e1c22 !important;
    }}

    /* Inline code and code blocks: warm parchment palette (never dark-mode black boxes) */
    code, pre,
    [data-testid="stMarkdownContainer"] code,
    [data-testid="stCaptionContainer"] code {{
        background-color: #eee9dd !important;
        color: #982b32 !important;
        border: 1px solid #d5cebf !important;
        border-radius: 3px !important;
        padding: 1px 6px !important;
        font-family: "Consolas", "Courier New", monospace !important;
        font-size: 0.84em !important;
    }}

    /* Form Controls: strict light paper enforcement across inputs, date pickers, number steppers, popovers */
    [data-baseweb="select"] > div,
    [data-baseweb="input"],
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    [data-testid="stDateInput"] > div > div,
    [data-testid="stNumberInput"] > div > div,
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stDateInput > div > div > input,
    .stTextArea > div > div > textarea {{
        background-color: #fffdfa !important;
        border-color: var(--line) !important;
        border-radius: 0 !important;
        color: var(--ink) !important;
        font-family: var(--body) !important;
    }}
    [data-baseweb="select"] > div,
    [data-testid="stDateInput"] > div > div,
    [data-testid="stNumberInput"] > div > div,
    .stTextInput > div > div,
    .stTextArea > div > div {{
        border: 1.5px solid var(--line) !important;
        box-shadow: 2px 2px 0 rgba(41, 41, 37, 0.08) !important;
        background-color: #fffdfa !important;
    }}
    .stTextInput input,
    .stNumberInput input,
    .stDateInput input,
    .stTextArea textarea {{
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        background-color: #fffdfa !important;
    }}
    [data-testid="stNumberInputStepDown"],
    [data-testid="stNumberInputStepUp"],
    button[data-testid="stNumberInputStepDown"],
    button[data-testid="stNumberInputStepUp"] {{
        background-color: #eee9dd !important;
        color: var(--ink) !important;
        border-left: 1px solid var(--line) !important;
        box-shadow: none !important;
    }}
    [data-testid="stNumberInputStepDown"]:hover,
    [data-testid="stNumberInputStepUp"]:hover {{
        background-color: var(--yellow) !important;
        color: var(--red) !important;
    }}

    /* Dropdown menus, popovers, calendars */
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="menu"],
    [data-baseweb="calendar"],
    ul[role="listbox"] {{
        background-color: #fffdfa !important;
        color: var(--ink) !important;
    }}
    ul[role="listbox"] li,
    [data-baseweb="menu"] li {{
        color: var(--ink) !important;
        background-color: #fffdfa !important;
    }}
    ul[role="listbox"] li:hover,
    [data-baseweb="menu"] li:hover {{
        background-color: #f0ebe0 !important;
        color: var(--red) !important;
    }}

    [data-baseweb="select"] > div:focus-within,
    [data-testid="stDateInput"] > div > div:focus-within,
    [data-testid="stNumberInput"] > div > div:focus-within,
    .stTextInput > div > div > input:focus-visible,
    .stNumberInput > div > div > input:focus-visible,
    .stTextArea > div > div > textarea:focus-visible {{
        border-color: var(--red) !important;
        box-shadow: 3px 3px 0 var(--red) !important;
        outline: var(--focus-ring) !important;
        outline-offset: var(--focus-offset) !important;
    }}

    /* All widget, radio, checkbox, and caption labels (prevent OS dark mode white text on light paper) */
    label[data-testid="stWidgetLabel"],
    label[data-testid="stWidgetLabel"] *,
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] label *,
    [data-baseweb="radio"] div,
    [data-baseweb="radio"] p,
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] label *,
    [data-baseweb="checkbox"] div,
    [data-baseweb="checkbox"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {{
        color: var(--ink) !important;
    }}
    label[data-testid="stWidgetLabel"] p {{
        font-family: var(--display) !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        color: var(--ink) !important;
        letter-spacing: -0.02em !important;
    }}

    /* Expanders */
    [data-testid="stExpander"] {{
        background-color: #fffdfa !important;
        border: 1.5px solid var(--line) !important;
        border-radius: 0 !important;
        box-shadow: 3px 3px 0 rgba(41, 41, 37, 0.06) !important;
        margin-bottom: 16px !important;
    }}

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *:not([data-testid="stIconMaterial"]) {{
        font-family: var(--display) !important;
        font-size: 1.05rem !important;
        color: var(--ink) !important;
    }}

    [data-testid="stExpander"] summary [data-testid="stIconMaterial"],
    [data-testid="stIconMaterial"] {{
        font-family: "Material Symbols Rounded" !important;
        font-size: 1.25rem !important;
    }}

    [data-testid="stExpander"] summary:hover,
    [data-testid="stExpander"] summary:hover *:not([data-testid="stIconMaterial"]) {{
        color: var(--red) !important;
    }}

    /* Dataframe and Tables */
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        color-scheme: light !important;
        border: 1.5px solid var(--line) !important;
        box-shadow: 4px 4px 0 rgba(41, 41, 37, 0.08) !important;
        background-color: #ffffff !important;
        color: var(--ink) !important;
    }}

    /* Metrics */
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {{
        font-family: var(--display) !important;
        font-size: clamp(1.25rem, 1.75vw, 1.85rem) !important;
        color: var(--ink) !important;
        letter-spacing: -0.04em !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }}

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricLabel"] p {{
        font-family: var(--body) !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        font-size: 0.74rem !important;
        color: var(--muted) !important;
        font-weight: 700 !important;
    }}

    /* Alerts */
    [data-testid="stAlert"] {{
        border-radius: 0 !important;
        border-left: 4px solid var(--red) !important;
        background-color: var(--panel) !important;
        color: var(--ink) !important;
        box-shadow: 2px 2px 5px rgba(50, 43, 28, 0.08) !important;
    }}
    [data-testid="stAlert"] p {{
        color: var(--ink) !important;
    }}

    /* Hero Layout */
    .hero-container {{
        display: grid;
        grid-template-columns: 1.4fr 0.6fr;
        gap: 45px;
        align-items: start;
        padding: 25px 0 55px;
        position: relative;
        border-bottom: 1px solid var(--line);
        margin-bottom: 30px;
    }}

    .eyebrow {{
        text-transform: uppercase;
        letter-spacing: 0.15em;
        font-size: 0.74rem;
        font-weight: 700;
        color: var(--red);
        margin-bottom: 16px;
        font-family: var(--body);
    }}

    .hero-container h1 {{
        font-size: clamp(3.0rem, 5.2vw, 5.2rem);
        letter-spacing: -0.075em;
        line-height: 1.08;
        margin: 0;
    }}

    .hero-underline {{
        width: 65%;
        height: 34px;
        display: block;
        margin-left: 18%;
        margin-top: -4px;
        fill: none;
        stroke: var(--red);
        stroke-width: 2.2;
    }}

    .hero-actions {{
        display: flex;
        align-items: center;
        gap: 25px;
        margin-top: 34px;
        margin-bottom: 24px;
        flex-wrap: wrap;
    }}

    .hero-caption {{
        font-size: 0.82rem;
        color: var(--muted);
        margin-top: 28px;
        padding-top: 14px;
        border-top: 1px dashed rgba(182, 175, 163, 0.45);
        max-width: 680px;
        font-family: var(--body);
    }}

    .hero-right {{
        position: relative;
        padding-top: 15px;
    }}

    .hero-intro {{
        font-family: var(--display);
        font-size: 1.15rem;
        line-height: 1.6;
        color: var(--ink);
        margin-bottom: 20px;
    }}

    .doodle-star {{
        width: 65px;
        height: 65px;
        position: absolute;
        top: -15px;
        left: -75px;
        fill: none;
        stroke: var(--red);
        stroke-width: 1.8;
    }}

    .hero-photo {{
        width: min(100%, 340px);
        margin: 20px 0 0;
        padding: 8px 8px 11px;
        background: #fffdf8;
        box-shadow: 0 8px 19px rgba(53, 45, 33, 0.15);
        transform: rotate(2deg);
        overflow: hidden;
        position: relative;
        transition: transform .3s ease, box-shadow .3s ease;
        border: 1px solid var(--line);
    }}

    .hero-photo img {{
        display: block;
        width: 100%;
        height: 180px;
        object-fit: cover;
        transition: transform .35s ease;
    }}

    .hero-photo figcaption {{
        padding: 8px 4px 0;
        font-family: var(--display);
        font-size: 0.78rem;
        text-align: center;
        color: var(--blue);
    }}

    .hero-photo:hover {{
        z-index: 3;
        transform: rotate(0deg) scale(1.065);
        box-shadow: 0 0 0 3px #fff9ee, 0 0 22px 5px rgba(228, 182, 83, 0.6), 0 14px 30px rgba(53, 45, 33, 0.25);
    }}

    .hero-photo:hover img {{
        transform: scale(1.06);
    }}

    .sticky {{
        background: var(--yellow);
        padding: 24px 28px;
        width: max-content;
        max-width: 100%;
        font-family: var(--display);
        font-size: 1rem;
        text-align: center;
        transform: rotate(-3deg);
        position: relative;
        margin: 22px 0 0 20px;
        box-shadow: 3px 6px 7px rgba(50, 43, 28, 0.12);
        border: 1px solid #dfd6a8;
    }}

    .tape {{
        position: absolute;
        width: 70px;
        height: 20px;
        background: rgba(237, 230, 194, 0.75);
        top: -10px;
        left: 50%;
        transform: translateX(-50%) rotate(3deg);
    }}

    .hero-arrow {{
        width: 130px;
        position: absolute;
        bottom: -15px;
        left: 55%;
        fill: none;
        stroke: var(--red);
        stroke-width: 1.8;
        stroke-linecap: round;
    }}

    /* Scoped Stats Strip */
    .stats {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        padding: 30px 0 40px;
        border-top: 1px solid var(--line);
        border-bottom: 1px solid var(--line);
        margin: 25px 0 35px;
        gap: 20px;
    }}

    .stat {{
        display: flex;
        flex-direction: column;
        gap: 4px;
    }}

    .stat strong {{
        font-family: var(--display);
        font-size: 2.6rem;
        font-weight: 500;
        letter-spacing: -0.07em;
        line-height: 1;
        color: var(--ink);
    }}

    .stat span {{
        font-size: 0.82rem;
        color: var(--muted);
        line-height: 1.35;
        font-family: var(--body);
    }}

    /* Feature Grid */
    .feature-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 35px 60px;
        margin: 30px 0 45px;
    }}

    .feature {{
        display: flex;
        align-items: flex-start;
        gap: 22px;
    }}

    .feature-icon {{
        display: grid;
        place-items: center;
        width: 48px;
        height: 48px;
        flex: none;
        border: 1.5px solid var(--red);
        border-radius: 50%;
        font-family: var(--display);
        font-size: 1.3rem;
        color: var(--red);
        transform: rotate(-12deg);
    }}

    .feature:nth-child(2) .feature-icon,
    .feature:nth-child(3) .feature-icon {{
        color: var(--blue);
        border-color: var(--blue);
    }}

    .feature h3 {{
        font-family: var(--display);
        font-size: 1.25rem;
        margin: 0 0 8px;
    }}

    .feature p {{
        font-size: 0.88rem;
        color: var(--muted);
        line-height: 1.5;
        margin: 0;
        font-family: var(--body);
    }}

    /* Category Cards */
    .place-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 20px;
        margin-top: 30px;
        margin-bottom: 45px;
    }}

    .place-card {{
        min-width: 0;
        position: relative;
        transition: transform .3s ease;
    }}

    .place-card.lifted {{
        transform: translateY(20px);
    }}

    .place-art {{
        height: 190px;
        border: 8px solid #fff;
        box-shadow: 0 4px 16px rgba(59, 48, 37, 0.12);
        display: block;
        overflow: hidden;
        position: relative;
        margin-bottom: 16px;
        transition: transform .3s ease, box-shadow .3s ease;
    }}

    .place-art img {{
        display: block;
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: center;
        transition: transform .35s ease;
    }}

    .card-kicker {{
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        color: var(--red);
        font-weight: 700;
        display: block;
        font-family: var(--body);
    }}

    .place-card h3 {{
        font-family: var(--display);
        font-size: 1.22rem;
        letter-spacing: -0.04em;
        margin: 6px 0;
    }}

    .place-card p {{
        font-size: 0.85rem;
        color: var(--muted);
        line-height: 1.45;
        font-family: var(--body);
    }}

    .place-card:hover {{
        z-index: 5;
    }}

    .place-card:hover .place-art {{
        transform: translateY(-5px) scale(1.075);
        box-shadow: 0 0 0 3px #fff9ee, 0 0 22px 5px rgba(228, 182, 83, 0.65), 0 13px 25px rgba(53, 45, 33, 0.2);
    }}

    .place-card:hover .place-art img {{
        transform: scale(1.075);
    }}

    /* Workflow Panel */
    .workflow-panel {{
        background: var(--panel);
        border: 1px solid var(--line);
        padding: 38px 40px 44px;
        transform: rotate(-0.4deg);
        margin: 40px 0 50px;
    }}

    .workflow-head {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 30px;
        border-bottom: 1px solid var(--line);
        padding-bottom: 18px;
    }}

    .workflow-head h2 {{
        font-family: var(--display);
        font-size: clamp(1.8rem, 2.8vw, 2.6rem);
        margin: 0;
    }}

    .workflow-head span {{
        color: var(--muted);
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-family: var(--body);
    }}

    .steps {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 30px;
        margin-top: 30px;
    }}

    .step {{
        position: relative;
        padding-right: 20px;
    }}

    .step:not(:last-child):after {{
        content: "→";
        position: absolute;
        right: -16px;
        top: 10px;
        font-family: var(--display);
        font-size: 2rem;
        color: var(--red);
    }}

    .step b {{
        font-family: var(--display);
        font-weight: 500;
        color: var(--red);
        display: inline-grid;
        place-items: center;
        border: 1.5px solid var(--red);
        width: 32px;
        height: 32px;
        transform: rotate(-7deg);
        margin-bottom: 12px;
    }}

    .step h3 {{
        font-family: var(--display);
        font-size: 1.15rem;
        margin: 0 0 8px;
    }}

    .step p {{
        font-size: 0.84rem;
        color: var(--muted);
        line-height: 1.45;
        margin: 0;
        font-family: var(--body);
    }}

    /* Plan Cards */
    .plan-grid {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 25px;
        margin: 25px 0 35px;
    }}

    .plan-card {{
        position: relative;
        border: 1.5px solid var(--line);
        padding: 26px 30px 28px;
        background: rgba(255, 255, 255, 0.7);
        min-height: 270px;
        box-shadow: 4px 4px 0 rgba(41, 41, 37, 0.06);
    }}

    .featured-plan {{
        background: #f1e8b6 !important;
        border-color: var(--red) !important;
        transform: rotate(-0.7deg);
        box-shadow: 4px 6px 12px rgba(50, 43, 28, 0.12);
    }}

    .plan-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid var(--line);
        padding-bottom: 12px;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }}

    .plan-top strong {{
        font-size: 0.75rem;
        color: var(--red);
        font-weight: 700;
    }}

    .plan-number {{
        font-family: var(--display);
        font-size: 3.2rem;
        line-height: 1;
        margin-top: 16px;
        letter-spacing: -0.08em;
    }}

    .plan-card > p {{
        color: var(--muted);
        font-size: 0.8rem;
        margin: 4px 0 15px;
    }}

    .plan-details {{
        display: flex;
        flex-wrap: wrap;
        gap: 10px 18px;
        margin-top: 15px;
    }}

    .plan-details span {{
        font-size: 0.8rem;
        line-height: 1.4;
    }}

    .plan-details b {{
        color: var(--red);
    }}

    .plan-tag {{
        position: absolute;
        top: -15px;
        right: 25px;
        background: var(--red);
        color: white;
        padding: 4px 12px;
        font-family: var(--display);
        font-size: 0.72rem;
        transform: rotate(4deg);
        font-weight: 600;
        box-shadow: 2px 2px 4px rgba(41, 41, 37, 0.2);
    }}

    /* Badges without emojis */
    .tag-synthetic {{
        display: inline-block;
        background: #ede8dc;
        color: var(--ink);
        border: 1px solid #c8c0b2;
        padding: 2px 8px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        font-family: var(--body);
    }}

    .tag-status {{
        display: inline-block;
        background: #e9eff5;
        color: var(--quiet-blue);
        border: 1px solid #b8cbdc;
        padding: 2px 8px;
        font-size: 0.74rem;
        font-weight: 600;
        font-family: var(--body);
    }}

    /* Focus visible */
    a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible {{
        outline: 3px solid var(--blue) !important;
        outline-offset: 3px !important;
    }}

    /* Information grid responsive layout */
    .cr-info-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
    }}
    .cr-info-span-2 {{
        grid-column: span 2;
    }}

    /* Tablet & Mobile Responsive Stabilization (no clipping, truncated metrics, or horizontal overflow) */
    @media (max-width: 992px) {{
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            min-width: min(100%, 240px) !important;
            flex: 1 1 240px !important;
        }}
        [data-testid="stTabs"] [role="tablist"],
        [data-testid="stTabs"] [data-baseweb="tab-list"],
        [data-baseweb="tab-list"] {{
            flex-wrap: wrap !important;
            overflow-x: visible !important;
            row-gap: 4px !important;
        }}
        [data-testid="stTabs"] [role="tablist"] > div,
        [data-baseweb="tab-list"] > div {{
            flex-wrap: wrap !important;
        }}
        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            display: none !important;
        }}
        [data-baseweb="tab"] {{
            padding: 8px 12px !important;
            font-size: 0.94rem !important;
        }}
        [data-testid="stMetricValue"] * {{
            font-size: clamp(1.35rem, 2.5vw, 2.05rem) !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }}
        [data-testid="stMetricLabel"] *,
        [data-testid="stMetricLabel"] p {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }}
    }}

    @media (max-width: 900px) {{
        .hero-container {{
            grid-template-columns: 1fr;
            gap: 25px;
        }}
        .doodle-star, .hero-arrow {{
            display: none !important;
        }}
        .sticky {{
            margin-left: 0 !important;
        }}
        .workflow-panel {{
            transform: none !important;
            padding: 24px 18px !important;
        }}
        .stats {{
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }}
        .place-grid {{
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }}
        .feature-grid {{
            grid-template-columns: 1fr;
            gap: 20px;
        }}
        .steps {{
            grid-template-columns: 1fr;
            gap: 20px;
        }}
        .plan-grid {{
            grid-template-columns: 1fr;
        }}
    }}

    @media (max-width: 767.98px) {{
        .cr-info-grid {{
            grid-template-columns: 1fr;
        }}
        .cr-info-span-2 {{
            grid-column: span 1;
        }}
    }}

    @media (max-width: 540px) {{
        .stats {{
            grid-template-columns: 1fr;
        }}
        .place-grid {{
            grid-template-columns: 1fr;
        }}
        .place-card.lifted {{
            transform: none;
        }}
    }}

    /* Protect Plotly charts from clipping or global CSS overrides */
    [data-testid="stPlotlyChart"],
    [data-testid="stPlotlyChart"] .js-plotly-plot,
    [data-testid="stPlotlyChart"] .plot-container {{
        width: 100% !important;
        max-width: 100% !important;
        overflow: visible !important;
    }}

    /* Reduced motion: never apply transform: none to * (which breaks SVG/Plotly transforms) */
    @media (prefers-reduced-motion: reduce) {{
        html {{
            scroll-behavior: auto !important;
        }}
        *, *:before, *:after {{
            transition: none !important;
            animation: none !important;
        }}
        .cr-nav-link:hover,
        .cr-nav-link.is-active,
        [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,
        [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"]:hover,
        .hero-photo:hover,
        .hero-photo:hover img,
        .place-card:hover .place-art,
        .place-card:hover .place-art img,
        .button:hover,
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stPills"] button:hover,
        [data-testid="stSidebarCollapseButton"] button:hover,
        [data-testid="stExpandSidebarButton"]:hover {{
            transform: none !important;
        }}
    }}

    {reduced_motion_css}
</style>
    """
    return css


def _nav_to_view(view_key: str) -> None:
    """Update session state and query params without triggering a browser HTTP reload."""
    st.session_state["active_view"] = view_key
    st.session_state["_last_url_view"] = view_key
    st.query_params["view"] = view_key


def _toggle_rail_mode() -> None:
    """Toggle persistent desktop icon-rail sidebar state without resetting active route."""
    cur = bool(st.session_state.get("sidebar_rail_mode", False))
    st.session_state["sidebar_rail_mode"] = not cur


def _inject_mobile_drawer_a11y() -> None:
    """Bind idempotent mobile drawer Escape-to-close and focus management in parent context."""
    import json

    parent_js = """
(function() {
    if (window.__crDrawerListenersActive) return;
    window.__crDrawerListenersActive = true;
    document.documentElement.setAttribute('data-cr-drawer-a11y', 'ready');

    function isMobile() {
        return (window.innerWidth || document.documentElement.clientWidth || 1024) < 768;
    }

    function focusSidebarNav() {
        [60, 180, 320].forEach(function(ms) {
            setTimeout(function() {
                if (!isMobile()) return;
                var closeOpen = document.querySelector(
                    'button[aria-label="Collapse sidebar"][aria-expanded="true"],' +
                    '[data-testid="stSidebarCollapseButton"] button[aria-expanded="true"]'
                );
                if (!closeOpen) return;
                var firstNav = document.querySelector(
                    '[data-testid="stSidebar"] [class*="st-key-nav_btn_"] button,' +
                    '[data-testid="stSidebar"] button[data-testid^="stBaseButton-primary"],' +
                    '[data-testid="stSidebar"] button[data-testid^="stBaseButton-secondary"],' +
                    'button[aria-label="Collapse sidebar"]'
                );
                if (firstNav) firstNav.focus({ preventScroll: true });
            }, ms);
        });
    }

    function onEsc(e) {
        if (e.key !== 'Escape' || !isMobile()) return;
        var closeBtn = document.querySelector(
            'button[aria-label="Collapse sidebar"][aria-expanded="true"],' +
            '[data-testid="stSidebarCollapseButton"] button[aria-expanded="true"]'
        );
        if (!closeBtn) return;
        e.preventDefault();
        e.stopPropagation();
        setTimeout(function() {
            closeBtn.click();
            setTimeout(function() {
                var openBtn = document.querySelector(
                    '[data-testid="stExpandSidebarButton"] button,' +
                    'button[data-testid="stExpandSidebarButton"],' +
                    '[data-testid="stExpandSidebarButton"]'
                );
                if (openBtn) openBtn.focus({ preventScroll: true });
            }, 120);
        }, 0);
    }

    function onExpandTrigger(e) {
        if (!isMobile()) return;
        var t = e.target && e.target.closest ? e.target.closest('[data-testid="stExpandSidebarButton"], button[aria-label="Expand sidebar"]') : null;
        if (t) focusSidebarNav();
    }
    window.addEventListener('keydown', onEsc, true);
    document.addEventListener('keydown', onEsc, true);
    document.addEventListener('mousedown', onExpandTrigger, true);
    document.addEventListener('click', onExpandTrigger, true);
})();
"""
    components.html(
        f"""
        <script>
        (function() {{
            var p = window.parent;
            var doc = p && p.document;
            if (!doc || !doc.head) return;
            if (p.__crDrawerA11yParentV4) return;
            p.__crDrawerA11yParentV4 = true;
            var s = doc.createElement('script');
            s.id = 'cr-mobile-drawer-a11y';
            s.textContent = {json.dumps(parent_js)};
            doc.head.appendChild(s);
        }})();
        </script>
        """,
        height=1,
    )


def render_sidebar_navigation(active_view: str) -> None:
    """Render zero-flicker SPA sidebar navigation with unified SVG rail and accessible drawer."""
    active_norm = active_view.strip().lower()
    is_rail = bool(st.session_state.get("sidebar_rail_mode", False))
    _inject_mobile_drawer_a11y()

    groups = [
        {
            "name": "APPLICATION",
            "items": [
                ("overview", "Overview"),
                ("discover", "Discover"),
                ("planner", "Planner"),
                ("compare", "Compare"),
            ],
        },
        {
            "name": "DEV SYLLABUS (U1-U5)",
            "items": [
                ("datasets", "Datasets (Unit 1)"),
                ("insights", "DEV Analytics (U2-U4)"),
                ("devlab", "DEV Lab (U5 + AI)"),
            ],
        },
        {
            "name": "SYSTEM",
            "items": [
                ("settings", "Settings"),
                ("information", "Information"),
            ],
        },
    ]

    st.sidebar.markdown(
        """
        <div class="cr-sidebar-brand">
            <div class="cr-brand-title" title="CultureRoute"><span class="cr-brand-full">Culture<span>Route</span></span><span class="cr-brand-mini">CR</span></div>
            <div class="cr-brand-subtitle">DEV AAT · Karnataka Tourism Study</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.button(
        "Expand navigation" if is_rail else "Collapse to Icon Rail",
        key="btn_sidebar_rail_toggle",
        help="Expand navigation labels" if is_rail else "Collapse to persistent icon rail",
        type="secondary",
        use_container_width=True,
        on_click=_toggle_rail_mode,
    )

    for g in groups:
        st.sidebar.markdown(
            f'<div class="cr-nav-group-title" style="margin-top:3px;">{g["name"]}</div>',
            unsafe_allow_html=True,
        )
        for key, label in g["items"]:
            is_active = (active_norm == key) or (active_norm == label.lower())
            if key == "devlab" and active_norm in ["lab", "study", "devlab"]:
                is_active = True
            elif key == "insights" and active_norm in ["insights", "model", "prediction", "prediction model"]:
                is_active = True
            elif key == "information" and active_norm in ["information", "info"]:
                is_active = True

            st.sidebar.button(
                label,
                key=f"nav_btn_{key}",
                help=label,
                type="primary" if is_active else "secondary",
                use_container_width=True,
                on_click=_nav_to_view,
                args=(key,),
            )

    st.sidebar.markdown(
        """
        <div class="sticky" style="background: #eee3a6; padding: 6px 8px; font-family: 'Trebuchet MS', 'Segoe UI', sans-serif; font-size: 0.68rem; line-height: 1.2; color: #292925; transform: rotate(-1deg); position: relative; margin: 6px 2px 2px; box-shadow: 1px 2px 5px rgba(50, 43, 28, 0.10); border: 1px solid #dfd6a8;">
            <span class="tape" style="position: absolute; width: 36px; height: 10px; background: rgba(237, 230, 194, 0.8); top: -5px; left: 50%; transform: translateX(-50%) rotate(1.5deg);"></span>
            <div style="font-size: 0.62rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #982b32; margin-bottom: 2px;">Karnataka-Only Scope</div>
            <p style="margin: 0; font-family: 'Trebuchet MS', 'Segoe UI', sans-serif; font-size: 0.68rem; line-height: 1.25; color: #292925;">
                4 Karnataka cities · 13 raw CSV/JSON files (read-only on disk).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_banner(
    section_key: str,
    title_html: str,
    subtitle: str = "",
    kicker: str = "",
) -> None:
    """Render an authoritative editorial section banner with aligned local SVG icon badge."""
    icon_svg = SECTION_ICONS.get(section_key.lower().strip(), "")
    kicker_part = f'<span class="cr-eyebrow-text">{kicker}</span>' if kicker else ""
    subtitle_part = f'<p class="cr-section-subtitle">{subtitle}</p>' if subtitle else ""

    html = (
        '<div class="cr-section-banner">'
        '<div class="cr-section-eyebrow">'
        f'<span class="cr-section-icon" aria-hidden="true">{icon_svg}</span>'
        f'{kicker_part}'
        '</div>'
        f'<h1 class="editorial-heading cr-section-title">{title_html}</h1>'
        f'{subtitle_part}'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_editorial_hero() -> None:
    """Render the editorial split hero with truthful demo actions, framed photo, and taped sticky note."""
    img_landscape = get_asset_base64("green-landscape.jpg")

    html = f"""
    <div class="hero-container">
        <div>
            <div class="eyebrow">Cultural tourism / Karnataka / DEV AAT</div>
            <h1 class="editorial-heading">Explore Karnataka&rsquo;s<br>cultural <em>heritage routes.</em></h1>
            <svg class="hero-underline" viewBox="0 0 460 34" aria-hidden="true">
                <path d="M4 22C115 6 294 8 455 16M72 31c111-14 256-13 361-7"/>
            </svg>
            <p class="hero-caption">
                A clean cultural-tourism application and Data Exploration &amp; Visualization (DEV Units 1&ndash;5) workbench
                built exclusively on the 13-file Karnataka dataset across Bengaluru, Gokarna, Hampi, and Mysuru.
            </p>
            <div style="display: flex; gap: 10px; flex-wrap: wrap; margin-top: 16px;">
                <span class="tag-synthetic">4 Karnataka Cities</span>
                <span class="tag-synthetic">60 Listed Attractions</span>
                <span class="tag-synthetic">13 Raw CSV/JSON Files</span>
                <span class="tag-synthetic">1,770 Verified Rows</span>
            </div>
        </div>
        <div class="hero-right">
            <svg class="doodle-star" viewBox="0 0 100 100" aria-hidden="true">
                <path d="M50 4 59 34 88 15 72 43 99 52 69 59 83 88 55 70 45 99 40 68 8 82 29 55 1 43 34 40 20 11 46 31Z"/>
            </svg>
            <p class="hero-intro">
                Part 1 solves day-trip discovery, planning, and comparison across Karnataka.
                Part 2 demonstrates Units 1&ndash;5 DEV concepts, code execution, and local AI analysis.
            </p>
            <figure class="hero-photo">
                <img src="{img_landscape}" alt="Regional Karnataka landscape illustration" />
                <figcaption>Bengaluru · Gokarna · Hampi · Mysuru</figcaption>
            </figure>
            <div class="sticky">
                4 Karnataka cities.<br>3 core app features.
                <span class="tape" aria-hidden="true"></span>
            </div>
        </div>
        <svg class="hero-arrow" viewBox="0 0 150 85" aria-hidden="true">
            <path d="M5 29c56-36 82 5 39 30-25 14-34-26 14-26 27 0 42 22 70 33m-17-17 17 17-23 4"/>
        </svg>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_scoped_stats(
    cities: int = 4,
    attractions: int = 60,
    legs: int = 424,
    rows: int = 1770,
    files: int = 13,
    cultural_listings: str = "20.0%",
    cultural_stops: str = "18.9%",
    trips: int = 39,
) -> None:
    """Render the 8 audited Karnataka dataset statistics on Overview."""
    html = f"""
    <section class="stats" aria-label="Karnataka dataset scope">
        <div class="stat">
            <strong>{cities}</strong>
            <span>Karnataka cities<br>(Bengaluru, Gokarna, Hampi, Mysuru)</span>
        </div>
        <div class="stat">
            <strong>{attractions}</strong>
            <span>listed attractions<br>(15 per city catalog)</span>
        </div>
        <div class="stat">
            <strong>{legs}</strong>
            <span>directed travel legs<br>(cab &amp; walk matrix)</span>
        </div>
        <div class="stat">
            <strong>{rows:,}</strong>
            <span>total dataset rows<br>across {files} CSV/JSON files</span>
        </div>
    </section>

    <section class="stats" style="margin-top: -30px; border-top: none;" aria-label="Karnataka cultural shares">
        <div class="stat">
            <strong>{cultural_listings}</strong>
            <span>Cultural POI Share<br>12 of 60 catalog attractions</span>
        </div>
        <div class="stat">
            <strong>{cultural_stops}</strong>
            <span>Planned Cultural Stops<br>55 of 291 scheduled stops</span>
        </div>
        <div class="stat">
            <strong>{trips}</strong>
            <span>Recorded Trips<br>37 non-cancelled itineraries</span>
        </div>
        <div class="stat">
            <strong>Units 1-5</strong>
            <span>Complete DEV Syllabus<br>Interactive labs + Local AI</span>
        </div>
    </section>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_feature_grid() -> None:
    """Render the clean 3 Core App Features + DEV Syllabus split matching the problem statement."""
    html = """
    <div style="margin-top: 30px;">
        <div class="eyebrow">Application &amp; DEV Syllabus Split</div>
        <h2 class="editorial-heading" style="margin-top: 0;">Three core features,<br>five syllabus <em>units</em></h2>
        <p style="color: var(--muted); max-width: 580px; margin-top: -5px; font-size: 0.95rem;">
            Keep the cultural-tourism problem statement clean up front, and inspect every DEV concept cleanly below.
        </p>
    </div>
    <div class="feature-grid">
        <article class="feature">
            <span class="feature-icon" aria-hidden="true">01</span>
            <div>
                <h3>Feature 1 · Attraction Discovery</h3>
                <p>
                    Filter Karnataka attractions across Bengaluru, Gokarna, Hampi, and Mysuru by cultural category,
                    entry fee status, and step-free accessibility, paired with spatial maps.
                </p>
            </div>
        </article>
        <article class="feature">
            <span class="feature-icon" aria-hidden="true">02</span>
            <div>
                <h3>Feature 2 · Cultural Day Planner</h3>
                <p>
                    Generate deterministic cab or walk day itineraries from recorded travel-matrix legs,
                    respecting opening hours, time window, and INR budget constraints.
                </p>
            </div>
        </article>
        <article class="feature">
            <span class="feature-icon" aria-hidden="true">03</span>
            <div>
                <h3>Feature 3 · Trade-Off Comparison</h3>
                <p>
                    Compare Plan A (Fastest Time) side-by-side against Plan B (Most Cultural Stops)
                    to measure exact minutes, INR cost, and CO2 carbon trade-offs.
                </p>
            </div>
        </article>
        <article class="feature">
            <span class="feature-icon" aria-hidden="true">04</span>
            <div>
                <h3>DEV Units 1-5 + Safe Lab &amp; Local AI</h3>
                <p>
                    Complete syllabus coverage on untouched raw files: Data types &amp; cleaning (U1-U2),
                    Descriptive stats, correlation &amp; TSA baselines (U3), Wilke visuals (U4), and DSL/SQL Lab + Ollama AI (U5).
                </p>
            </div>
        </article>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_category_cards() -> None:
    """Render the four photographic category cards with live Karnataka attraction counts."""
    import pandas as pd

    img_fort = get_asset_base64("heritage-fort.avif")
    img_museum = get_asset_base64("museum-interior.jpg")
    img_temple = get_asset_base64("golden-temple.jpg")
    img_food = get_asset_base64("local-food.jpg")

    poi_csv = Path(__file__).resolve().parent.parent / "karnataka_data" / "karnataka_attractions_poi.csv"
    counts = {"heritage": 0, "museum": 0, "religious": 0, "food": 0}
    total_pois = 60
    if poi_csv.exists():
        df_c = pd.read_csv(poi_csv)
        total_pois = len(df_c)
        vc = df_c["poi_category"].value_counts().to_dict()
        for k in counts:
            counts[k] = int(vc.get(k, 0))

    def _fmt(cat: str) -> str:
        n = counts[cat]
        pct = (n / max(total_pois, 1)) * 100.0
        return f"{n} / {total_pois} Karnataka POIs ({pct:.1f}%)"

    html = f"""
    <div style="margin-top: 35px;">
        <div class="eyebrow">Indexed Cultural Categories</div>
        <h2 class="editorial-heading" style="margin-top: 0;">Culture is in the <em>details</em></h2>
        <p style="color: var(--muted); max-width: 580px; margin-top: -5px; font-size: 0.95rem;">
            Exact category shares across the {total_pois} attractions indexed across Bengaluru, Gokarna, Hampi, and Mysuru.
        </p>
    </div>
    <div class="place-grid">
        <article class="place-card">
            <div class="place-art">
                <img src="{img_fort}" alt="Historic stone fort rising above a city" loading="lazy" />
            </div>
            <span class="card-kicker">01 / Heritage &amp; Forts</span>
            <h3>Stories in stone</h3>
            <p>Explore historic forts and monuments in the Karnataka catalog. ({_fmt("heritage")})</p>
        </article>
        <article class="place-card lifted">
            <div class="place-art">
                <img src="{img_museum}" alt="Ornate heritage interior with decorative walls" loading="lazy" />
            </div>
            <span class="card-kicker">02 / Museums &amp; Galleries</span>
            <h3>Rooms to remember</h3>
            <p>Inspect gallery and museum listings with entry fees and hours. ({_fmt("museum")})</p>
        </article>
        <article class="place-card">
            <div class="place-art">
                <img src="{img_temple}" alt="Historic temple complex photography" loading="lazy" />
            </div>
            <span class="card-kicker">03 / Religious Sites</span>
            <h3>Places of meaning</h3>
            <p>Explore sacred heritage temples and shrines across the 4 cities. ({_fmt("religious")})</p>
        </article>
        <article class="place-card">
            <div class="place-art">
                <img src="{img_food}" alt="Traditional regional meal" loading="lazy" />
            </div>
            <span class="card-kicker">04 / Food Experiences</span>
            <h3>Local flavor, local context</h3>
            <p>Find culinary venues that fit time and budget constraints. ({_fmt("food")})</p>
        </article>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_workflow_panel() -> None:
    """Render the 3-step workflow panel matching the prototype."""
    html = """
    <div class="workflow-panel">
        <div class="workflow-head">
            <h2 class="editorial-heading">How CultureRoute works</h2>
            <span>From a city to a route to its evidence</span>
        </div>
        <div class="steps">
            <div class="step">
                <b>1</b>
                <h3>Pick a Karnataka City</h3>
                <p>Choose Bengaluru, Gokarna, Hampi, or Mysuru along with your visit date, budget, and transport mode.</p>
            </div>
            <div class="step">
                <b>2</b>
                <h3>Shape the day</h3>
                <p>Evaluate recorded directed matrix legs, attraction opening hours, wait times, and entry fees.</p>
            </div>
            <div class="step">
                <b>3</b>
                <h3>See the reasoning</h3>
                <p>Compare Plan A (fastest) against Plan B (most cultural stops). Trace numbers to source data.</p>
            </div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
