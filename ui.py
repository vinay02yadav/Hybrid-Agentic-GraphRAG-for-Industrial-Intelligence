import os
import shutil
import tempfile
import json
import logging
import re
import html as html_lib
import threading
import traceback
from urllib.parse import urlparse

import streamlit as st
import yaml
from telemetry import record_timing, telemetry_file_path
try:
    from answer_mode_compat import invoke_with_answer_mode
except ImportError:
    from .answer_mode_compat import invoke_with_answer_mode
try:
    from yaml_reader import validate_application_config
except ImportError:
    from .yaml_reader import validate_application_config
try:
    from grounding import build_source_label_map, source_label_for_document
except ImportError:
    from .grounding import build_source_label_map, source_label_for_document

logger = logging.getLogger(__name__)
PLANTOPS_RAGAS_DEBUG_UI_FIX = "RECOVERED_WARNINGS_ARE_NOT_FAILURES"
PLANTOPS_METRIC_READABILITY = "LARGER_METRIC_LABELS_AND_VALUES"

PLANTOPS_UI_DESIGN = "GLASS_CONSOLE_2026.12.14_REFRESH"

try:
    with open(os.path.join(os.path.dirname(__file__), "application.yaml"), encoding="utf-8") as config_file:
        UI_CONFIG = validate_application_config(yaml.safe_load(config_file) or {})
    UI_CONFIG_ERROR = ""
except Exception as exc:
    UI_CONFIG = {}
    UI_CONFIG_ERROR = f"{type(exc).__name__}: {exc}"
    logger.exception("Could not load UI defaults from application.yaml")



st.set_page_config(
    page_title="PlantOps | Operations Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Confirm telemetry is alive as soon as the app is opened. Streamlit reruns the
# script on interaction, so write one marker per browser session only.
if not st.session_state.get("_telemetry_session_started", False):
    st.session_state["_telemetry_session_started"] = True
    # Do not block Streamlit's first page render on a synchronous append to
    # Google Drive's FUSE mount. This marker is diagnostic only; all pipeline
    # telemetry remains recorded by the normal telemetry calls.
    threading.Thread(
        target=record_timing,
        args=("ui_session_started", 0.0),
        kwargs={
            "status": "ok",
            "persistent": str(telemetry_file_path()).startswith("/content/drive/"),
        },
        name="ui-session-telemetry",
        daemon=True,
    ).start()

# Streamlit's dedicated HTML renderer is required here.  The prior UI sent
# raw HTML/CSS through st.markdown(), which the deployed frontend displayed as
# literal text.  This app already requires st.fragment, so its Streamlit version
# is new enough to provide st.html (introduced before st.fragment).
if not callable(getattr(st, "html", None)):
    raise RuntimeError(
        "PlantOps UI requires a Streamlit version that supports st.html(). "
        "Upgrade Streamlit to >= 1.37 before launching this UI."
    )

st.html(
    """
    <style>
    :root {
        color-scheme: dark;
        --po-bg: #0b1016;
        --po-surface: rgba(20, 29, 40, .78);
        --po-surface-solid: #141d28;
        --po-surface-soft: rgba(255, 255, 255, .035);
        --po-border: rgba(178, 202, 226, .12);
        --po-border-strong: rgba(178, 202, 226, .20);
        --po-text: #edf3f8;
        --po-muted: #9aaaba;
        --po-subtle: #718295;
        --po-accent: #9bc8ef;
        --po-accent-soft: rgba(133, 190, 235, .13);
        --po-good: #9bd9c4;
        --po-warn: #e5c48f;
        --po-bad: #e59b9b;
        --po-radius: 16px;
        --po-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--po-bg) !important;
        color: var(--po-text) !important;
    }
    .stApp {
        color: var(--po-text);
        background:
            radial-gradient(ellipse at 50% -18%, rgba(92, 142, 190, .16), transparent 48%),
            linear-gradient(180deg, #0c121a 0%, #0b1016 44%, #0b1016 100%);
    }
    [data-testid="stHeader"] { background: rgba(11, 16, 22, .72) !important; }
    [data-testid="stToolbar"] { right: 1rem; }
    .main .block-container {
        max-width: 1220px;
        padding: 1.5rem 2.15rem 7rem;
    }
    h1, h2, h3, h4 { color: var(--po-text) !important; letter-spacing: -.035em; }
    h1 { font-weight: 720 !important; }
    h2 { font-size: 1.15rem !important; font-weight: 680 !important; }
    h3 { font-size: 1rem !important; font-weight: 680 !important; }
    p, li, label, [data-testid="stMarkdownContainer"] { color: var(--po-text); }
    [data-testid="stMarkdownContainer"] p { line-height: 1.72; }
    [data-testid="stCaptionContainer"] p, .stCaption { color: var(--po-muted) !important; }
    hr { border-color: var(--po-border) !important; margin: 1.05rem 0 !important; }

    /* Header and page identity */
    .po-topbar {
        display: flex;
        align-items: center;
        gap: 12px;
        min-height: 60px;
        padding: 9px 13px;
        margin: 0 0 29px;
        border: 1px solid var(--po-border);
        border-radius: 17px;
        background: linear-gradient(135deg, rgba(27, 39, 54, .78), rgba(17, 25, 36, .68));
        box-shadow: 0 12px 36px rgba(0, 0, 0, .18), inset 0 1px 0 rgba(255,255,255,.045);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    .po-brand-mark {
        width: 37px;
        height: 37px;
        flex: 0 0 37px;
        display: grid;
        place-items: center;
        border: 1px solid rgba(155, 200, 239, .27);
        border-radius: 12px;
        background: linear-gradient(145deg, rgba(155, 200, 239, .19), rgba(155, 200, 239, .055));
        color: #d8edff;
        font: 750 15px/1 ui-sans-serif, system-ui, sans-serif;
        letter-spacing: -.06em;
    }
    .po-brand-kicker, .po-micro-label {
        color: var(--po-muted);
        font: 650 9px/1.4 ui-sans-serif, system-ui, sans-serif;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .po-brand-name {
        margin-top: 2px;
        color: var(--po-text);
        font-size: 16px;
        font-weight: 720;
        line-height: 1.15;
        letter-spacing: -.04em;
    }
    .po-brand-name span {
        margin-left: 7px;
        color: var(--po-subtle);
        font: 600 9px ui-sans-serif, system-ui, sans-serif;
        letter-spacing: .08em;
    }
    .po-topbar-spacer { flex: 1; }
    .po-topbar-right { display: flex; align-items: center; gap: 8px; }
    .po-connection-pill, .po-mode-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 7px 10px;
        border: 1px solid var(--po-border);
        border-radius: 999px;
        color: #c7d4e0;
        background: rgba(255,255,255,.035);
        font: 650 9px ui-sans-serif, system-ui, sans-serif;
        letter-spacing: .075em;
        white-space: nowrap;
    }
    .po-mode-pill { color: #d8eaff; background: var(--po-accent-soft); border-color: rgba(155,200,239,.2); }
    .po-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--po-subtle); }
    .po-dot.is-ready { background: var(--po-good); box-shadow: 0 0 0 3px rgba(155,217,196,.11); }
    .po-dot.is-offline { background: var(--po-warn); }

    .po-page-heading { margin: 0 0 20px; }
    .po-page-heading .po-micro-label { color: #a8c9e6; }
    .po-page-title-row { display: flex; align-items: baseline; justify-content: space-between; gap: 18px; margin-top: 7px; }
    .po-page-title {
        color: #f0f5fb;
        font-size: clamp(27px, 3.2vw, 35px);
        font-weight: 720;
        letter-spacing: -.06em;
        line-height: 1.13;
    }
    .po-page-subtitle { max-width: 800px; margin-top: 8px; color: #9cabb9; font-size: 13px; line-height: 1.65; }
    .po-heading-note { color: var(--po-subtle); font: 600 9px ui-sans-serif, system-ui, sans-serif; letter-spacing: .08em; white-space: nowrap; }

    /* One compact system summary replaces the previous four dashboard tiles. */
    .po-status-strip {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin: 18px 0 25px;
        padding: 10px 12px;
        border: 1px solid var(--po-border);
        border-radius: 13px;
        background: rgba(255,255,255,.025);
    }
    .po-status-chip {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        min-height: 25px;
        padding: 4px 9px;
        border: 1px solid rgba(178,202,226,.09);
        border-radius: 999px;
        color: #b7c5d2;
        background: rgba(255,255,255,.025);
        font-size: 10px;
        line-height: 1.3;
        white-space: nowrap;
    }
    .po-status-chip strong { color: #e1edf8; font-weight: 650; }
    .po-status-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--po-subtle); }
    .po-status-dot.is-ready { background: var(--po-good); }
    .po-status-dot.is-offline { background: var(--po-warn); }

    .po-empty-card, .po-welcome {
        margin: 15px 0 23px;
        padding: 23px 25px;
        border: 1px solid var(--po-border);
        border-radius: 18px;
        background: linear-gradient(140deg, rgba(26, 39, 54, .75), rgba(16, 24, 34, .62));
        box-shadow: 0 14px 38px rgba(0,0,0,.14), inset 0 1px 0 rgba(255,255,255,.045);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
    }
    .po-empty-kicker { color: #a9cce9; font: 650 9px ui-sans-serif, system-ui, sans-serif; letter-spacing: .13em; }
    .po-empty-title { margin-top: 8px; color: #eef5fb; font-size: clamp(20px, 2.4vw, 26px); font-weight: 690; letter-spacing: -.045em; line-height: 1.22; }
    .po-empty-copy { max-width: 760px; margin-top: 8px; color: #a8b6c4; font-size: 12px; line-height: 1.7; }

    .po-section-line {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin: 23px 0 12px;
        padding-bottom: 9px;
        border-bottom: 1px solid var(--po-border);
    }
    .po-section-line strong { color: #d8e4f0; font: 650 10px ui-sans-serif, system-ui, sans-serif; letter-spacing: .1em; }
    .po-section-line span { color: var(--po-subtle); font: 550 9px ui-sans-serif, system-ui, sans-serif; letter-spacing: .035em; }

    /* Conversation surface */
    div[data-testid="stChatMessage"] {
        padding: 17px 19px;
        margin: 0 0 12px;
        border: 1px solid var(--po-border);
        border-radius: 16px;
        background: linear-gradient(145deg, rgba(23, 33, 46, .78), rgba(16, 24, 34, .76));
        box-shadow: 0 8px 24px rgba(0,0,0,.10), inset 0 1px 0 rgba(255,255,255,.025);
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { line-height: 1.76; font-size: 13px; }
    div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        max-width: 82%;
        margin-left: auto;
        background: linear-gradient(145deg, rgba(31, 48, 66, .76), rgba(21, 33, 47, .74));
        border-color: rgba(155,200,239,.15);
    }
    div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        border-color: rgba(178,202,226,.11);
    }
    .po-message-band {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        margin: 0 0 11px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(178,202,226,.09);
        color: #9dafc0;
        font: 650 9px ui-sans-serif, system-ui, sans-serif;
        letter-spacing: .09em;
        text-transform: uppercase;
    }
    .po-message-band .po-message-state { color: var(--po-good); }
    .po-source-block { margin-top: 14px; padding-top: 11px; border-top: 1px solid var(--po-border); }
    .po-source-label { margin-bottom: 8px; color: #93a7b9; font: 650 9px ui-sans-serif, system-ui, sans-serif; letter-spacing: .09em; }
    .po-source-chips { display: flex; flex-wrap: wrap; gap: 6px; }
    .po-source-chip {
        display: inline-block;
        padding: 5px 9px;
        border: 1px solid rgba(155,200,239,.15);
        border-radius: 999px;
        background: rgba(155,200,239,.055);
        color: #c8ddef;
        font: 550 10px ui-sans-serif, system-ui, sans-serif;
        overflow-wrap: anywhere;
    }
    .po-passage-head { display: flex; align-items: center; gap: 9px; margin: 2px 0 8px; }
    .po-passage-index { color: var(--po-accent); font: 650 10px var(--po-mono); }
    .po-passage-source { color: #dce8f3; font-size: 11px; font-weight: 650; }
    .po-passage-body { padding: 12px 14px; margin-bottom: 12px; border: 1px solid var(--po-border); border-radius: 11px; background: rgba(255,255,255,.025); color: #b9c7d4; font-size: 11px; line-height: 1.65; white-space: pre-wrap; overflow-wrap: anywhere; }

    /* Evaluation metrics and progress */
    .po-eval-header {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        align-items: center;
        margin: 8px 0 12px;
        color: #a9b9c8;
        font: 650 9px ui-sans-serif, system-ui, sans-serif;
        letter-spacing: .09em;
        text-transform: uppercase;
    }
    .po-eval-header span:last-child { color: #8295a8; letter-spacing: .04em; }
    [data-testid="stMetric"] {
        min-height: 108px;
        padding: 17px 18px;
        border: 1px solid var(--po-border) !important;
        border-radius: 14px;
        background: linear-gradient(145deg, rgba(25, 38, 53, .78), rgba(16, 24, 34, .76));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.045), 0 8px 22px rgba(0,0,0,.10);
    }
    [data-testid="stMetricLabel"] p {
        color: #b3c2d0 !important;
        font: 650 13px/1.35 ui-sans-serif, system-ui, sans-serif !important;
        letter-spacing: .025em;
        margin-bottom: 7px !important;
    }
    [data-testid="stMetricValue"] {
        color: #f4f9ff !important;
        font: 780 clamp(1.9rem, 2.65vw, 2.2rem)/1.12 ui-sans-serif, system-ui, sans-serif !important;
        letter-spacing: -.035em;
        text-shadow: 0 2px 16px rgba(141, 209, 226, .10);
    }
    [data-testid="stMetricValue"] > div {
        font-size: inherit !important;
        line-height: inherit !important;
        font-weight: inherit !important;
    }
    .po-run-status {
        display: flex; align-items: center; gap: 11px; padding: 11px 13px;
        margin: 0 0 10px; border: 1px solid var(--po-border);
        border-radius: 12px; background: rgba(155,200,239,.055);
    }
    .po-run-led { width: 7px; height: 7px; flex: 0 0 7px; border-radius: 50%; background: var(--po-accent); box-shadow: 0 0 0 4px rgba(155,200,239,.10); }
    .po-run-status.is-complete .po-run-led { background: var(--po-good); box-shadow: 0 0 0 4px rgba(155,217,196,.10); }
    .po-run-status.is-error .po-run-led { background: var(--po-bad); box-shadow: 0 0 0 4px rgba(229,155,155,.10); }
    .po-run-copy { min-width: 0; }
    .po-run-stage { color: #c8e1f5; font: 650 9px ui-sans-serif, system-ui, sans-serif; letter-spacing: .08em; }
    .po-run-status.is-complete .po-run-stage { color: var(--po-good); }
    .po-run-status.is-error .po-run-stage { color: var(--po-bad); }
    .po-run-message { margin-top: 4px; color: #aab9c7; font-size: 11px; line-height: 1.5; }

    /* Sidebar: functional controls, quiet hierarchy, no dashboard chrome. */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111925 0%, #0e151f 100%) !important;
        border-right: 1px solid var(--po-border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: .65rem; }
    [data-testid="stSidebarContent"] { padding: .85rem .9rem 1.3rem; }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #e5edf5 !important; font-size: 13px !important; letter-spacing: -.015em; }
    [data-testid="stSidebar"] h3 { margin-top: .12rem; }
    .po-side-brand { display: flex; align-items: center; gap: 10px; padding: 8px 5px 13px; margin-bottom: 11px; border-bottom: 1px solid var(--po-border); }
    .po-side-mark { display: grid; place-items: center; width: 36px; height: 36px; flex: 0 0 36px; border: 1px solid rgba(155,200,239,.23); border-radius: 11px; background: rgba(155,200,239,.08); color: #d9ecfb; font: 700 13px ui-sans-serif, system-ui, sans-serif; }
    .po-side-name { color: #edf4fb; font-size: 15px; font-weight: 700; letter-spacing: -.035em; }
    .po-side-sub { margin-top: 3px; color: #8fa1b3; font: 550 8px ui-sans-serif, system-ui, sans-serif; letter-spacing: .08em; }
    .po-side-section { margin: 12px 0 7px; color: #91a6b9; font: 650 9px ui-sans-serif, system-ui, sans-serif; letter-spacing: .09em; text-transform: uppercase; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { font-size: 11px; line-height: 1.55; }

    /* Shared Streamlit controls */
    .stButton > button, div.stButton > button {
        min-height: 39px;
        border: 1px solid var(--po-border-strong) !important;
        border-radius: 11px !important;
        background: rgba(255,255,255,.045) !important;
        color: #e2edf7 !important;
        font-size: 11px !important;
        font-weight: 620 !important;
        box-shadow: 0 4px 14px rgba(0,0,0,.10), inset 0 1px 0 rgba(255,255,255,.035) !important;
        transition: background .15s ease, border-color .15s ease, transform .15s ease;
    }
    .stButton > button:hover { border-color: rgba(155,200,239,.38) !important; background: rgba(155,200,239,.09) !important; transform: translateY(-1px); }
    div.stButton > button[kind="primary"] { border-color: rgba(155,200,239,.38) !important; background: linear-gradient(135deg, #b6d9f4, #8dbce2) !important; color: #102033 !important; box-shadow: 0 7px 18px rgba(94,151,199,.16) !important; }
    div.stButton > button[kind="primary"]:hover { background: linear-gradient(135deg, #c7e4fa, #a3cbed) !important; }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border: 1px solid var(--po-border-strong) !important;
        border-radius: 11px !important;
        background: rgba(8, 14, 21, .58) !important;
        color: #eaf2f9 !important;
    }
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus { border-color: rgba(155,200,239,.55) !important; box-shadow: 0 0 0 2px rgba(155,200,239,.10) !important; }
    [data-testid="stChatInput"] {
        border: 1px solid rgba(155,200,239,.25) !important;
        border-radius: 16px !important;
        background: linear-gradient(145deg, rgba(24,36,50,.96), rgba(15,23,33,.96)) !important;
        box-shadow: 0 12px 35px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.045) !important;
    }
    [data-testid="stChatInput"] textarea { color: #eef5fb !important; font-size: 13px !important; }
    [data-testid="stChatInput"] textarea::placeholder { color: #8193a5 !important; }
    [data-testid="stFileUploader"] section { border: 1px dashed rgba(155,200,239,.28) !important; border-radius: 12px !important; background: rgba(155,200,239,.035) !important; }
    [data-testid="stRadio"] [role="radiogroup"] { gap: 7px; }
    [data-testid="stRadio"] label, [data-testid="stToggle"] label { color: #c6d3df !important; font-size: 11px !important; }
    [data-testid="stExpander"] { border: 1px solid var(--po-border) !important; border-radius: 12px !important; background: rgba(255,255,255,.025); }
    [data-testid="stExpander"] summary { color: #d8e4ef !important; font-size: 11px; font-weight: 620; }
    [data-testid="stAlert"] { border-radius: 12px !important; border-width: 1px !important; }
    [data-testid="stStatusWidget"] { border-radius: 12px; }
    [data-testid="stProgress"] > div > div { background: linear-gradient(90deg, #8bbbe2, #a7d9cd); }
    [data-testid="stSpinner"] p { color: #b2c0cc !important; }
    [data-testid="stCode"] { border-radius: 11px; }
    [data-testid="stTable"], [data-testid="stDataFrame"] { border: 1px solid var(--po-border); border-radius: 11px; overflow: hidden; }
    [data-testid="stMarkdownContainer"] code { color: #c5e3f8; background: rgba(155,200,239,.09); border: 1px solid rgba(155,200,239,.13); border-radius: 5px; padding: .1rem .3rem; }
    a { color: #a9d4f5 !important; }
    a:hover { color: #d0eaff !important; }

    @media (max-width: 950px) {
        .main .block-container { padding: 1.15rem 1rem 6rem; }
        .po-page-title-row { display: block; }
        .po-heading-note { display: none; }
    }
    @media (max-width: 620px) {
        .po-topbar { padding: 8px 10px; margin-bottom: 21px; border-radius: 13px; }
        .po-brand-name span, .po-connection-pill { display: none; }
        .po-page-title { font-size: 27px; }
        .po-status-strip { gap: 6px; padding: 8px; }
        .po-status-chip { font-size: 9px; }
        .po-empty-card, .po-welcome { padding: 17px; border-radius: 14px; }
        div[data-testid="stChatMessage"] { padding: 13px; border-radius: 13px; }
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { max-width: 94%; }
    }


    /* PLANTOPS POLISHED GLASS LAYER — visual only; layout and controls remain intact. */
    :root {
        color-scheme: dark;
        --po-bg: #080d15;
        --po-surface: rgba(17, 29, 44, .84);
        --po-surface-solid: #111d2c;
        --po-surface-soft: rgba(226, 243, 255, .045);
        --po-border: rgba(162, 196, 220, .15);
        --po-border-strong: rgba(162, 208, 232, .28);
        --po-text: #edf6fc;
        --po-muted: #a4b5c4;
        --po-subtle: #7c91a4;
        --po-accent: #8ce2d3;
        --po-accent-soft: rgba(140, 226, 211, .13);
        --po-good: #88e4c5;
        --po-warn: #efc98b;
        --po-bad: #f09aa5;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: #080d15 !important;
    }
    .stApp {
        background:
            radial-gradient(ellipse 62% 36% at 8% -4%, rgba(47, 131, 151, .22), transparent 72%),
            radial-gradient(ellipse 48% 33% at 94% 4%, rgba(93, 89, 164, .17), transparent 72%),
            radial-gradient(ellipse 58% 45% at 55% 110%, rgba(31, 95, 111, .10), transparent 72%),
            linear-gradient(155deg, #0a111b 0%, #080d15 48%, #0a1019 100%);
    }
    [data-testid="stHeader"] {
        background: rgba(8, 13, 21, .68) !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    .main .block-container {
        max-width: 1360px;
        padding-top: 1.35rem;
    }

    .po-topbar {
        position: relative;
        overflow: hidden;
        border-color: rgba(171, 211, 233, .19);
        background:
            radial-gradient(ellipse at 14% 0%, rgba(110, 208, 203, .13), transparent 44%),
            linear-gradient(112deg, rgba(25, 43, 58, .88), rgba(15, 25, 39, .84) 54%, rgba(31, 30, 53, .78));
        box-shadow:
            0 18px 48px rgba(0, 0, 0, .30),
            0 3px 18px rgba(58, 137, 153, .08),
            inset 0 1px 0 rgba(255, 255, 255, .10),
            inset 0 -1px 0 rgba(135, 185, 218, .045);
        backdrop-filter: blur(24px) saturate(135%);
        -webkit-backdrop-filter: blur(24px) saturate(135%);
    }
    .po-topbar::after {
        content: "";
        position: absolute;
        top: 0;
        left: 8%;
        right: 8%;
        height: 1px;
        pointer-events: none;
        background: linear-gradient(90deg, transparent, rgba(204, 242, 255, .42), rgba(151, 231, 218, .30), transparent);
    }
    .po-brand-mark, .po-side-mark {
        border-color: rgba(157, 224, 220, .35);
        background: linear-gradient(145deg, rgba(153, 235, 222, .23), rgba(102, 161, 198, .11) 56%, rgba(153, 139, 220, .13));
        color: #dffaf4;
        box-shadow: 0 7px 20px rgba(53, 154, 154, .12), inset 0 1px 0 rgba(255,255,255,.18);
    }
    .po-brand-kicker, .po-micro-label { color: #a7c4d4; }
    .po-brand-name { text-shadow: 0 1px 15px rgba(190, 232, 249, .10); }
    .po-connection-pill {
        border-color: rgba(168, 201, 224, .16);
        background: rgba(5, 12, 20, .33);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
    .po-mode-pill {
        color: #d8fff5;
        border-color: rgba(132, 223, 207, .27);
        background: linear-gradient(135deg, rgba(99, 194, 179, .16), rgba(113, 147, 205, .12));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.065), 0 4px 18px rgba(75, 173, 166, .08);
    }
    .po-page-title {
        color: #f2f8fd;
        text-shadow: 0 8px 34px rgba(111, 191, 205, .10);
    }
    .po-page-heading .po-micro-label { color: #9ce2d9; }
    .po-page-subtitle { color: #a7b9c8; }

    .po-status-strip {
        position: relative;
        overflow: hidden;
        border-color: rgba(161, 202, 223, .16);
        background: linear-gradient(105deg, rgba(20, 34, 48, .76), rgba(14, 23, 36, .68));
        box-shadow: 0 12px 30px rgba(0,0,0,.13), inset 0 1px 0 rgba(255,255,255,.055);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    .po-status-chip {
        border-color: rgba(166, 201, 219, .12);
        background: linear-gradient(180deg, rgba(255,255,255,.055), rgba(255,255,255,.018));
        color: #c3d3df;
    }
    .po-status-chip strong { color: #e5f5f8; }
    .po-status-dot.is-ready { background: #83e6c8; box-shadow: 0 0 10px rgba(131,230,200,.48); }

    .po-welcome, .po-empty-card {
        position: relative;
        overflow: hidden;
        border-color: rgba(155, 207, 222, .19);
        background:
            radial-gradient(ellipse at 88% 0%, rgba(108, 132, 203, .16), transparent 42%),
            radial-gradient(ellipse at 4% 100%, rgba(89, 197, 181, .11), transparent 48%),
            linear-gradient(132deg, rgba(24, 43, 57, .91), rgba(15, 25, 39, .88) 60%, rgba(26, 28, 48, .83));
        box-shadow:
            0 20px 52px rgba(0,0,0,.24),
            inset 0 1px 0 rgba(255,255,255,.09),
            inset 0 -1px 0 rgba(137, 198, 218, .045);
        backdrop-filter: blur(24px) saturate(130%);
        -webkit-backdrop-filter: blur(24px) saturate(130%);
    }
    .po-welcome::after, .po-empty-card::after {
        content: "";
        position: absolute;
        top: 0;
        left: 7%;
        right: 7%;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(186, 242, 238, .36), rgba(180, 193, 247, .22), transparent);
    }
    .po-empty-kicker { color: #9ce1d8; }
    .po-empty-title { color: #f1f8fc; text-shadow: 0 6px 25px rgba(119, 190, 204, .10); }
    .po-empty-copy { color: #b0c0cd; }
    .po-section-line { border-bottom-color: rgba(162, 196, 220, .16); }
    .po-section-line strong { color: #c9e0e8; }

    div[data-testid="stChatMessage"] {
        border-color: rgba(158, 194, 218, .15);
        background: linear-gradient(145deg, rgba(23, 37, 53, .86), rgba(13, 22, 34, .86));
        box-shadow: 0 13px 35px rgba(0,0,0,.17), inset 0 1px 0 rgba(255,255,255,.055);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        border-color: rgba(122, 210, 202, .22);
        background: linear-gradient(145deg, rgba(26, 52, 62, .86), rgba(17, 31, 45, .87));
        box-shadow: 0 12px 30px rgba(0,0,0,.14), inset 0 1px 0 rgba(213,255,247,.065);
    }
    .po-message-band { color: #9bb7c6; border-bottom-color: rgba(158, 194, 218, .12); }
    .po-message-band .po-message-state { color: #8be3c4; }
    .po-source-chip {
        border-color: rgba(129, 215, 206, .20);
        background: linear-gradient(135deg, rgba(105, 202, 190, .11), rgba(112, 145, 206, .08));
        color: #d2f3ed;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
    .po-passage-body {
        border-color: rgba(158, 194, 218, .14);
        background: rgba(5, 12, 20, .35);
        color: #c0d0db;
    }

    [data-testid="stSidebar"] {
        background:
            radial-gradient(ellipse at 0% 0%, rgba(62, 133, 150, .14), transparent 45%),
            linear-gradient(180deg, #111d2b 0%, #0c1420 58%, #0b121c 100%) !important;
        border-right-color: rgba(156, 196, 219, .15);
        box-shadow: 12px 0 42px rgba(0,0,0,.10);
    }
    .po-side-brand { border-bottom-color: rgba(162, 196, 220, .15); }
    .po-side-name { color: #f0f7fb; }
    .po-side-sub, .po-side-section { color: #99b2c1; }

    .stButton > button, div.stButton > button {
        border-color: rgba(161, 203, 224, .20) !important;
        background: linear-gradient(135deg, rgba(39, 58, 76, .78), rgba(23, 36, 52, .84)) !important;
        color: #e9f4f8 !important;
        box-shadow: 0 7px 20px rgba(0,0,0,.16), inset 0 1px 0 rgba(255,255,255,.075) !important;
        backdrop-filter: blur(12px);
    }
    .stButton > button:hover {
        border-color: rgba(131, 224, 210, .43) !important;
        background: linear-gradient(135deg, rgba(42, 83, 91, .88), rgba(35, 48, 76, .9)) !important;
        box-shadow: 0 10px 26px rgba(35, 135, 137, .14), inset 0 1px 0 rgba(255,255,255,.11) !important;
        transform: translateY(-1px);
    }
    div.stButton > button[kind="primary"] {
        border-color: rgba(157, 241, 225, .42) !important;
        background: linear-gradient(112deg, #9ce8d9 0%, #9ccfe9 52%, #b4b5ef 100%) !important;
        color: #102331 !important;
        font-weight: 750 !important;
        box-shadow: 0 9px 24px rgba(78, 177, 170, .20), inset 0 1px 0 rgba(255,255,255,.52) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(112deg, #b2f2e5 0%, #b0def2 52%, #c8c6ff 100%) !important;
        box-shadow: 0 12px 30px rgba(78, 177, 170, .25), inset 0 1px 0 rgba(255,255,255,.62) !important;
    }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-color: rgba(157, 197, 220, .20) !important;
        background: linear-gradient(145deg, rgba(8, 16, 26, .78), rgba(13, 23, 36, .78)) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {
        border-color: rgba(133, 223, 210, .58) !important;
        box-shadow: 0 0 0 2px rgba(133, 223, 210, .12), 0 0 22px rgba(83, 185, 180, .08) !important;
    }
    [data-testid="stChatInput"] {
        border-color: rgba(135, 216, 212, .27) !important;
        background:
            radial-gradient(ellipse at 6% 0%, rgba(111, 195, 192, .09), transparent 58%),
            linear-gradient(145deg, rgba(25, 42, 57, .98), rgba(13, 22, 35, .98)) !important;
        box-shadow: 0 18px 48px rgba(0,0,0,.29), inset 0 1px 0 rgba(255,255,255,.09), inset 0 -1px 0 rgba(115, 177, 198, .08) !important;
        backdrop-filter: blur(22px) saturate(130%);
        -webkit-backdrop-filter: blur(22px) saturate(130%);
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(137, 230, 216, .50) !important;
        box-shadow: 0 18px 50px rgba(0,0,0,.31), 0 0 0 2px rgba(137,230,216,.08), inset 0 1px 0 rgba(255,255,255,.10) !important;
    }
    [data-testid="stChatInput"] textarea { color: #f0f8fc !important; }
    [data-testid="stChatInput"] button {
        border: 1px solid rgba(163, 224, 222, .23) !important;
        border-radius: 10px !important;
        background: linear-gradient(145deg, rgba(117, 206, 196, .22), rgba(126, 151, 211, .17)) !important;
        color: #e4fff8 !important;
    }
    [data-testid="stExpander"] {
        border-color: rgba(158, 194, 218, .15) !important;
        background: linear-gradient(145deg, rgba(17, 30, 45, .56), rgba(12, 21, 33, .52));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
    [data-testid="stMetric"] {
        border-color: rgba(158, 194, 218, .17) !important;
        background: linear-gradient(145deg, rgba(26, 44, 60, .82), rgba(14, 24, 37, .82));
        box-shadow: 0 10px 28px rgba(0,0,0,.13), inset 0 1px 0 rgba(255,255,255,.07);
    }
    .po-run-status {
        border-color: rgba(139, 218, 211, .18);
        background: linear-gradient(105deg, rgba(67, 135, 142, .12), rgba(76, 91, 145, .09));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.04);
    }
    a { color: #a7ece2 !important; }
    a:hover { color: #d7fff7 !important; }

    @media (max-width: 620px) {
        .po-topbar { background: linear-gradient(120deg, rgba(25, 43, 58, .94), rgba(15, 25, 39, .92)); }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { transition-duration: .01ms !important; animation-duration: .01ms !important; }
    }


    /* ------------------------------------------------------------------
       PLANTOPS VISUAL REDESIGN — high-contrast glass / industrial teal
       Final cascade intentionally overrides the legacy palette above.
       No application logic or widget callbacks are changed.
    ------------------------------------------------------------------ */

    :root {
        --po-bg: #070c14;
        --po-surface-solid: #101c2a;
        --po-text: #f3f8fc;
        --po-muted: #b0c2d0;
        --po-subtle: #8197a9;
        --po-accent: #70e2d0;
        --po-accent-2: #8dbbff;
        --po-border: rgba(151, 205, 224, .19);
        --po-border-strong: rgba(151, 221, 222, .34);
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: #070c14 !important;
        color: #f3f8fc !important;
    }

    .stApp {
        background:
            radial-gradient(ellipse 55% 35% at 12% 0%, rgba(40, 164, 162, .20), transparent 72%),
            radial-gradient(ellipse 42% 32% at 92% 6%, rgba(106, 111, 205, .20), transparent 70%),
            radial-gradient(ellipse 55% 40% at 55% 100%, rgba(28, 107, 132, .13), transparent 72%),
            linear-gradient(145deg, #0a1420 0%, #080e18 48%, #090e19 100%) !important;
    }

    .main .block-container {
        max-width: 1450px !important;
        padding: 1.2rem 2.4rem 7rem !important;
    }

    [data-testid="stHeader"] {
        background: rgba(7, 12, 20, .72) !important;
        backdrop-filter: blur(20px) saturate(145%);
        -webkit-backdrop-filter: blur(20px) saturate(145%);
    }

    /* Top identity bar: make it a visible focal surface. */
    .po-topbar {
        min-height: 72px !important;
        padding: 13px 18px !important;
        margin: 0 0 34px !important;
        border: 1px solid rgba(147, 219, 225, .24) !important;
        border-radius: 20px !important;
        background:
            radial-gradient(ellipse at 8% 0%, rgba(99, 226, 205, .19), transparent 42%),
            radial-gradient(ellipse at 96% 100%, rgba(132, 145, 238, .14), transparent 45%),
            linear-gradient(112deg, rgba(23, 47, 62, .96), rgba(13, 26, 42, .94) 56%, rgba(26, 27, 52, .92)) !important;
        box-shadow:
            0 20px 54px rgba(0, 0, 0, .38),
            0 0 32px rgba(61, 177, 172, .09),
            inset 0 1px 0 rgba(255, 255, 255, .16),
            inset 0 -1px 0 rgba(126, 199, 211, .10) !important;
        backdrop-filter: blur(28px) saturate(150%) !important;
        -webkit-backdrop-filter: blur(28px) saturate(150%) !important;
    }

    .po-brand-mark {
        width: 44px !important;
        height: 44px !important;
        flex-basis: 44px !important;
        border-radius: 14px !important;
        border: 1px solid rgba(128, 235, 218, .48) !important;
        background: linear-gradient(145deg, rgba(116, 237, 215, .30), rgba(100, 149, 213, .18)) !important;
        color: #edfffb !important;
        box-shadow: 0 0 24px rgba(87, 217, 199, .17), inset 0 1px 0 rgba(255,255,255,.28) !important;
        font-size: 17px !important;
    }

    .po-brand-kicker {
        color: #a8d7df !important;
        font-size: 10px !important;
        letter-spacing: .17em !important;
    }

    .po-brand-name {
        color: #f3fbff !important;
        font-size: 18px !important;
        letter-spacing: -.045em !important;
    }

    .po-brand-name span {
        color: #9bb8c8 !important;
        font-size: 10px !important;
    }

    .po-connection-pill, .po-mode-pill {
        padding: 9px 13px !important;
        border-radius: 999px !important;
        font-size: 10px !important;
        letter-spacing: .09em !important;
    }

    .po-connection-pill {
        border-color: rgba(165, 203, 222, .22) !important;
        background: rgba(3, 11, 19, .48) !important;
    }

    .po-mode-pill {
        border-color: rgba(120, 225, 211, .34) !important;
        background: linear-gradient(120deg, rgba(66, 177, 164, .22), rgba(101, 128, 205, .19)) !important;
        color: #dffff8 !important;
    }

    /* Page title / introduction. */
    .po-page-heading {
        margin: 0 0 27px !important;
    }

    .po-page-heading .po-micro-label {
        color: #85e5d8 !important;
        font-size: 10px !important;
        letter-spacing: .19em !important;
    }

    .po-page-title {
        font-size: clamp(36px, 4vw, 48px) !important;
        font-weight: 780 !important;
        line-height: 1.04 !important;
        letter-spacing: -.065em !important;
        background: linear-gradient(100deg, #f5fbff 0%, #bcecf0 48%, #b9c8ff 100%);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent !important;
        text-shadow: none !important;
    }

    .po-heading-note {
        color: #91a9b9 !important;
        font-size: 9px !important;
        letter-spacing: .13em !important;
    }

    .po-page-subtitle {
        max-width: 930px !important;
        margin-top: 12px !important;
        color: #b2c2ce !important;
        font-size: 14px !important;
        line-height: 1.75 !important;
    }

    /* System strip: separate status into crisp glass chips. */
    .po-status-strip {
        gap: 10px !important;
        margin: 24px 0 30px !important;
        padding: 13px 15px !important;
        border: 1px solid rgba(145, 199, 219, .22) !important;
        border-radius: 17px !important;
        background:
            linear-gradient(110deg, rgba(20, 41, 56, .90), rgba(13, 25, 40, .86)) !important;
        box-shadow: 0 14px 38px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.08) !important;
        backdrop-filter: blur(22px) !important;
    }

    .po-status-chip {
        min-height: 30px !important;
        padding: 6px 11px !important;
        border: 1px solid rgba(163, 207, 223, .16) !important;
        border-radius: 999px !important;
        background: linear-gradient(180deg, rgba(255,255,255,.075), rgba(255,255,255,.025)) !important;
        color: #c5d5e0 !important;
        font-size: 11px !important;
    }

    .po-status-chip strong {
        color: #f0fbff !important;
        font-weight: 750 !important;
    }

    .po-status-dot.is-ready {
        background: #71e3c2 !important;
        box-shadow: 0 0 11px rgba(113, 227, 194, .65) !important;
    }

    .po-status-dot.is-offline {
        background: #f1c477 !important;
        box-shadow: 0 0 9px rgba(241, 196, 119, .30) !important;
    }

    /* Main welcome / investigation panel. */
    .po-welcome, .po-empty-card {
        min-height: 190px !important;
        padding: 31px 34px !important;
        border: 1px solid rgba(131, 211, 218, .26) !important;
        border-radius: 23px !important;
        background:
            radial-gradient(ellipse at 88% 0%, rgba(113, 130, 222, .22), transparent 44%),
            radial-gradient(ellipse at 3% 100%, rgba(73, 207, 183, .17), transparent 50%),
            linear-gradient(130deg, rgba(25, 54, 68, .96), rgba(14, 29, 46, .95) 57%, rgba(31, 31, 59, .91)) !important;
        box-shadow:
            0 24px 58px rgba(0,0,0,.30),
            0 4px 24px rgba(55, 161, 163, .07),
            inset 0 1px 0 rgba(255,255,255,.13),
            inset 0 -1px 0 rgba(130, 198, 213, .08) !important;
        backdrop-filter: blur(28px) saturate(145%) !important;
        -webkit-backdrop-filter: blur(28px) saturate(145%) !important;
    }

    .po-empty-kicker {
        color: #83e4d5 !important;
        font-size: 10px !important;
        letter-spacing: .19em !important;
    }

    .po-empty-title {
        color: #f3fbff !important;
        font-size: clamp(25px, 2.8vw, 34px) !important;
        font-weight: 760 !important;
        letter-spacing: -.055em !important;
        text-shadow: 0 8px 26px rgba(107, 204, 211, .13) !important;
    }

    .po-empty-copy {
        max-width: 850px !important;
        color: #c0d0dc !important;
        font-size: 13px !important;
        line-height: 1.75 !important;
    }

    .po-section-line {
        margin: 32px 0 15px !important;
        padding-bottom: 12px !important;
        border-bottom: 1px solid rgba(151, 199, 218, .19) !important;
    }

    .po-section-line strong {
        color: #d9eff5 !important;
        font-size: 10px !important;
        letter-spacing: .17em !important;
    }

    .po-section-line span {
        color: #8da7b8 !important;
    }

    /* Sidebar rebuilt visually as a control console. */
    [data-testid="stSidebar"] {
        min-width: 310px !important;
        background:
            radial-gradient(ellipse 100% 42% at 0% 0%, rgba(52, 172, 167, .19), transparent 74%),
            radial-gradient(ellipse 80% 34% at 100% 55%, rgba(88, 99, 177, .11), transparent 72%),
            linear-gradient(180deg, #101e2c 0%, #0b1522 56%, #09121d 100%) !important;
        border-right: 1px solid rgba(140, 208, 218, .20) !important;
        box-shadow: 14px 0 48px rgba(0,0,0,.20) !important;
    }

    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding: 1.05rem 1rem 1.5rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: .72rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stElementContainer"] {
        background: transparent !important;
    }

    .po-side-brand {
        position: relative !important;
        overflow: hidden !important;
        gap: 13px !important;
        padding: 16px 15px !important;
        margin: 3px 0 11px !important;
        border: 1px solid rgba(140, 218, 220, .23) !important;
        border-radius: 17px !important;
        background:
            radial-gradient(ellipse at 0% 0%, rgba(112, 224, 207, .20), transparent 66%),
            linear-gradient(125deg, rgba(26, 52, 67, .94), rgba(14, 27, 44, .92)) !important;
        box-shadow: 0 12px 30px rgba(0,0,0,.21), inset 0 1px 0 rgba(255,255,255,.10) !important;
    }

    .po-side-mark {
        width: 43px !important;
        height: 43px !important;
        flex-basis: 43px !important;
        border-radius: 14px !important;
        background: linear-gradient(145deg, rgba(117, 231, 211, .30), rgba(110, 149, 211, .19)) !important;
        border: 1px solid rgba(146, 237, 218, .40) !important;
        box-shadow: 0 0 22px rgba(83, 209, 194, .13), inset 0 1px 0 rgba(255,255,255,.20) !important;
        color: #effffb !important;
        font-size: 15px !important;
    }

    .po-side-name {
        color: #f3fbff !important;
        font-size: 17px !important;
        font-weight: 760 !important;
    }

    .po-side-sub {
        color: #a8c0ce !important;
        font-size: 9px !important;
        letter-spacing: .105em !important;
    }

    .po-side-section {
        display: block !important;
        margin: 13px 0 2px !important;
        padding: 7px 10px !important;
        border-left: 2px solid #6ddbc8 !important;
        border-radius: 0 8px 8px 0 !important;
        background: linear-gradient(90deg, rgba(83, 198, 183, .13), rgba(83, 198, 183, 0)) !important;
        color: #a4d5d7 !important;
        font-size: 9px !important;
        font-weight: 750 !important;
        letter-spacing: .16em !important;
    }

    [data-testid="stSidebar"] hr,
    [data-testid="stSidebar"] [data-testid="stDivider"] {
        border-color: rgba(152, 198, 218, .17) !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebar"] [data-testid="stAlert"] {
        border: 1px solid rgba(111, 190, 219, .24) !important;
        border-radius: 14px !important;
        background: linear-gradient(140deg, rgba(29, 66, 88, .72), rgba(18, 39, 58, .78)) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.07), 0 9px 24px rgba(0,0,0,.12) !important;
    }

    [data-testid="stSidebar"] [data-testid="stAlert"] p {
        color: #d8e8f1 !important;
        font-size: 11px !important;
        line-height: 1.65 !important;
    }

    /* Controls: stronger contrast and more tactile shape. */
    .stButton > button, div.stButton > button {
        min-height: 43px !important;
        border: 1px solid rgba(147, 210, 222, .28) !important;
        border-radius: 13px !important;
        background: linear-gradient(135deg, rgba(32, 62, 79, .95), rgba(20, 39, 59, .95)) !important;
        color: #edfaff !important;
        font-size: 12px !important;
        font-weight: 700 !important;
        box-shadow: 0 10px 24px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.10) !important;
        transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        border-color: rgba(116, 235, 214, .62) !important;
        box-shadow: 0 13px 28px rgba(30, 155, 153, .17), inset 0 1px 0 rgba(255,255,255,.16) !important;
    }

    div.stButton > button[kind="primary"] {
        border: 1px solid rgba(157, 246, 227, .62) !important;
        background: linear-gradient(112deg, #70dfc9 0%, #8bcbe8 55%, #a8aaf0 100%) !important;
        color: #09202c !important;
        font-weight: 800 !important;
        box-shadow: 0 11px 28px rgba(69, 185, 174, .24), inset 0 1px 0 rgba(255,255,255,.60) !important;
    }

    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(112deg, #8cebd8 0%, #a1dcf1 55%, #bcbafa 100%) !important;
        box-shadow: 0 15px 34px rgba(69, 185, 174, .32), inset 0 1px 0 rgba(255,255,255,.72) !important;
    }

    [data-testid="stToggle"] label, [data-testid="stRadio"] label {
        color: #dceaf2 !important;
        font-weight: 600 !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border: 1px solid rgba(143, 205, 222, .23) !important;
        border-radius: 12px !important;
        background: rgba(5, 14, 24, .82) !important;
        color: #f0f8fc !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.045) !important;
    }

    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: rgba(105, 231, 211, .70) !important;
        box-shadow: 0 0 0 3px rgba(105, 231, 211, .12), 0 0 24px rgba(63, 177, 171, .10) !important;
    }

    [data-testid="stChatInput"] {
        border: 1px solid rgba(119, 220, 215, .42) !important;
        border-radius: 18px !important;
        background:
            radial-gradient(ellipse at 0% 0%, rgba(99, 206, 195, .13), transparent 58%),
            linear-gradient(135deg, rgba(22, 43, 59, .98), rgba(11, 24, 40, .98)) !important;
        box-shadow: 0 18px 46px rgba(0,0,0,.34), 0 0 28px rgba(64, 176, 174, .08), inset 0 1px 0 rgba(255,255,255,.12) !important;
        backdrop-filter: blur(24px) saturate(145%) !important;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: rgba(116, 239, 218, .72) !important;
        box-shadow: 0 18px 52px rgba(0,0,0,.36), 0 0 0 3px rgba(116,239,218,.10), 0 0 34px rgba(83,197,187,.13) !important;
    }

    [data-testid="stChatInput"] textarea {
        color: #f2fbff !important;
        font-size: 14px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #91aabb !important;
    }

    [data-testid="stChatInput"] button {
        border: 1px solid rgba(138, 228, 220, .36) !important;
        border-radius: 12px !important;
        background: linear-gradient(140deg, rgba(101, 202, 190, .30), rgba(111, 139, 208, .24)) !important;
        color: #effffb !important;
    }

    [data-testid="stExpander"],
    [data-testid="stMetric"],
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(143, 198, 219, .18) !important;
        border-radius: 16px !important;
        background: linear-gradient(145deg, rgba(20, 39, 56, .88), rgba(11, 23, 38, .90)) !important;
        box-shadow: 0 12px 30px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.065) !important;
    }

    [data-testid="stChatMessage"] {
        padding: 18px !important;
    }

    [data-testid="stExpander"] summary {
        color: #e8f5fa !important;
        font-weight: 700 !important;
    }

    [data-testid="stProgress"] > div > div {
        background: linear-gradient(90deg, #55cfbf, #7ec7ed, #a5a5ef) !important;
    }

    [data-testid="stStatusWidget"] {
        border: 1px solid rgba(112, 215, 211, .25) !important;
        border-radius: 15px !important;
        background: linear-gradient(140deg, rgba(24, 51, 66, .93), rgba(14, 29, 47, .94)) !important;
        box-shadow: 0 12px 30px rgba(0,0,0,.18) !important;
    }

    [data-testid="stSpinner"] p {
        color: #c8dbe5 !important;
    }

    [data-testid="stMarkdownContainer"] code {
        color: #aef3e5 !important;
        background: rgba(78, 178, 172, .12) !important;
        border: 1px solid rgba(111, 218, 208, .20) !important;
    }

    a { color: #8fe9dc !important; }
    a:hover { color: #d4fff8 !important; }

    @media (max-width: 950px) {
        .main .block-container { padding: 1rem 1.1rem 6rem !important; }
        .po-page-title { font-size: 36px !important; }
        .po-welcome, .po-empty-card { padding: 23px !important; }
    }

    @media (max-width: 620px) {
        [data-testid="stSidebar"] { min-width: 0 !important; }
        .po-topbar { padding: 10px 12px !important; margin-bottom: 24px !important; }
        .po-brand-name span, .po-connection-pill { display: none; }
        .po-page-title { font-size: 31px !important; }
        .po-status-strip { gap: 7px !important; padding: 9px !important; }
        .po-status-chip { font-size: 9px !important; }
        .po-welcome, .po-empty-card { padding: 18px !important; }
    }

    /* PLANTOPS POLISH PASS — clean glass, clearer type, calmer hierarchy. */
    :root {
        --po-bg: #0a1119;
        --po-surface: rgba(20, 31, 44, .84);
        --po-surface-solid: #141f2c;
        --po-surface-soft: rgba(222, 237, 249, .035);
        --po-border: rgba(177, 202, 224, .13);
        --po-border-strong: rgba(177, 202, 224, .22);
        --po-text: #f0f5f8;
        --po-muted: #aab8c5;
        --po-subtle: #8798a8;
        --po-accent: #9bd9d0;
        --po-accent-soft: rgba(120, 202, 190, .12);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 50% -20%, rgba(72, 125, 151, .20), transparent 48%),
            radial-gradient(ellipse at 95% 45%, rgba(61, 102, 126, .08), transparent 38%),
            linear-gradient(180deg, #0b131c 0%, #0a1119 58%, #0a1119 100%);
    }
    .main .block-container { max-width: 1320px; padding: 1.7rem 2.5rem 7rem; }
    [data-testid="stHeader"] { background: rgba(10, 17, 25, .70) !important; }
    h1, h2, h3, h4 { letter-spacing: -.025em !important; }
    [data-testid="stMarkdownContainer"] p { font-size: 14px; line-height: 1.72; }

    .po-topbar {
        min-height: 68px;
        padding: 12px 17px;
        margin-bottom: 31px;
        border-color: rgba(177, 202, 224, .16);
        border-radius: 19px;
        background: linear-gradient(120deg, rgba(25, 40, 54, .92), rgba(15, 25, 36, .87));
        box-shadow: 0 18px 44px rgba(0, 0, 0, .22), inset 0 1px 0 rgba(255,255,255,.06);
    }
    .po-brand-mark {
        width: 41px; height: 41px; flex-basis: 41px;
        border-radius: 13px;
        border-color: rgba(133, 210, 196, .3);
        background: linear-gradient(145deg, rgba(133,210,196,.22), rgba(133,210,196,.06));
        color: #d8fff5;
    }
    .po-brand-kicker, .po-micro-label { font-size: 10px; letter-spacing: .12em; }
    .po-brand-name { font-size: 18px; }
    .po-brand-name span { font-size: 10px; }
    .po-connection-pill, .po-mode-pill { font-size: 10px; padding: 8px 12px; }

    .po-page-heading { margin-bottom: 22px; }
    .po-page-heading .po-micro-label { color: #9bd9d0; }
    .po-page-title { font-size: clamp(31px, 3.4vw, 42px); letter-spacing: -.055em; }
    .po-page-subtitle { max-width: 880px; margin-top: 11px; color: #adbdc9; font-size: 14px; line-height: 1.7; }
    .po-heading-note { color: #9baebc; font-size: 10px; }

    .po-status-strip {
        gap: 9px; margin: 20px 0 27px; padding: 12px 14px;
        border-color: rgba(177,202,224,.15); border-radius: 15px;
        background: linear-gradient(110deg, rgba(25,39,53,.72), rgba(17,27,38,.65));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
    }
    .po-status-chip { min-height: 30px; padding: 6px 11px; font-size: 11px; }
    .po-status-chip strong { color: #eff8fc; }
    .po-status-dot.is-ready { box-shadow: 0 0 0 3px rgba(155,217,196,.12); }

    .po-welcome, .po-empty-card {
        position: relative; overflow: hidden;
        padding: 28px 30px; margin: 17px 0 25px;
        border: 1px solid rgba(177,202,224,.16); border-radius: 20px;
        background: linear-gradient(120deg, rgba(27,43,57,.88), rgba(16,27,38,.78));
        box-shadow: 0 20px 48px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.055);
    }
    .po-welcome::after, .po-empty-card::after {
        content: ""; position: absolute; width: 300px; height: 300px; right: -90px; top: -185px;
        border-radius: 50%; background: radial-gradient(circle, rgba(115,203,190,.16), transparent 68%);
        pointer-events: none;
    }
    .po-empty-kicker { color: #9bd9d0; font-size: 10px; }
    .po-empty-title { font-size: clamp(23px, 2.5vw, 30px); }
    .po-empty-copy { max-width: 800px; color: #b5c3ce; font-size: 14px; line-height: 1.7; }
    .po-section-line { margin: 26px 0 14px; padding-bottom: 11px; }
    .po-section-line strong { color: #dce8ef; font-size: 11px; }
    .po-section-line span { color: #93a6b5; font-size: 10px; }

    div[data-testid="stChatMessage"] {
        padding: 20px 22px; margin-bottom: 14px; border-radius: 18px;
        border-color: rgba(177,202,224,.14);
        background: linear-gradient(145deg, rgba(23,36,49,.88), rgba(15,25,36,.84));
        box-shadow: 0 12px 28px rgba(0,0,0,.13), inset 0 1px 0 rgba(255,255,255,.035);
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { font-size: 14px; line-height: 1.78; }
    div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(145deg, rgba(34,55,70,.9), rgba(22,39,53,.86));
        border-color: rgba(155,217,208,.2);
    }
    .po-message-band, .po-source-label { font-size: 10px; letter-spacing: .08em; }
    .po-source-chip { padding: 6px 10px; font-size: 11px; }
    .po-passage-body { font-size: 13px; line-height: 1.72; }

    [data-testid="stMetric"] {
        min-height: 116px; padding: 19px 20px; border-radius: 16px;
        background: linear-gradient(145deg, rgba(25,39,53,.88), rgba(16,26,37,.84));
    }
    [data-testid="stMetricLabel"] p { font-size: 14px !important; }
    [data-testid="stMetricValue"] { font-size: clamp(2rem, 2.8vw, 2.35rem) !important; }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #121d29 0%, #0d1721 100%) !important;
        border-right-color: rgba(177,202,224,.14);
    }
    [data-testid="stSidebarContent"] { padding: 1rem 1rem 1.4rem; }
    .po-side-brand { padding: 9px 6px 16px; margin-bottom: 14px; }
    .po-side-mark { width: 39px; height: 39px; flex-basis: 39px; border-radius: 13px; color: #d8fff5; }
    .po-side-name { font-size: 17px; }
    .po-side-sub { font-size: 9px; letter-spacing: .09em; }
    .po-side-section { margin: 16px 0 9px; color: #9ab0c1; font-size: 10px; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { font-size: 12px; line-height: 1.58; }
    [data-testid="stSidebar"] [data-testid="stToggle"] label { font-size: 13px !important; }

    .stButton > button, div.stButton > button {
        min-height: 43px; border-radius: 12px !important; font-size: 12px !important;
        background: linear-gradient(145deg, rgba(40,58,73,.76), rgba(25,39,52,.76)) !important;
    }
    div.stButton > button[kind="primary"] {
        border-color: rgba(136,214,199,.48) !important;
        background: linear-gradient(135deg, #b6e8dc, #85cfc2) !important;
        color: #102a2a !important;
        box-shadow: 0 8px 22px rgba(91,180,165,.18) !important;
    }
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-radius: 12px !important; background: rgba(9,16,23,.72) !important;
    }
    [data-testid="stChatInput"] {
        border-color: rgba(155,217,208,.28) !important; border-radius: 18px !important;
        background: linear-gradient(145deg, rgba(25,39,52,.98), rgba(15,25,36,.98)) !important;
        box-shadow: 0 15px 38px rgba(0,0,0,.27), inset 0 1px 0 rgba(255,255,255,.055) !important;
    }
    [data-testid="stChatInput"] textarea { font-size: 14px !important; }
    [data-testid="stExpander"] { border-radius: 14px !important; background: rgba(255,255,255,.03); }
    [data-testid="stAlert"] { border-radius: 14px !important; }

    @media (max-width: 850px) {
        .main .block-container { padding: 1.15rem 1rem 6rem; }
        .po-topbar { margin-bottom: 22px; }
        .po-page-title { font-size: 30px; }
        .po-heading-note, .po-brand-name span, .po-connection-pill { display: none; }
        .po-welcome, .po-empty-card { padding: 20px; }
        .po-status-strip { gap: 6px; padding: 9px; }
        div[data-testid="stChatMessage"] { padding: 16px; }
    }
    </style>
    """
)


# Defaults only: do not import rag_app or load models during page startup.
if "app" not in st.session_state:
    st.session_state.app = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "ingestion_in_progress" not in st.session_state:
    st.session_state.ingestion_in_progress = False
if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = {}
if "latest_selected_chunks" not in st.session_state:
    st.session_state.latest_selected_chunks = []
if "fast_answer_mode" not in st.session_state:
    default_mode = str((UI_CONFIG.get("generation", {}) or {}).get("answer_mode", "normal"))
    st.session_state.fast_answer_mode = default_mode.strip().casefold() == "extractive_fast"
if "grounding_validation_enabled" not in st.session_state:
    st.session_state.grounding_validation_enabled = bool(
        (UI_CONFIG.get("generation", {}) or {}).get("grounding_validation_enabled", False)
    )
if "query_understanding_enabled" not in st.session_state:
    st.session_state.query_understanding_enabled = bool(
        (UI_CONFIG.get("query_understanding", {}) or {}).get("enabled", False)
    )


# Strip the obsolete auto-appended appendix from persisted chat transcripts.
# The prefix is assembled to avoid retaining the retired UI wording in visible copy.
_LEGACY_APPENDIX_RE = re.compile(
    r"\n{2}" + re.escape("Evidence") + r"\s+" + re.escape("limits:")
    + r"\s*.*?(?=(?:\n{2}---\n\*\*Sources:)|\Z)",
    flags=re.IGNORECASE | re.DOTALL,
)
for _message in st.session_state.messages:
    if isinstance(_message, dict) and isinstance(_message.get("content"), str):
        _message["content"] = _LEGACY_APPENDIX_RE.sub(
            "", _message["content"]
        ).rstrip()


@st.cache_resource(show_spinner=False)
def _shared_backend_holder():
    """Share one live backend across browser sessions in this Streamlit process.

    A fresh Streamlit process imports the Python modules currently present in
    /content. The Colab launch notebook owns process replacement; the UI does
    not compare patch labels or block the user based on source-version markers.
    """
    return {"app": None, "lock": threading.RLock()}


_backend_holder = _shared_backend_holder()
if st.session_state.app is None and _backend_holder["app"] is not None:
    st.session_state.app = _backend_holder["app"]


def render_metric(label, value, missing_label="N/A"):
    shown = missing_label if value is None else f"{value * 100:.1f}%"
    with st.container(border=True):
        st.metric(label=label, value=shown)


def render_ordinal_metric(label, value, missing_label="N/A"):
    """Display the RAGAS rubric score on its native 1–5 ordinal scale."""
    shown = missing_label if value is None else f"{int(value)} / 5"
    with st.container(border=True):
        st.metric(label=label, value=shown)


def _render_selected_chunks(chunks):
    with st.expander(f"SOURCE PASSAGES  /  {len(chunks)} SELECTED", expanded=False):
        if not chunks:
            st.info("No source passages were selected for this question.")
            return
        for index, item in enumerate(chunks, start=1):
            source = html_lib.escape(str(item.get("source", "Source document")))
            st.html(
                f'<div class="po-passage-head"><span class="po-passage-index">{index:02d}</span>'
                f'<span class="po-passage-source">{source}</span></div>'
            )
            st.html(
                f'<div class="po-passage-body">{html_lib.escape(str(item.get("content", "")))}</div>'
            )


# Render the page before any model initialization.
app = st.session_state.app
active_mode_label = "FAST / EXTRACTIVE" if st.session_state.fast_answer_mode else "NORMAL / GENERATED"
connection_label = "CONNECTED" if app is not None else "DISCONNECTED"
connection_dot = "is-ready" if app is not None else "is-offline"
st.html(
    f"""
    <header class="po-topbar">
        <div class="po-brand-mark">P</div>
        <div>
            <div class="po-brand-kicker">INDUSTRIAL OPERATIONS INTELLIGENCE</div>
            <div class="po-brand-name">PlantOps <span>RECORDS · ASSETS · RELIABILITY</span></div>
        </div>
        <div class="po-topbar-spacer"></div>
        <div class="po-topbar-right">
            <div class="po-connection-pill"><i class="po-dot {connection_dot}"></i>{connection_label}</div>
            <div class="po-mode-pill">{html_lib.escape(active_mode_label)}</div>
        </div>
    </header>
    <section class="po-page-heading">
        <div class="po-micro-label">INVESTIGATION WORKSPACE</div>
        <div class="po-page-title-row">
            <div class="po-page-title">Operations intelligence</div>
            <div class="po-heading-note">SOURCE-GROUNDED · TRACEABLE</div>
        </div>
        <div class="po-page-subtitle">Investigate operating logs, incidents, inspections, work orders and procurement trails. PlantOps connects related records and checks every released claim against its source evidence.</div>
    </section>
    """
)

with st.sidebar:
    st.html(
        """
        <div class="po-side-brand">
            <div class="po-side-mark">P</div>
            <div>
                <div class="po-side-name">PlantOps</div>
                <div class="po-side-sub">ASSET &amp; MAINTENANCE INTELLIGENCE</div>
            </div>
        </div>
        """
    )
    st.divider()
    st.markdown('<div class="po-side-section">ANSWER MODE</div>', unsafe_allow_html=True)
    st.toggle(
        "Fast mode",
        key="fast_answer_mode",
        help=(
            "On: fused retrieval without cross-encoder reranking and an extractive answer; only Context Relevance is evaluated. "
            "Off: normal reranked retrieval and a model-generated answer; all three RAGAS metrics run when evaluation is enabled and available."
        ),
    )
    st.caption("Active: Fast" if st.session_state.fast_answer_mode else "Active: Normal")
    st.divider()
    st.markdown('<div class="po-side-section">QUERY BEHAVIOUR</div>', unsafe_allow_html=True)
    st.toggle(
        "Deterministic Grounding Validation",
        key="grounding_validation_enabled",
        help=(
            "Normal mode only. On: run deterministic source-level claim validation. "
            "Off: retain claims after evidence-ID materialization and source formatting."
        ),
    )
    grounding_default = bool(
        (UI_CONFIG.get("generation", {}) or {}).get("grounding_validation_enabled", False)
    )
    st.caption(
        "Effective next query: "
        + ("ON" if st.session_state.grounding_validation_enabled else "OFF")
        + f" · YAML default: {'ON' if grounding_default else 'OFF'}"
    )
    st.toggle(
        "Model-based Query Understanding",
        key="query_understanding_enabled",
        help=(
            "On: use the configured local model to create a validated QueryPlan and retrieval subqueries. "
            "Off: search the original question only."
        ),
    )
    query_understanding_default = bool(
        (UI_CONFIG.get("query_understanding", {}) or {}).get("enabled", False)
    )
    st.caption(
        "Effective next query: "
        + ("ON" if st.session_state.query_understanding_enabled else "OFF")
        + f" · YAML default: {'ON' if query_understanding_default else 'OFF'}"
    )
    if UI_CONFIG_ERROR:
        st.warning(f"UI defaults could not be read from application.yaml: {UI_CONFIG_ERROR}")
    st.divider()
    st.markdown('<div class="po-side-section">CONNECTION</div>', unsafe_allow_html=True)

    if app is None:
        st.info(
            "The first connection loads BGE-M3, the BGE reranker, and GLiNER "
            "(including its DeBERTa backbone) for both retrieval and ingestion. "
            "When Google Drive is mounted, downloaded weights are cached there "
            "and reused after disconnects and new chats."
        )
        if st.button(
            "⚡ Load Models + Existing Database",
            type="primary",
            use_container_width=True,
        ):
            initialization_status = None
            try:
                with st.status(
                    "Initializing the GPU models and database pipeline...",
                    expanded=True,
                ) as initialization_status:
                    # Lazy, process-wide initialization: a second browser tab or
                    # a reconnected Streamlit session reuses the already-loaded
                    # GPU models, Chroma client and BM25 index.
                    with _backend_holder["lock"]:
                        if _backend_holder["app"] is None:
                            from rag_app import App

                            def _show_initialization_stage(message):
                                st.write(message)

                            _backend_holder["app"] = App(
                                progress_callback=_show_initialization_stage
                            )
                        st.session_state.app = _backend_holder["app"]
                    # App construction initializes retrieval models AND the
                    # GLiNER ingestion extractor before returning to the UI.
                    health = st.session_state.app.health_status()
                    st.session_state.ingested = (
                        health.get("active_vector_chunks", 0) > 0
                    )
                    if (
                        health.get("neo4j") == "ready"
                        and health.get("neo4j_schema") == "ready"
                        and health.get("ingestion_model") == "ready"
                    ):
                        initialization_label = "Retrieval and ingestion models, Chroma, and Neo4j are ready."
                    elif health.get("ingestion_model") != "ready":
                        initialization_label = "Retrieval is initialized; GLiNER ingestion model needs attention."
                    else:
                        initialization_label = (
                            "GPU retrieval and ingestion models are ready; Neo4j is unavailable."
                        )
                    initialization_status.update(
                        label=initialization_label, state="complete"
                    )
                if health.get("ingestion_model") == "ready":
                    st.success("BGE-M3, BGE reranker, and GLiNER are loaded for retrieval and ingestion.")
                else:
                    st.error("GLiNER did not load. Document ingestion is not ready.")
                    if health.get("ingestion_model_error"):
                        st.caption(f"GLiNER diagnostic: {health['ingestion_model_error']}")

                if health.get("model_cache_persistent"):
                    st.caption(f"Persistent Hugging Face model cache: {health.get('model_cache_directory')}")
                else:
                    st.warning(
                        "Google Drive was not detected. Model downloads are currently cached "
                        "on the temporary Colab runtime and may need downloading again after a runtime reset."
                    )

                if health.get("neo4j") == "ready" and health.get("neo4j_schema") == "ready":
                    st.success("Chroma and Neo4j are ready.")
                elif health.get("neo4j") == "ready":
                    st.warning(
                        "Neo4j is connected, but schema/recovery initialization is incomplete. "
                        "Existing vector-backed questions can still run; ingestion is disabled."
                    )
                else:
                    st.warning(
                        "Neo4j is unavailable. Existing vector-backed questions can still run; "
                        "new ingestion and graph retrieval require Neo4j connectivity."
                    )
                if health.get("neo4j_error"):
                    st.caption(f"Neo4j diagnostic: {health['neo4j_error']}")
                st.rerun()
            except Exception as exc:
                with _backend_holder["lock"]:
                    cached_app = _backend_holder.get("app")
                    if cached_app is not None:
                        try:
                            cached_app.clear()
                        except Exception:
                            logger.exception("Could not clean up partially initialized backend")
                    _backend_holder["app"] = None
                st.session_state.app = None
                logger.exception("Backend initialization failed")
                if initialization_status is not None:
                    initialization_status.update(
                        label="Backend initialization failed.", state="error"
                    )
                st.error(f"Backend initialization failed: {exc}")
                with st.expander("Startup traceback (for diagnosis)"):
                    st.text("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    st.divider()
    with st.expander("INGEST SOURCE RECORDS", expanded=False):
        st.info(
            "**Dataset:** mount Google Drive and enter its runtime folder path below.\n\n"
            "**Supported:** PDF, TXT, JSON, MD, DOCX, CSV, and web URLs."
        )

        backend_ready = st.session_state.app is not None
        backend_health = {}
        if backend_ready:
            try:
                backend_health = st.session_state.app.health_status()
            except Exception as exc:
                st.warning(f"Could not verify backend health: {exc}")
        neo4j_ingestion_ready = (
            backend_health.get("neo4j") == "ready"
            and backend_health.get("neo4j_schema") == "ready"
        )
        ingestion_disabled = (
            not backend_ready
            or not neo4j_ingestion_ready
            or st.session_state.ingestion_in_progress
        )
        if backend_ready and not neo4j_ingestion_ready:
            if backend_health.get("neo4j") == "ready":
                st.warning(
                    "Neo4j is reachable, but its schema or pending-ingestion recovery "
                    "check did not complete. Ingestion is disabled until that check succeeds."
                )
            else:
                st.warning(
                    "Ingestion is disabled until Neo4j is connected and its schema/recovery "
                    "check succeeds. Vector-only search remains available for existing chunks."
                )

        source_mode = st.radio(
            "Choose one ingestion source",
            ("Upload files", "Dataset folder", "Web URL"),
            horizontal=True,
            disabled=ingestion_disabled,
        )
        folder_path = ""
        uploaded_files = []
        web_url = ""
        if source_mode == "Dataset folder":
            folder_path = st.text_input(
                "Dataset folder path",
                value=os.getenv("DATASET_DIR", ""),
                placeholder="/content/drive/MyDrive/industrial_intelligence_platform",
                disabled=ingestion_disabled,
            )
        elif source_mode == "Upload files":
            uploaded_files = st.file_uploader(
                "Choose documents",
                type=["pdf", "txt", "json", "md", "docx", "csv"],
                accept_multiple_files=True,
                disabled=ingestion_disabled,
            ) or []
        else:
            web_url = st.text_input(
                "Web URL",
                placeholder="https://en.wikipedia.org/wiki/...",
                disabled=ingestion_disabled,
            )

        if st.button(
            "🚀 Run Hybrid Ingestion",
            type="primary",
            use_container_width=True,
            disabled=ingestion_disabled,
        ):
            st.session_state.ingestion_in_progress = True
            # Keep the upload source path deterministic across reruns. The document
            # ID is derived from this path, so a later upload with the same filename
            # becomes a new revision instead of a second active document. The folder
            # is still removed after ingestion; recreating it preserves the same path.
            temp_dir = os.path.join(tempfile.gettempdir(), "correctiverag_uploads")
            os.makedirs(temp_dir, exist_ok=True)
            file_paths = []
            urls = []
            errors = []
            seen_upload_names = set()
            blocked_graph_files = False
            blocked_names = {
                "nodes.csv",
                "edges.csv",
                "plant_topology.graphml",
            }
            extensions = (".pdf", ".txt", ".md", ".json", ".docx", ".csv")

            try:
                if web_url.strip():
                    parsed = urlparse(web_url.strip())
                    if parsed.scheme in {"http", "https"} and parsed.netloc:
                        urls.append(web_url.strip())
                    else:
                        errors.append(
                            "URL must be a complete address starting with "
                            "http:// or https://."
                        )

                for uploaded in uploaded_files or []:
                    if uploaded.name.lower() in blocked_names:
                        blocked_graph_files = True
                        st.warning(
                            f"Blocked `{uploaded.name}`. Provide source documents instead; "
                            "PlantOps infers relationships from document contents."
                        )
                        continue

                    safe_name = uploaded.name.replace("\\", "/").rsplit("/", 1)[-1]
                    if not safe_name or safe_name in {".", ".."}:
                        errors.append("An uploaded file has an invalid filename.")
                        continue
                    normalized_name = safe_name.casefold()
                    if normalized_name in seen_upload_names:
                        errors.append(
                            f"Two uploaded files share the filename {safe_name}; "
                            "upload them separately so replacement is unambiguous."
                        )
                        continue
                    seen_upload_names.add(normalized_name)
                    destination = os.path.join(temp_dir, safe_name)
                    with open(destination, "wb") as output:
                        output.write(uploaded.getbuffer())
                    file_paths.append(destination)

                if folder_path.strip():
                    if not os.path.isdir(folder_path):
                        errors.append(f"Dataset folder does not exist: {folder_path}")
                    else:
                        for root, dirs, files in os.walk(folder_path):
                            dirs[:] = [
                                name
                                for name in dirs
                                if name
                                not in {
                                    ".git",
                                    ".cache",
                                    "__pycache__",
                                    "venv",
                                    ".venv",
                                    "chroma_db",
                                }
                            ]
                            for filename in files:
                                lower_name = filename.lower()
                                if lower_name in blocked_names:
                                    blocked_graph_files = True
                                    continue
                                if lower_name.endswith(extensions):
                                    file_paths.append(os.path.join(root, filename))

                if blocked_graph_files:
                    st.info(
                        "Predefined graph structure files were skipped. "
                        "Relationships are inferred from source documents."
                    )

                if errors:
                    for error in errors:
                        st.error(error)
                elif file_paths or urls:
                    with st.spinner(
                        "Loading sources, replacing matching filenames, and synchronizing stores..."
                    ):
                        report = st.session_state.app.ingest(
                            pdf_file_paths=file_paths,
                            urls=urls,
                            # Filename replacement is explicit only for uploads.
                            # Folder ingestion preserves same-named files in
                            # different directories as separate documents.
                            replace_by_filename=(source_mode == "Upload files"),
                        )
                        health = st.session_state.app.health_status()
                        st.session_state.ingested = (
                            health.get("active_vector_chunks", 0) > 0
                        )

                    st.success(
                        f"Ingestion finished: "
                        f"{report.get('documents_processed', 0)} documents processed, "
                        f"{report.get('documents_replaced', 0)} existing same-name records reconciled, "
                        f"{report.get('chunk_versions_removed_for_replacement', 0)} old chunk versions removed, "
                        f"{report.get('documents_unchanged', 0)} unchanged, "
                        f"{report.get('documents_failed', 0)} failed; "
                        f"{report.get('chunks_processed', 0)} chunks synchronized."
                    )
                    if report.get("load_errors") or report.get("sync_errors"):
                        st.warning(
                            f"Some sources failed: "
                            f"{len(report.get('load_errors', []))} load errors; "
                            f"{len(report.get('sync_errors', []))} synchronization "
                            f"errors. See Colab output for details."
                        )
                        for sync_error in report.get("sync_errors", []):
                            st.error(
                                f"Document synchronization failed for "
                                f"{sync_error.get('document_id', 'unknown document')}: "
                                f"{sync_error.get('error', 'unknown error')}"
                            )
                    if report.get("replacement_receipts"):
                        with st.expander("Verified replacement details"):
                            for receipt in report["replacement_receipts"]:
                                st.write(
                                    f"{receipt['filename']}: updated existing document "
                                    f"{receipt['document_id']}; removed "
                                    f"{receipt['old_chunk_versions_removed']} obsolete chunk version(s), "
                                    f"and {receipt['duplicate_documents_removed']} duplicate document record(s)."
                                )
                else:
                    st.warning("No valid files or URLs were provided.")
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)
                st.session_state.ingestion_in_progress = False

    st.divider()
    with st.expander("SYSTEM HEALTH", expanded=False):
        st.markdown('<div class="po-side-section">SYSTEM HEALTH</div>', unsafe_allow_html=True)
        st.caption(f"Telemetry JSONL: `{telemetry_file_path()}`")

        if st.session_state.app is None:
            st.markdown("**NOT CONNECTED**")
            st.caption("Select “Load Models + Existing Database” to initialize the runtime.")
        else:
            try:
                health = st.session_state.app.health_status()
                st.session_state.ingested = health.get("active_vector_chunks", 0) > 0
                workflow_ready = health.get("workflow") == "ready"
                all_ready = (
                    workflow_ready
                    and health.get("vector_store") == "ready"
                    and health.get("embedding_service") == "ready"
                    and health.get("reranker") == "ready"
                    and health.get("neo4j") == "ready"
                    and health.get("neo4j_schema") == "ready"
                    and str(health.get("graph_vector_index", "")).startswith("ONLINE")
                )
                status = (
                    "READY"
                    if all_ready and st.session_state.ingested
                    else "PARTIAL" if workflow_ready else "OFFLINE"
                )
                st.markdown(
                    f"**{status}** · "
                    f"{health.get('active_vector_chunks', 0)} active chunks"
                )
                st.caption(
                    f"Embedding {health.get('embedding_service', 'unknown')} · "
                    f"Reranker {health.get('reranker', 'unknown')} · "
                    f"Neo4j {health.get('neo4j', 'unknown')} · "
                    f"Neo4j schema {health.get('neo4j_schema', 'unknown')} · "
                    f"RAGAS {health.get('evaluation', 'unknown')}"
                )
                st.caption(
                    f"Vector index: {health.get('vector_index', 'unknown')} · "
                    f"Graph entity index: {health.get('graph_vector_index', 'unknown')}"
                )
                if health.get("neo4j_error"):
                    with st.expander("Neo4j connection diagnostic", expanded=False):
                        st.text(str(health["neo4j_error"]))
            except Exception as exc:
                st.error(f"Could not read system status: {exc}")

            st.markdown("**Backend connection**")
            if st.button("Disconnect backend", use_container_width=True, help="Closes live model and database clients. Your chat history and persistent records are retained."):
                with _backend_holder["lock"]:
                    shared_app = _backend_holder.get("app") or st.session_state.app
                    if shared_app is not None:
                        try:
                            shared_app.clear()
                        except Exception:
                            logger.exception("Error while disconnecting the shared backend")
                    _backend_holder["app"] = None
                # Intentionally preserve messages, completed evaluations, and source history.
                st.session_state.app = None
                st.session_state.ingested = False
                st.rerun()

            st.caption(
                "Disconnect releases the in-memory/GPU clients only. Chat history, Chroma/Neo4j records, "
                "and cached Hugging Face weights are retained."
            )

    st.divider()
    st.markdown('<div class="po-side-section">SESSION</div>', unsafe_allow_html=True)
    if st.button("Clear chat history", use_container_width=True, help="Removes visible messages and per-turn UI results only. The backend stays connected."):
        st.session_state.messages = []
        st.session_state.evaluation_results = {}
        st.session_state.latest_selected_chunks = []
        st.rerun()
    st.caption(
        "Clear chat removes the conversation from this browser session only. It does not disconnect models, "
        "delete source documents, change Chroma/Neo4j, or erase telemetry."
    )


# A compact status strip reuses the health state already retrieved by the sidebar.
health_for_header = backend_health if isinstance(backend_health, dict) else {}
active_chunk_count = health_for_header.get("active_vector_chunks", 0)
try:
    active_chunk_count = int(active_chunk_count or 0)
except (TypeError, ValueError):
    active_chunk_count = 0
vector_ready = (
    app is not None
    and health_for_header.get("vector_store") == "ready"
    and health_for_header.get("embedding_service") == "ready"
)
graph_ready = (
    app is not None
    and health_for_header.get("neo4j") == "ready"
    and health_for_header.get("neo4j_schema") == "ready"
)
vector_label = "READY" if vector_ready else "NOT LOADED" if app is None else "CHECK STATUS"
graph_label = "ONLINE" if graph_ready else "NOT LOADED" if app is None else "OFFLINE / DEGRADED"
mode_value = "FAST" if st.session_state.fast_answer_mode else "NORMAL"
st.html(
    f"""
    <section class="po-status-strip">
        <span class="po-status-chip"><strong>{active_chunk_count:,}</strong> indexed chunks</span>
        <span class="po-status-chip"><i class="po-status-dot {'is-ready' if vector_ready else 'is-offline'}"></i> Vector {html_lib.escape(vector_label)}</span>
        <span class="po-status-chip"><i class="po-status-dot {'is-ready' if graph_ready else 'is-offline'}"></i> Graph {html_lib.escape(graph_label)}</span>
        <span class="po-status-chip">Mode <strong>{html_lib.escape(mode_value)}</strong></span>
    </section>
    """
)

if not st.session_state.messages:
    st.html(
        """
        <section class="po-welcome">
            <div class="po-empty-kicker">YOUR OPERATIONS WORKSPACE</div>
            <div class="po-empty-title">What needs investigating?</div>
            <div class="po-empty-copy">
                Ask a question about an asset, operating event, inspection finding, maintenance action,
                or procurement trail. Answers stay tied to the source records available in your index.
            </div>
        </section>
        """
    )
st.html(
    f'<div class="po-section-line"><strong>CONVERSATION</strong>'
    f'<span>{len(st.session_state.messages)} MESSAGES &nbsp; / &nbsp; {html_lib.escape(mode_value)} MODE</span></div>'
)


def _assistant_message_with_sources(
    answer: str, documents, source_names: list[str] | None = None
) -> str:
    text = str(answer or "").strip()
    names = list(dict.fromkeys(
        str(name).strip()
        for name in (source_names or [])
        if str(name).strip() and str(name).strip() != "source document"
    ))
    documents = list(documents or [])
    if source_names is None:
        source_labels = build_source_label_map(documents)
        for document in documents:
            name = source_label_for_document(document, source_labels)
            if name != "source document" and name not in names:
                names.append(name)
    if names:
        text += "\n\n---\n**Sources:** " + ", ".join(names)
    return text


_SOURCE_FOOTER = "\n\n---\n**Sources:** "


def _split_source_footer(content: str) -> tuple[str, list[str]]:
    text = str(content or "")
    if _SOURCE_FOOTER not in text:
        return text, []
    answer, raw_sources = text.rsplit(_SOURCE_FOOTER, 1)
    sources = [item.strip() for item in raw_sources.split(",") if item.strip()]
    return answer.strip(), sources


def _render_source_chips(sources: list[str]) -> None:
    names = list(dict.fromkeys(str(name).strip() for name in sources if str(name).strip()))
    if not names:
        return
    chips = "".join(
        f'<span class="po-source-chip">{html_lib.escape(name)}</span>'
        for name in names
    )
    st.html(
        f'<div class="po-source-block"><div class="po-source-label">SOURCE RECORDS &nbsp; / &nbsp; {len(names)}</div>'
        f'<div class="po-source-chips">{chips}</div></div>'
    )


def _render_conversation_message(message: dict) -> None:
    role = str(message.get("role", "assistant"))
    content = str(message.get("content", ""))
    with st.chat_message(role):
        if role == "assistant":
            answer, sources = _split_source_footer(content)
            state_label = "ANSWER · SOURCE-LINKED" if sources else "ANSWER"
            st.html(
                f'<div class="po-message-band"><span>{state_label}</span>'
                f'<span class="po-message-state">ANSWER</span></div>'
            )
            st.markdown(answer)
            _render_source_chips(sources)
        else:
            st.html('<div class="po-message-band"><span>YOUR QUESTION</span><span>QUERY</span></div>')
            st.markdown(content)


def _render_debug_panel(title: str, details: dict):
    """Render transient diagnostics without adding them to chat history."""
    with st.expander(title, expanded=True):
        # st.text keeps diagnostics readable without loading Streamlit's
        # dynamically imported syntax-highlighter bundle.
        st.text(json.dumps(details, ensure_ascii=False, indent=2, default=str))


def _pipeline_debug_details(state: dict, query: str, answer_mode: str, exception: str = ""):
    """Keep the failure snapshot complete, scoped to this turn, and JSON-safe."""
    keys = (
        "query_id", "generation_status", "generation_error", "generation_finish_reason",
        "generation_token_usage", "generation_diagnostics", "evidence_selection_status",
        "selected_chunk_count", "query_understanding_status", "planner_status",
        "grounding_validation_enabled", "query_understanding_enabled",
        "query_plan", "retrieval_counts", "graph_retrieval_counts",
        "vector_findings", "graph_findings",
        "vector_status", "vector_errors", "vector_debug", "graph_status",
        "graph_errors", "graph_debug", "corrective_retrieval_status", "correction_action",
        "evaluation_status", "evaluation_reason", "evaluation_metric_errors",
        "evaluation_metric_error_details", "evaluation_metric_warnings",
        "evaluation_metric_diagnostics", "evaluation_metrics_evaluated",
        "evaluation_metrics_requested", "evaluation_metrics_not_run", "evaluation_metrics_not_requested",
        "evaluation_duration_seconds",
    )
    details = {"query": query, "answer_mode": answer_mode}
    details.update({key: state.get(key) for key in keys if key in state})
    if exception:
        details["pipeline_exception"] = exception
    return details


def _ragas_result_is_fast_mode(result: dict) -> bool:
    """Resolve the displayed evaluation mode from the explicit request first.

    The evaluator job carries answer_mode. Metric lists are the next strongest
    signal for older result snapshots. Generation diagnostics are used only as
    a last-resort compatibility fallback; they may belong to an older turn.
    """
    mode = str(result.get("answer_mode") or "").strip().casefold()
    if mode:
        return mode == "extractive_fast"
    requested = list(result.get("requested_metrics", result.get("evaluation_metrics_requested", [])) or [])
    if requested:
        return requested == ["context_relevance"]
    diagnostics = result.get("generation_diagnostics", {}) or {}
    return str(diagnostics.get("status", "")).strip().casefold() == "extractive_fast"


def _ragas_metric_missing_label(result: dict, metric_name: str) -> str:
    """Distinguish excluded, unattempted, unavailable, and failed metrics."""
    fast_mode = _ragas_result_is_fast_mode(result)
    errors = set(result.get("metric_errors", []) or [])
    metrics_not_run = set(result.get("metrics_not_run", []) or [])
    status = str(result.get("evaluation_status", result.get("status", "unavailable")))
    if fast_mode and metric_name != "context_relevance":
        return "Not requested"
    if metric_name in errors:
        return "Error"
    if status == "unavailable":
        return "Unavailable"
    if metric_name in metrics_not_run:
        return "Not run"
    if status == "skipped":
        return "Not run"
    return "N/A"


def _render_ragas_result(result: dict, debug_context: dict | None = None):
    diagnostics_for_answer = result.get("generation_diagnostics", {}) or {}
    fast_mode = _ragas_result_is_fast_mode(result)
    st.html(
        f'<div class="po-eval-header"><span>POST-ANSWER EVALUATION</span>'
        f'<span>{"FAST / 1 METRIC" if fast_mode else "NORMAL / 3 METRICS"}</span></div>'
    )
    errors = result.get("metric_errors", []) or []
    warnings = result.get("metric_warnings", {}) or {}
    status = result.get("evaluation_status", result.get("status", "unavailable"))

    def missing_label(metric_name):
        return _ragas_metric_missing_label(result, metric_name)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric(
            "Context Relevance", result.get("context_relevance"),
            missing_label("context_relevance"),
        )
    with c2:
        render_metric(
            "Faithfulness", None if fast_mode else result.get("faithfulness"),
            missing_label("faithfulness"),
        )
    with c3:
        render_ordinal_metric(
            "Answer Coverage (1–5)", None if fast_mode else result.get("answer_coverage"),
            missing_label("answer_coverage"),
        )
    st.caption(
        "Fast mode scores retrieval relevance only. Normal mode scores source support, "
        "answer completeness (ordinal 1–5), and retrieval relevance."
    )

    metric_diagnostics = result.get("metric_diagnostics", {}) or {}
    diagnostic_failures = {
        name: details
        for name, details in metric_diagnostics.items()
        if str((details or {}).get("status", "")).casefold()
        in {"failed", "timeout", "partial", "skipped_budget", "skipped"}
    }
    evaluation_failed = bool(errors) or status in {"error", "unavailable", "partial"} or bool(diagnostic_failures)

    if evaluation_failed:
        st.warning(result.get("evaluation_reason") or "RAGAS did not complete successfully.")
        _render_debug_panel("RAGAS debug", {
            "status": status,
            "reason": result.get("evaluation_reason", result.get("reason", "")),
            "metrics": {
                "context_relevance": result.get("context_relevance"),
                "faithfulness": result.get("faithfulness"),
                "answer_coverage": result.get("answer_coverage"),
            },
            "requested_metrics": result.get("requested_metrics", result.get("evaluation_metrics_requested", [])),
            "evaluated_metrics": result.get("evaluated_metrics", []),
            "metrics_not_run": result.get("metrics_not_run", []),
            "not_requested_metrics": result.get("not_requested_metrics", []),
            "metric_errors": errors,
            "metric_error_details": result.get("metric_error_details", {}),
            "metric_warnings": warnings,
            "metric_diagnostics": metric_diagnostics,
            "diagnostic_failures": diagnostic_failures,
            "evaluation_duration_seconds": result.get("evaluation_duration_seconds"),
            "generation_diagnostics": diagnostics_for_answer,
            "retrieval_debug": debug_context or {},
        })
    elif warnings:
        # A recovered transient provider error is informational, not a failed
        # evaluation. Keep the success notice but do not open the debug panel.
        st.success(
            result.get("evaluation_reason")
            or "All selected RAGAS metrics returned valid scores. Transient judge errors were recovered."
        )


@st.fragment(run_every=2)
def _poll_ragas_job(app_instance, job_id: str, message_index: int):
    """Poll a background evaluator and update the assistant message when it finishes."""
    manager = getattr(app_instance, "workflow_manager", None)
    job = manager.get_evaluation_job(job_id) if manager is not None else None
    cached = st.session_state.evaluation_results.get(job_id)
    message = (
        st.session_state.messages[message_index]
        if 0 <= message_index < len(st.session_state.messages) else {}
    )
    debug_context = message.get("debug_context", {}) or {}
    if cached is not None:
        _render_ragas_result(cached, debug_context)
        return
    if not job:
        st.caption("RAGAS job is no longer available in this app session.")
        return
    if job.get("status") == "running":
        st.caption("Calculating metrics…")
        return

    st.session_state.evaluation_results[job_id] = job
    # Background evaluation reports metrics only. It must not silently replace
    # the answer already shown to the user with an unevaluated correction.
    st.rerun()


# Render the conversation as query cards and source-linked answer dossiers.
for message in st.session_state.messages:
    _render_conversation_message(message)

chat_disabled = st.session_state.app is None or not st.session_state.ingested
if st.session_state.app is None:
    st.info("Backend disconnected. Your previous conversation is preserved; reconnect from the sidebar to ask another question.")
elif not st.session_state.ingested:
    st.info("Backend connected, but no active source chunks are available yet. Ingest documents to enable search.")
prompt = st.chat_input(
    "Ask about an asset, incident, inspection, work order or procurement record…",
    disabled=chat_disabled,
)

if prompt:
    # A new turn clears the prior metrics before any new retrieval begins.
    st.session_state.evaluation_results = {}
    st.session_state.latest_selected_chunks = []

if not prompt and st.session_state.latest_selected_chunks:
    with st.chat_message("assistant"):
        _render_selected_chunks(st.session_state.latest_selected_chunks)

if not prompt and st.session_state.messages and st.session_state.app is not None:
    latest_message_index = len(st.session_state.messages) - 1
    latest_message = st.session_state.messages[latest_message_index]
    latest_job_id = latest_message.get("evaluation_job_id")
    if latest_message.get("role") == "assistant" and latest_job_id:
        with st.chat_message("assistant"):
            cached = st.session_state.evaluation_results.get(latest_job_id)
            if cached:
                _render_ragas_result(cached, latest_message.get("debug_context", {}))
            else:
                _poll_ragas_job(st.session_state.app, latest_job_id, latest_message_index)
    elif latest_message.get("role") == "assistant" and latest_message.get("evaluation_result"):
        with st.chat_message("assistant"):
            _render_ragas_result(
                latest_message["evaluation_result"], latest_message.get("debug_context", {})
            )

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.html('<div class="po-message-band"><span>YOUR QUESTION</span><span>QUERY</span></div>')
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        st.html('<div class="po-message-band"><span>PLANTOPS RESPONSE</span><span class="po-message-state">PROCESSING</span></div>')
        answer_placeholder = st.empty()

        def show_run_status(stage: str, message: str, state: str = "running"):
            css_state = "is-complete" if state == "complete" else "is-error" if state == "error" else ""
            status_placeholder.markdown(
                f'<div class="po-run-status {css_state}"><span class="po-run-led"></span>'
                f'<div class="po-run-copy"><div class="po-run-stage">{html_lib.escape(stage)}</div>'
                f'<div class="po-run-message">{html_lib.escape(message)}</div></div></div>',
                unsafe_allow_html=True,
            )

        show_run_status("QUERY INTAKE", "Request accepted; preparing shared retrieval.")
        final_state: dict = {}
        generation = ""
        answer_mode = "extractive_fast" if st.session_state.fast_answer_mode else "normal"
        completed_retrieval_nodes: set[str] = set()
        try:
            for step in invoke_with_answer_mode(
                st.session_state.app,
                prompt,
                answer_mode,
                _backend_holder["lock"],
                grounding_validation_enabled=st.session_state.grounding_validation_enabled,
                query_understanding_enabled=st.session_state.query_understanding_enabled,
            ):
                for node_name, state in step.items():
                    final_state.update(state)
                    if node_name == "init_rag":
                        show_run_status("QUERY INTAKE", "Request accepted; preparing the retrieval workflow.")
                    elif node_name in {"analyze_query", "query_understanding"}:
                        if state.get("query_understanding_enabled"):
                            planner_state = state.get("query_understanding_status", "planning")
                            detail = (
                                "Configured model plan validated; original question and model requirements will be searched."
                                if planner_state == "model_plan_validated"
                                else "Model planning failed; searching the original question only."
                            )
                        else:
                            detail = "Model planning is off; searching the original question only."
                        show_run_status("QUERY ANALYSIS", detail)
                    elif node_name == "vector_expert":
                        completed_retrieval_nodes.add(node_name)
                        show_run_status(
                            "DOCUMENT RETRIEVAL",
                            "Dense and BM25 retrieval completed. Waiting for the asset relationship branch." if completed_retrieval_nodes != {"vector_expert", "graph_expert"} else "Document and graph branches are ready; merging the source candidate pool.",
                        )
                    elif node_name == "graph_expert":
                        completed_retrieval_nodes.add(node_name)
                        show_run_status(
                            "ASSET GRAPH",
                            "Relationship search completed. Merging graph context with retrieved source passages." if completed_retrieval_nodes == {"vector_expert", "graph_expert"} else "Tracing asset and component relationships alongside document retrieval.",
                        )
                    elif node_name == "supervisor":
                        diagnostics = state.get("generation_diagnostics") or {}
                        if state.get("generation_status") == "error":
                            show_run_status("ANSWER PROCESSING", "The answer could not be completed; preparing diagnostics.", "error")
                        elif state.get("generation_status") == "partial":
                            show_run_status("ANSWER PROCESSING", "A partial evidence-linked answer is ready.")
                        elif diagnostics.get("deterministic_validation_status") == "not_applicable_extractively_grounded":
                            show_run_status(
                                "ANSWER PROCESSING",
                                "Fast mode returned selected source text; claim validation is not applicable.",
                            )
                        elif diagnostics.get("validation_disabled"):
                            review_status = diagnostics.get("semantic_evidence_review_status")
                            detail = (
                                "Semantic evidence review ran separately; deterministic validation is off."
                                if review_status == "completed"
                                else "Deterministic validation is off; evidence IDs were materialized and source labels retained."
                            )
                            show_run_status("ANSWER PROCESSING", detail)
                        else:
                            show_run_status("SOURCE VALIDATION", "Checking claim quotations, dates, identifiers and numerical values.")
                    elif node_name == "schedule_evaluation":
                        show_run_status("ANSWER READY", "The answer is ready. RAGAS evaluation is continuing in the background.", "complete")
                    else:
                        stage_label = node_name.replace("_", " ").upper()
                        show_run_status("WORKFLOW / " + stage_label, "Processing this workflow stage.")
                    # Ignore transient/internal values; only the supervisor's
                    # user-facing generation payload is rendered as an answer.
                    if node_name == "supervisor" and state.get("generation"):
                        generation = state["generation"]
                        answer_placeholder.markdown(generation)

            if final_state.get("generation_status") == "error":
                show_run_status("ANSWER PROCESSING", "The answer was withheld. Review the request diagnostics below.", "error")
            elif final_state.get("generation_status") == "no_evidence":
                show_run_status("NO SOURCE MATCH", "No supporting source passages were selected for this question.", "error")
            else:
                show_run_status("ANSWER READY", "Source-linked answer returned; RAGAS evaluation runs separately.", "complete")
            generation = str(final_state.get("generation", generation) or "")
            generation_status = final_state.get("generation_status", "unknown")
            selected_docs = final_state.get("selected_evidence", [])
            evaluation_job_id = final_state.get("evaluation_job_id") or ""
            selected_source_labels = build_source_label_map(selected_docs)
            st.session_state.latest_selected_chunks = [
                {
                    "source": source_label_for_document(document, selected_source_labels),
                    "content": str(getattr(document, "page_content", "") or ""),
                }
                for document in selected_docs
            ]
            _render_selected_chunks(st.session_state.latest_selected_chunks)
            message_content = _assistant_message_with_sources(
                generation,
                selected_docs,
                [] if (final_state.get("generation_diagnostics") or {}).get("source_excerpt_fallback")
                else (final_state.get("generation_diagnostics") or {}).get("source_labels_used"),
            ) if generation else "No verified answer was generated for this question."
            display_answer, linked_sources = _split_source_footer(message_content)

            if generation_status == "no_evidence" and generation:
                answer_placeholder.warning(display_answer)
            elif generation_status == "partial" and generation:
                answer_placeholder.markdown(display_answer)
                if (final_state.get("generation_diagnostics") or {}).get("source_excerpt_fallback"):
                    st.caption("SOURCE EXCERPT FALLBACK · These are retrieved passages, not a synthesized or reconciled answer.")
                else:
                    st.caption("PARTIAL RESPONSE · Independently source-checked claims are shown; unsupported claims were withheld.")
            elif generation_status == "error":
                error_detail = str(final_state.get("generation_error", "") or "The answer pipeline returned an unspecified error.")
                if "deterministic source validation" in error_detail.casefold() or "grounding_validation_failed" in error_detail.casefold():
                    answer_placeholder.error("No answer was released because one or more claims failed source validation.")
                    with st.expander("Why the answer was withheld", expanded=True):
                        st.write("The validator requires dates, identifiers, quantities and quotations to be traceable to the cited source. It was not bypassed.")
                        st.text(error_detail)
                else:
                    answer_placeholder.error("The answer pipeline could not complete this request.")
                    with st.expander("Pipeline error details", expanded=True):
                        st.text(error_detail)
            elif generation:
                answer_placeholder.markdown(display_answer)
            else:
                answer_placeholder.warning("No valid answer was generated.")

            _render_source_chips(linked_sources)

            if generation_status in {"error", "no_evidence"} or not generation:
                st.warning("The answer pipeline did not return a verified answer. Diagnostics for this question are shown below.")
                _render_debug_panel(
                    "Pipeline debug",
                    _pipeline_debug_details(final_state, prompt, answer_mode),
                )

            message_record = {"role": "assistant", "content": message_content}
            debug_context = _pipeline_debug_details(final_state, prompt, answer_mode)
            if evaluation_job_id:
                message_record["evaluation_job_id"] = evaluation_job_id
                message_record["debug_context"] = debug_context
            else:
                message_record["evaluation_result"] = {
                    "evaluation_status": final_state.get("evaluation_status", "skipped"),
                    "answer_mode": answer_mode,
                    "evaluation_reason": final_state.get("evaluation_reason", ""),
                    "faithfulness": final_state.get("faithfulness_score"),
                    "answer_coverage": final_state.get("answer_coverage_score"),
                    "context_relevance": final_state.get("context_relevance_score"),
                    "generation_diagnostics": final_state.get("generation_diagnostics", {}),
                    "metric_errors": final_state.get("evaluation_metric_errors", []),
                    "metric_error_details": final_state.get("evaluation_metric_error_details", {}),
                    "metric_warnings": final_state.get("evaluation_metric_warnings", {}),
                    "metric_diagnostics": final_state.get("evaluation_metric_diagnostics", {}),
                    "requested_metrics": final_state.get("evaluation_metrics_requested", []),
                    "evaluated_metrics": final_state.get("evaluation_metrics_evaluated", []),
                    "metrics_not_run": final_state.get("evaluation_metrics_not_run", []),
                    "not_requested_metrics": final_state.get("evaluation_metrics_not_requested", []),
                    "evaluation_duration_seconds": final_state.get("evaluation_duration_seconds"),
                }
            st.session_state.messages.append(message_record)
            message_index = len(st.session_state.messages) - 1

            if evaluation_job_id:
                _poll_ragas_job(st.session_state.app, evaluation_job_id, message_index)
            else:
                _render_ragas_result(message_record["evaluation_result"], debug_context)
        except Exception as exc:
            logger.exception("Interactive query failed")
            status_placeholder.empty()
            st.error("The request could not be completed.")
            with st.expander("Pipeline exception", expanded=True):
                st.text("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
            _render_debug_panel(
                "Pipeline debug",
                _pipeline_debug_details(final_state, prompt, answer_mode, str(exc)),
            )
