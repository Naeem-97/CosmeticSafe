import streamlit as st
import pandas as pd
import altair as alt
from pathlib import Path
import sys
import re
import json

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

try:
    import pytesseract
except ImportError:
    pytesseract = None

TESSERACT_PATH = Path(
    r"C:\Users\Sub Admin\AppData\Local\Tesseract-OCR\tesseract.exe"
)
if pytesseract is not None and TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)


# =========================================================
# PROJECT PATH
# =========================================================

BASE = Path(__file__).resolve().parent

sys.path.append(str(BASE / "src"))


# =========================================================
# PROJECT MODULES
# =========================================================

from preprocess import split_ingredients

from dupe_engine import build_similarity_index, find_potential_dupes

from skin_type_model import (
    train_skin_type_model,
    predict_skin_types,
    get_skin_type_ingredient_status,
)

from ingredient_identity import (
    load_identity_table,
    build_safety_lookup,
    resolve_ingredient,
    split_concentration,
)

from product_research import concentration_evidence

from hazard_ml import (
    train_tox21_model,
    predict_tox21,
    lookup_pubchem_smiles,
    lookup_pubchem_cas,
)

from chemical_identity import load_chemical_identity, lookup_local_structure

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(page_title="CosmeticSafe AI", page_icon="💄", layout="wide")

st.markdown(
    """
<style>

/* =========================================================
   COSMETICSAFE AI — VISUAL FOUNDATION
   UI ONLY — NO ANALYSIS LOGIC
   ========================================================= */

:root {
    --cs-primary: #111827;
    --cs-secondary: #64748b;
    --cs-border: rgba(15, 23, 42, 0.10);
    --cs-surface: rgba(255, 255, 255, 0.82);
    --cs-soft: #f8fafc;
}

/* Main application background */
.stApp {
    background:
        radial-gradient(
            circle at 10% 0%,
            rgba(226, 232, 240, 0.55),
            transparent 32%
        ),
        linear-gradient(
            180deg,
            #ffffff 0%,
            #f8fafc 100%
        );
}

/* Main content width */
.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

/* Hide Streamlit branding/footer */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* =========================================================
   TYPOGRAPHY
   ========================================================= */

h1 {
    font-size: 2.8rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.04em;
    color: var(--cs-primary);
}

h2 {
    font-weight: 750 !important;
    letter-spacing: -0.025em;
}

h3 {
    font-weight: 700 !important;
}

/* =========================================================
   PRODUCT HERO
   ========================================================= */

.hero-section {
    position: relative;
    overflow: hidden;
    isolation: isolate;
    margin: 0 0 1.55rem;
    padding: clamp(2rem, 5vw, 3.6rem) 1.5rem 2.1rem;
    text-align: center;
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 28px;
    background:
        radial-gradient(ellipse at 50% 0%, rgba(214, 239, 231, 0.82), transparent 56%),
        linear-gradient(140deg, #ffffff 0%, #f7fbfa 56%, #f4f8fb 100%);
    box-shadow: 0 20px 54px rgba(15, 23, 42, 0.055);
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.42rem 0.78rem;
    border: 1px solid rgba(47, 127, 112, 0.16);
    border-radius: 999px;
    color: #356b5e;
    background: rgba(239, 249, 246, 0.88);
    font-size: 0.72rem;
    font-weight: 750;
    letter-spacing: 0.11em;
}

.hero-section h1 {
    max-width: 54rem;
    margin: 1rem auto 0.75rem;
    font-size: clamp(2.15rem, 4.5vw, 3.55rem) !important;
    line-height: 1.06;
}

.hero-section p {
    max-width: 42rem;
    margin: 0 auto;
    color: #64748b;
    font-size: 1.02rem;
    line-height: 1.6;
}

.hero-points {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.55rem;
    margin-top: 1.25rem;
}

.hero-points span {
    display: inline-flex;
    align-items: center;
    gap: 0.48rem;
    padding: 0.48rem 0.75rem;
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 999px;
    color: #475569;
    background: rgba(255, 255, 255, 0.76);
    font-size: 0.82rem;
    font-weight: 650;
}

.hero-points span::before {
    content: "";
    width: 0.42rem;
    height: 0.42rem;
    flex: 0 0 0.42rem;
    border-radius: 50%;
    background: #4c8b7c;
    box-shadow: 0 0 0 3px rgba(76, 139, 124, 0.12);
}

/* =========================================================
   TABS
   ========================================================= */

.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    border-bottom: 1px solid var(--cs-border);
}

.stTabs [data-baseweb="tab"] {
    height: 3rem;
    padding: 0 1.1rem;
    font-weight: 650;
    border-radius: 10px 10px 0 0;
}

.stTabs [aria-selected="true"] {
    font-weight: 750;
}

/* =========================================================
   INPUTS
   ========================================================= */

div[data-baseweb="input"],
div[data-baseweb="textarea"],
div[data-baseweb="select"] {
    border-radius: 12px;
}

textarea {
    border-radius: 14px !important;
}

/* =========================================================
   BUTTONS
   ========================================================= */

.stButton > button {
    border-radius: 11px;
    min-height: 2.75rem;
    padding: 0.55rem 1.2rem;
    font-weight: 700;
    transition: all 0.18s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
}

/* =========================================================
   FILE UPLOADER
   ========================================================= */

section[data-testid="stFileUploader"] {
    border: 1px dashed rgba(71, 112, 104, 0.38);
    border-radius: 18px;
    padding: 1rem;
    background: linear-gradient(145deg, rgba(245, 250, 248, 0.96), rgba(248, 250, 252, 0.88));
    transition: border-color 0.18s ease, background 0.18s ease;
}

section[data-testid="stFileUploader"]:hover {
    border-color: rgba(71, 112, 104, 0.72);
    background: rgba(242, 249, 246, 0.98);
}

.scanner-eyebrow {
    color: #52766b;
    font-size: 0.76rem;
    font-weight: 750;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 0.25rem 0 0.45rem;
}

.scanner-intro {
    color: #64748b;
    font-size: 0.98rem;
    margin: -0.45rem 0 1.35rem;
}

.scanner-header {
    padding: 0.2rem 0 1.1rem;
    text-align: center;
}

.scanner-header .scanner-eyebrow {
    margin: 0.25rem 0 0.55rem;
}

.scanner-header h2 {
    margin: 0 0 0.55rem;
    font-size: clamp(1.45rem, 2.8vw, 2rem) !important;
    line-height: 1.2;
}

.scanner-header .scanner-intro {
    max-width: 42rem;
    margin: 0 auto;
}

.st-key-scanner_input {
    border: 1px solid rgba(15, 23, 42, 0.10) !important;
    border-radius: 22px !important;
    background:
        radial-gradient(circle at 100% 0%, rgba(219, 239, 234, 0.64), transparent 34%),
        rgba(255, 255, 255, 0.84) !important;
    box-shadow: 0 16px 42px rgba(15, 23, 42, 0.055);
    padding: 0.8rem 1rem 1.2rem;
}

.st-key-scanner_input [data-testid="stHorizontalBlock"] {
    align-items: stretch;
}

.st-key-scanner_input [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {
    display: flex;
    align-items: center;
    justify-content: center;
}

.st-key-scanner_input textarea {
    min-height: 250px;
    border-color: rgba(15, 23, 42, 0.12) !important;
    background: rgba(255, 255, 255, 0.88);
}

.st-key-scanner_input [data-testid="stImage"] img {
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 14px;
}

.scanner-step {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.65rem;
    border-radius: 999px;
    color: #356b5e;
    background: rgba(223, 240, 234, 0.82);
    font-size: 0.76rem;
    font-weight: 750;
    letter-spacing: 0.03em;
    margin: 0.35rem 0 0.75rem;
}

.scanner-card-title {
    font-size: 1.1rem;
    font-weight: 750;
    letter-spacing: -0.015em;
    margin: 0.3rem 0 0.2rem;
}

.scanner-card-copy {
    color: #64748b;
    font-size: 0.9rem;
    margin: 0 0 0.8rem;
}

.scanner-supported {
    color: #758397;
    font-size: 0.78rem;
    margin: -0.35rem 0 0.8rem;
}

.skin-type-copy {
    color: #64748b;
    font-size: 0.88rem;
    margin: -0.3rem 0 0.55rem;
}

.scanner-analyze-copy {
    color: #64748b;
    font-size: 0.88rem;
    margin: 1.35rem 0 0.65rem;
}

.scanner-or {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    color: #94a3b8;
    font-size: 0.74rem;
    font-weight: 750;
    letter-spacing: 0.13em;
    margin: 1.25rem 0;
}

.scanner-or::before,
.scanner-or::after {
    content: "";
    height: 1px;
    flex: 1;
    background: rgba(100, 116, 139, 0.20);
}

.stButton > button[kind="primary"] {
    min-height: 3.15rem;
    border-radius: 13px;
    box-shadow: 0 8px 18px rgba(31, 119, 100, 0.16);
}

.st-key-scanner_input .stButton > button[kind="primary"] {
    border: 0;
    color: #ffffff;
    background: linear-gradient(135deg, #2f7f70, #24695c);
}

.st-key-scanner_input .stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #286f62, #1f5e52);
    box-shadow: 0 10px 22px rgba(31, 119, 100, 0.22);
}

@media (max-width: 640px) {
    .block-container {
        padding: 1.2rem 0.8rem 2.5rem;
    }

    .hero-section {
        margin-bottom: 1rem;
        padding: 2rem 1rem 1.5rem;
        border-radius: 22px;
    }

    .hero-section p {
        font-size: 0.94rem;
    }

    .hero-points {
        gap: 0.4rem;
    }

    .hero-points span {
        font-size: 0.76rem;
    }

    .st-key-scanner_input {
        padding: 0.65rem 0.7rem 1rem;
        border-radius: 18px !important;
    }

    .st-key-scanner_input textarea {
        min-height: 210px;
    }

    .st-key-scanner_input [data-testid="stHorizontalBlock"] {
        flex-direction: column;
    }

    .st-key-scanner_input [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 auto !important;
    }

    .st-key-scanner_input [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {
        width: min(100%, 7rem) !important;
        min-height: 2.3rem;
        align-self: center;
        flex: 0 0 auto !important;
    }

    .scanner-or {
        margin: 0.4rem 0;
    }
}

/* =========================================================
   EXPANDERS
   ========================================================= */

[data-testid="stExpander"] {
    border: 1px solid var(--cs-border);
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.70);
}

/* =========================================================
   EXISTING RESULT COMPONENTS
   ========================================================= */

.result-card {
    padding: 1.35rem 1.45rem;
    border: 1px solid var(--cs-border);
    border-radius: 18px;
    background: var(--cs-surface);
    margin-bottom: 1rem;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.045);
}

.result-card--clear {
    border-color: rgba(22, 101, 52, 0.20);
    background: linear-gradient(135deg, rgba(240, 253, 244, 0.96), rgba(255, 255, 255, 0.90));
}

.result-card--review {
    border-color: rgba(194, 101, 18, 0.24);
    background: linear-gradient(135deg, rgba(255, 247, 237, 0.96), rgba(255, 255, 255, 0.90));
}

.result-card--limited {
    border-color: rgba(100, 116, 139, 0.22);
    background: linear-gradient(135deg, rgba(248, 250, 252, 0.96), rgba(255, 255, 255, 0.90));
}

.result-kicker {
    font-size: 0.76rem;
    font-weight: 750;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    opacity: 0.62;
    margin-bottom: 0.35rem;
}

.result-status {
    font-size: 1.55rem;
    font-weight: 750;
    margin-bottom: 0.25rem;
}

.result-score {
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.05;
}

.result-muted {
    opacity: 0.70;
    font-size: 0.9rem;
}

.mini-card {
    padding: 1rem 1.05rem;
    border: 1px solid var(--cs-border);
    border-radius: 14px;
    background: rgba(248, 250, 252, 0.72);
    height: 100%;
}

.st-key-product_summary_metrics [data-testid="stHorizontalBlock"] {
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    gap: 0.75rem;
}

.st-key-analysis_summary_metrics [data-testid="stHorizontalBlock"] {
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    gap: 0.75rem;
}

.st-key-product_summary_metrics [data-testid="stColumn"],
.st-key-analysis_summary_metrics [data-testid="stColumn"] {
    min-width: 0;
    flex: 1 1 calc(20% - 0.75rem) !important;
    width: calc(20% - 0.75rem) !important;
}

.st-key-product_summary_metrics .mini-card,
.st-key-analysis_summary_metrics .mini-card {
    box-sizing: border-box;
    min-height: 7rem;
    padding: 1rem;
    background: rgba(255, 255, 255, 0.88);
    box-shadow: 0 5px 16px rgba(15, 23, 42, 0.035);
}

@media (max-width: 900px) {
    .st-key-product_summary_metrics [data-testid="stColumn"],
    .st-key-analysis_summary_metrics [data-testid="stColumn"] {
        flex-basis: calc(33.333% - 0.8rem) !important;
        width: calc(33.333% - 0.8rem) !important;
    }
}

@media (max-width: 640px) {
    .st-key-product_summary_metrics [data-testid="stHorizontalBlock"],
    .st-key-analysis_summary_metrics [data-testid="stHorizontalBlock"] {
        flex-direction: column;
    }

    .st-key-product_summary_metrics [data-testid="stColumn"],
    .st-key-analysis_summary_metrics [data-testid="stColumn"] {
        flex: 1 1 auto !important;
        width: 100% !important;
    }
}

.metric-card-label {
    color: #64748b;
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.25;
    margin-bottom: 0.45rem;
}

.metric-card-detail {
    color: #94a3b8;
    font-size: 0.74rem;
    line-height: 1.3;
    margin-top: 0.25rem;
}

.result-disclaimer {
    color: #64748b;
    font-size: 0.83rem;
    line-height: 1.45;
    margin-top: 0.85rem;
}

.skin-estimate-summary {
    padding: 1.1rem 1.2rem;
    border: 1px solid rgba(47, 127, 112, 0.18);
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(239, 249, 246, 0.94), rgba(255, 255, 255, 0.88));
    margin-bottom: 1rem;
}

.skin-estimate-kicker,
.coverage-card-kicker {
    color: #52766b;
    font-size: 0.72rem;
    font-weight: 750;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.skin-estimate-title {
    color: #1f2937;
    font-size: 1.15rem;
    font-weight: 750;
    margin: 0.25rem 0;
}

.skin-estimate-copy {
    color: #526174;
    font-size: 0.9rem;
    line-height: 1.5;
    margin: 0;
}

.st-key-skin_coverage_included,
.st-key-skin_coverage_excluded {
    border-radius: 14px !important;
    min-height: 100%;
}

.st-key-skin_coverage_included {
    border-color: rgba(47, 127, 112, 0.20) !important;
    background: rgba(240, 253, 250, 0.68) !important;
}

.st-key-skin_coverage_excluded {
    border-color: rgba(180, 123, 23, 0.20) !important;
    background: rgba(255, 251, 235, 0.74) !important;
}

.coverage-card-title {
    color: #1f2937;
    font-size: 1rem;
    font-weight: 750;
    margin: 0.25rem 0;
}

.coverage-card-copy {
    color: #64748b;
    font-size: 0.86rem;
    line-height: 1.45;
    margin: 0;
}

[class*="st-key-ingredient_card_"] {
    border-color: rgba(15, 23, 42, 0.10) !important;
    border-radius: 16px !important;
    background: rgba(255, 255, 255, 0.76) !important;
    box-shadow: 0 5px 18px rgba(15, 23, 42, 0.035);
}

.ingredient-status-pill {
    display: inline-flex;
    justify-content: center;
    width: 100%;
    box-sizing: border-box;
    padding: 0.48rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 750;
    line-height: 1.25;
    text-align: center;
}

.ingredient-status-pill--review {
    color: #9a4b0b;
    background: #fff1e4;
}

.ingredient-status-pill--clear {
    color: #176147;
    background: #e8f7ee;
}

.ingredient-status-pill--non-discrete {
    color: #285b93;
    background: #eaf3ff;
}

.ingredient-status-pill--limited {
    color: #596579;
    background: #f0f3f7;
}

.ingredient-evidence-label {
    color: #64748b;
    font-size: 0.72rem;
    font-weight: 750;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 0.85rem 0 0.2rem;
}

.ingredient-quick-fact {
    color: #64748b;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.22rem;
}

.section-note {
    opacity: 0.70;
    font-size: 0.9rem;
    margin-top: -0.35rem;
    margin-bottom: 0.8rem;
}

.st-key-dupe_controls {
    margin: 0.7rem 0 1.1rem;
    padding: 1rem 1.1rem;
    border: 1px solid rgba(15, 23, 42, 0.10) !important;
    border-radius: 18px !important;
    background: rgba(255, 255, 255, 0.82) !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.04);
}

.st-key-dupe_selected {
    margin: 0.9rem 0 1rem;
}

[class*="st-key-dupe_result_"],
[class*="st-key-cheaper_alternative_"] {
    margin: 0.65rem 0;
    padding: 0.25rem 0.4rem;
    border-color: rgba(15, 23, 42, 0.10) !important;
    border-radius: 18px !important;
    background: rgba(255, 255, 255, 0.86) !important;
    box-shadow: 0 7px 22px rgba(15, 23, 42, 0.045);
}

.dupe-card-price {
    color: #526174;
    font-size: 0.88rem;
}

.dupe-card-savings {
    color: #176147;
    font-size: 1.15rem;
    font-weight: 800;
    line-height: 1.2;
}

.dupe-card-kicker {
    color: #64748b;
    font-size: 0.72rem;
    font-weight: 750;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.st-key-analysis_summary_metrics {
    margin: 0.5rem 0 1rem;
}

.st-key-analysis_summary_metrics .mini-card {
    border-color: rgba(47, 127, 112, 0.13);
    box-shadow: 0 7px 20px rgba(15, 23, 42, 0.045);
}

.st-key-skin_scores_table,
.st-key-hazard_results_table,
.st-key-dupe_comparison_table {
    margin: 0.55rem 0 0.9rem;
    padding: 0.35rem;
    overflow: hidden;
    border: 1px solid rgba(15, 23, 42, 0.10);
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.88);
    box-shadow: 0 7px 22px rgba(15, 23, 42, 0.04);
}

.st-key-chemical_explanation,
.st-key-interpretation_content,
.st-key-dupe_explanation {
    margin: 0.6rem 0 0.9rem;
    padding: 0.9rem 1rem;
    border: 1px solid rgba(47, 127, 112, 0.14);
    border-radius: 15px;
    background: linear-gradient(135deg, rgba(245, 250, 248, 0.94), rgba(255, 255, 255, 0.92));
}

.ui-info-heading {
    margin: 0 0 0.35rem;
    color: #334155;
    font-size: 0.82rem;
    font-weight: 750;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.ui-info-copy {
    margin: 0;
    color: #526174;
    font-size: 0.88rem;
    line-height: 1.55;
}

.dupe-result-summary {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin: 0.75rem 0 0.55rem;
    padding: 0.85rem 1rem;
    border: 1px solid rgba(47, 127, 112, 0.18);
    border-radius: 14px;
    background: linear-gradient(120deg, rgba(239, 249, 246, 0.92), rgba(255, 255, 255, 0.94));
}

.dupe-result-summary-label {
    color: #356b5e;
    font-size: 0.76rem;
    font-weight: 750;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.dupe-result-summary-count {
    color: #1f2937;
    font-size: 1rem;
    font-weight: 750;
}

.st-key-ingredient_grid [class*="st-key-ingredient_card_"] {
    min-height: 100%;
}

.st-key-dupe_result_grid [class*="st-key-dupe_result_"],
.st-key-cheaper_alternative_grid [class*="st-key-cheaper_alternative_"] {
    min-height: 100%;
    margin: 0 0 0.85rem;
    padding: 0.1rem 0.25rem;
}

.dupe-metadata-label {
    color: #64748b;
    font-size: 0.68rem;
    font-weight: 750;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

.dupe-metadata-value {
    color: #334155;
    font-size: 0.84rem;
    font-weight: 650;
    overflow-wrap: anywhere;
}

.st-key-dupe_filter_toggle {
    margin-top: 0.65rem;
    padding: 0.55rem 0.75rem;
    border: 1px solid rgba(47, 127, 112, 0.14);
    border-radius: 12px;
    background: rgba(245, 250, 248, 0.70);
}

@media (max-width: 640px) {
    [class*="st-key-ingredient_card_"] [data-testid="stHorizontalBlock"],
    .st-key-skin_coverage_summary [data-testid="stHorizontalBlock"],
    .st-key-dupe_controls [data-testid="stHorizontalBlock"],
    [class*="st-key-dupe_result_"] [data-testid="stHorizontalBlock"],
    [class*="st-key-cheaper_alternative_"] [data-testid="stHorizontalBlock"] {
        flex-direction: column;
        gap: 0.35rem;
    }

    [class*="st-key-ingredient_card_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-skin_coverage_summary [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-dupe_controls [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [class*="st-key-dupe_result_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [class*="st-key-cheaper_alternative_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 auto !important;
    }

    .st-key-dupe_controls {
        padding: 0.75rem;
        border-radius: 15px !important;
    }

    .dupe-result-summary {
        align-items: flex-start;
        flex-direction: column;
        gap: 0.2rem;
    }
}

</style>
""",
    unsafe_allow_html=True,
)


def style_ui_table(dataframe, highlight_max_column=None, formatters=None):
    """Apply presentation-only styling to a displayed dataframe."""
    styled = dataframe.style.set_table_styles(
        [
            {
                "selector": "thead th",
                "props": [
                    ("background-color", "#f1f6f4"),
                    ("color", "#334155"),
                    ("font-weight", "700"),
                    ("font-size", "0.82rem"),
                    ("padding", "0.7rem 0.8rem"),
                    ("border-bottom", "1px solid #dce7e3"),
                    ("text-align", "left"),
                ],
            },
            {
                "selector": "tbody td",
                "props": [
                    ("color", "#475569"),
                    ("font-size", "0.84rem"),
                    ("padding", "0.68rem 0.8rem"),
                    ("border-bottom", "1px solid #edf1f3"),
                    ("vertical-align", "middle"),
                ],
            },
            {
                "selector": "tbody tr:last-child td",
                "props": [("border-bottom", "0")],
            },
            {
                "selector": "table",
                "props": [
                    ("border-collapse", "separate"),
                    ("border-spacing", "0"),
                    ("width", "100%"),
                ],
            },
        ]
    )
    if formatters:
        styled = styled.format(formatters)
    if highlight_max_column and not dataframe.empty:
        best_index = dataframe[highlight_max_column].idxmax()
        styled = styled.apply(
            lambda row: [
                "background-color: #eef8f3; color: #176147; font-weight: 650"
                if row.name == best_index
                else ""
                for _ in row
            ],
            axis=1,
        )
    return styled


st.markdown(
    """
    <div class="hero-section">
        <div class="hero-badge">ML-BASED COSMETIC ANALYSIS</div>
        <h1>Understand what's in your skincare.</h1>
        <p>
            Analyze cosmetic ingredients for safety evidence,
            skin-type suitability, chemical screening, and potential dupes.
        </p>
        <div class="hero-points">
            <span>Safety Evidence</span>
            <span>Skin-Type Suitability</span>
            <span>Chemical Screening</span>
            <span>Potential Dupe Detection</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# INGREDIENT NORMALIZATION
# =========================================================


def normalize_ingredient(name):
    """Normalize ingredient names while preserving meaningful chemical characters."""
    if pd.isna(name):
        return ""
    name = str(name).lower().strip()
    name = re.sub(r"\bparfum\b", "fragrance", name)
    name = re.sub(r"\s*/\s*", "/", name)
    name = re.sub(r"\s*-\s*", "-", name)
    name = re.sub(r"^[,.;:]+|[,.;:]+$", "", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


# =========================================================
# OCR TEXT CLEANING
# =========================================================


def clean_ocr_text(text):
    """
    Clean OCR output while preserving cosmetic ingredient names.
    The result remains editable by the user before analysis.
    """

    text = str(text)

    # Remove form-feed and normalize line endings
    text = text.replace("\x0c", " ")
    text = text.replace("\r", "\n")

    # Remove the Ingredients heading
    text = re.sub(
        r"\b(?:ingredients?|ingredient\s+list)\b\s*[:\-]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Remove common marketing phrases
    marketing_patterns = [
        r"dermatologically tested",
        r"ph balanced",
        r"free of",
        r"sles",
        r"sulfates",
        r"phthalates",
        r"artificial fragrances",
        r"natural ingredients",
        r"pollution protection",
        r"unclogs pores",
    ]

    for pattern in marketing_patterns:

        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Remove isolated OCR junk symbols
    text = re.sub(r"(?<![A-Za-z0-9])[|\\`~^]+(?![A-Za-z0-9])", " ", text)

    # Remove isolated @, >, #, $
    text = re.sub(r"(?<![A-Za-z0-9])[>@#$]+(?=\s|,|$)", " ", text)

    cleaned_lines = []

    for line in text.splitlines():

        line = re.sub(r"[ \t]+", " ", line).strip()

        if not line:
            continue

        # Normalize spaces around commas
        line = re.sub(r"\s*,\s*", ", ", line)

        # Remove repeated commas
        line = re.sub(r",\s*,+", ", ", line)

        # Remove isolated punctuation
        if re.fullmatch(r"[\s,.;:_\-]+", line):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip(" ,.-:;|")


# =========================================================
# OCR IMAGE EXTRACTION
# =========================================================


def extract_text_with_tesseract(image):
    """
    Extract ingredient text with Tesseract when PaddleOCR is unavailable.

    The pipeline:
    1. Detects the Ingredients heading when possible.
    2. Crops the region below the heading.
    3. Upscales the image.
    4. Applies multiple preprocessing variants.
    5. Runs multiple Tesseract configurations.
    6. Selects the most useful OCR result.
    """

    from PIL import ImageOps, ImageEnhance, ImageFilter

    # ---------------------------------------------------------
    # Convert image to RGB
    # ---------------------------------------------------------

    image = image.convert("RGB")

    # ---------------------------------------------------------
    # First OCR pass: locate the "Ingredients" heading
    # ---------------------------------------------------------

    preview = ImageOps.grayscale(image)

    pw, ph = preview.size

    # Moderate upscale for heading detection
    preview = preview.resize((pw * 2, ph * 2), Image.Resampling.LANCZOS)

    heading_text = pytesseract.image_to_data(
        preview, config="--oem 3 --psm 11", output_type=pytesseract.Output.DICT
    )

    crop_top = 0

    # Try to find the word "Ingredients"
    for i, word in enumerate(heading_text["text"]):

        cleaned_word = re.sub(r"[^a-zA-Z]", "", str(word)).lower()

        if cleaned_word.startswith("ingredient") or cleaned_word.startswith(
            "ingredien"
        ):
            try:
                y = int(heading_text["top"][i])
                h = int(heading_text["height"][i])

                # Start below the heading
                crop_top = max(0, y + h - 10)

                # Convert coordinates back to original image scale
                crop_top = int(crop_top / 2)

            except Exception:
                crop_top = 0

            break

    # ---------------------------------------------------------
    # Crop below Ingredients heading
    # ---------------------------------------------------------

    width, height = image.size

    if crop_top > 0 and crop_top < height - 50:

        # Leave a small margin around the detected area
        crop_top = max(0, crop_top)

        ingredient_region = image.crop((0, crop_top, width, height))

    else:
        # If heading detection fails, use complete image
        ingredient_region = image

    # ---------------------------------------------------------
    # Upscale ingredient region
    # ---------------------------------------------------------

    width, height = ingredient_region.size

    ingredient_region = ingredient_region.resize(
        (width * 3, height * 3), Image.Resampling.LANCZOS
    )

    # ---------------------------------------------------------
    # Grayscale
    # ---------------------------------------------------------

    gray = ImageOps.grayscale(ingredient_region)

    # ---------------------------------------------------------
    # Improve contrast and sharpness
    # ---------------------------------------------------------

    enhanced = ImageEnhance.Contrast(gray).enhance(2.2)

    enhanced = ImageEnhance.Sharpness(enhanced).enhance(2.0)

    enhanced = enhanced.filter(ImageFilter.SHARPEN)

    # ---------------------------------------------------------
    # Threshold variants
    # ---------------------------------------------------------

    threshold_150 = enhanced.point(lambda p: 255 if p > 150 else 0)

    threshold_175 = enhanced.point(lambda p: 255 if p > 175 else 0)

    # ---------------------------------------------------------
    # OCR candidates
    # ---------------------------------------------------------

    candidates = []

    ocr_variants = [
        # Normal grayscale
        (enhanced, "--oem 3 --psm 6"),
        # Sparse text
        (enhanced, "--oem 3 --psm 11"),
        # Threshold
        (threshold_150, "--oem 3 --psm 6"),
        # Stronger threshold
        (threshold_175, "--oem 3 --psm 6"),
        # Single-column layout
        (enhanced, "--oem 3 --psm 4"),
    ]

    for img, config in ocr_variants:

        try:

            text = pytesseract.image_to_string(img, config=config)

            text = clean_ocr_text(text)

            if text.strip():
                candidates.append(text)

        except Exception:
            continue

    # ---------------------------------------------------------
    # If nothing was detected
    # ---------------------------------------------------------

    if not candidates:
        return ""

    # ---------------------------------------------------------
    # Remove obvious package/marketing lines
    # ---------------------------------------------------------

    def remove_non_ingredient_lines(text):

        lines = []

        unwanted_patterns = [
            r"^\s*himalaya\s*$",
            r"^\s*herbals\s*$",
            r"purifying neem face wash",
            r"face wash",
            r"^\s*ingredients?\s*$",
            r"^\s*product\s*$",
            r"^\s*directions?\s*$",
            r"^\s*warning\s*$",
            r"^\s*net weight\s*$",
        ]

        for line in text.splitlines():

            line_clean = line.strip()

            if not line_clean:
                continue

            unwanted = False

            for pattern in unwanted_patterns:

                if re.search(pattern, line_clean, flags=re.IGNORECASE):
                    unwanted = True
                    break

            if not unwanted:
                lines.append(line_clean)

        return "\n".join(lines)

    candidates = [remove_non_ingredient_lines(text) for text in candidates]

    candidates = [text for text in candidates if text.strip()]

    if not candidates:
        return ""

    # ---------------------------------------------------------
    # OCR quality scoring
    # ---------------------------------------------------------

    def ocr_quality(text):

        alpha = len(re.findall(r"[A-Za-z]", text))

        words = len(re.findall(r"\b[A-Za-z]{3,}\b", text))

        commas = text.count(",")

        # Penalize obvious OCR junk
        bad_tokens = len(
            re.findall(r"(?<![A-Za-z0-9])" r"[|>@#$~^`]+" r"(?![A-Za-z0-9])", text)
        )

        return alpha + words * 5 + commas * 3 - bad_tokens * 15

    # ---------------------------------------------------------
    # Select best candidate
    # ---------------------------------------------------------

    best_text = max(candidates, key=ocr_quality)

    return best_text.strip()


@st.cache_resource(show_spinner=False)
def get_paddle_ocr():
    """Load PaddleOCR once per Streamlit process."""
    try:
        from paddleocr import PaddleOCR
    except ImportError as error:
        raise RuntimeError(
            "PaddleOCR is not installed. Install paddlepaddle and paddleocr first."
        ) from error

    try:
        return PaddleOCR(
            lang="en",
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            device="cpu",
            enable_mkldnn=False,
        )
    except TypeError:
        # PaddleOCR 2.x uses this constructor and still provides detection,
        # recognition confidence, and per-line orientation classification.
        return PaddleOCR(
            use_angle_cls=True,
            lang="en",
            use_gpu=False,
            enable_mkldnn=False,
        )


def _box_sort_key(box):
    if box is None:
        return (0, 0)

    points = np.asarray(box, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        return (0, 0)

    return (float(points[:, 1].mean()), float(points[:, 0].mean()))


def _paddle_page_to_lines(page):
    """Read the public result shapes returned by PaddleOCR 2.x and 3.x."""
    payload = page
    if not isinstance(payload, dict):
        payload = getattr(page, "json", payload)
        payload = payload() if callable(payload) else payload

    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return []

    if not isinstance(payload, dict):
        return []

    payload = payload.get("res", payload)
    texts = payload.get("rec_texts") or []
    scores = payload.get("rec_scores") or []
    boxes = payload.get("rec_polys") or payload.get("dt_polys") or []

    lines = []
    for index, text in enumerate(texts):
        text = str(text).strip()
        if not text:
            continue

        score = float(scores[index]) if index < len(scores) else 0.0
        box = boxes[index] if index < len(boxes) else None
        lines.append({"text": text, "confidence": score, "box": box})

    return sorted(lines, key=lambda line: _box_sort_key(line["box"]))


def _run_paddle_ocr(image):
    """Run PaddleOCR and normalize either supported result format."""
    ocr = get_paddle_ocr()
    image_array = np.asarray(image)

    if hasattr(ocr, "predict"):
        pages = list(ocr.predict(image_array))
        lines = [
            line
            for page in pages
            for line in _paddle_page_to_lines(page)
        ]
        if lines:
            return lines

    legacy_pages = ocr.ocr(image_array, cls=True)
    legacy_lines = legacy_pages[0] if legacy_pages else []
    lines = []
    for item in legacy_lines or []:
        if not item or len(item) < 2:
            continue

        text, confidence = item[1]
        text = str(text).strip()
        if text:
            lines.append(
                {
                    "text": text,
                    "confidence": float(confidence),
                    "box": item[0],
                }
            )

    return sorted(lines, key=lambda line: _box_sort_key(line["box"]))


def _ingredient_lines(lines):
    """Keep text from the ingredient heading onward when it is detected."""
    heading_pattern = re.compile(r"\bingredient(?:s|\s+list)?\b", re.IGNORECASE)
    for index, line in enumerate(lines):
        match = heading_pattern.search(line["text"])
        if match:
            first_line = dict(line)
            first_line["text"] = line["text"][match.end() :].lstrip(" :.-")
            return ([first_line] if first_line["text"] else []) + lines[index + 1 :]

    return lines


def _ocr_quality(lines):
    text = " ".join(line["text"] for line in lines)
    words = len(re.findall(r"\b[A-Za-z]{3,}\b", text))
    punctuation = text.count(",") + text.count(";")
    confidence = sum(line["confidence"] for line in lines) / max(len(lines), 1)
    return words * 5 + punctuation * 2 + confidence * 35


def _prepare_ocr_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    longest_side = max(width, height)
    if longest_side < 1600:
        scale = min(2, 1600 / longest_side)
        image = image.resize(
            (round(width * scale), round(height * scale)), Image.Resampling.LANCZOS
        )
    return image


def extract_text_from_image(image):
    """Extract ingredients with PaddleOCR and return text plus review metadata."""
    image = _prepare_ocr_image(image)
    try:
        primary_lines = _run_paddle_ocr(image)
    except Exception as paddle_error:
        if pytesseract is not None:
            fallback_text = extract_text_with_tesseract(image)
            return {
                "text": fallback_text,
                "engine": "Tesseract fallback",
                "rotation": "0°",
                "mean_confidence": None,
                "low_confidence_lines": [],
                "review_required": True,
                "warning": f"PaddleOCR was unavailable: {paddle_error}",
            }
        raise

    candidates = [("0°", primary_lines)]

    # PaddleOCR's document and line orientation classifiers handle normal cases.
    # Try the remaining right-angle rotations only when the first pass is weak.
    primary_confidence = (
        sum(line["confidence"] for line in primary_lines) / len(primary_lines)
        if primary_lines
        else 0.0
    )
    primary_text = " ".join(line["text"] for line in primary_lines)
    if len(primary_text) < 30 or primary_confidence < 0.82:
        for angle in (90, 180, 270):
            candidates.append(
                (f"{angle}°", _run_paddle_ocr(image.rotate(angle, expand=True)))
            )

    rotation, lines = max(candidates, key=lambda candidate: _ocr_quality(candidate[1]))
    lines = _ingredient_lines(lines)
    text = clean_ocr_text("\n".join(line["text"] for line in lines))

    if text:
        confidences = [line["confidence"] for line in lines]
        mean_confidence = sum(confidences) / len(confidences)
        low_confidence = [
            line["text"] for line in lines if line["confidence"] < 0.88
        ]
        return {
            "text": text,
            "engine": "PaddleOCR",
            "rotation": rotation,
            "mean_confidence": mean_confidence,
            "low_confidence_lines": low_confidence,
            "review_required": mean_confidence < 0.92 or bool(low_confidence),
            "warning": None,
        }

    if pytesseract is not None:
        fallback_text = extract_text_with_tesseract(image)
        if fallback_text:
            return {
                "text": fallback_text,
                "engine": "Tesseract fallback",
                "rotation": "0°",
                "mean_confidence": None,
                "low_confidence_lines": [],
                "review_required": True,
                "warning": "PaddleOCR found no usable text; Tesseract supplied this draft.",
            }

    return {
        "text": "",
        "engine": "PaddleOCR",
        "rotation": "0°",
        "mean_confidence": None,
        "low_confidence_lines": [],
        "review_required": True,
        "warning": "No readable ingredient text was found.",
    }


# =========================================================
# LOAD DATA
# =========================================================

products = pd.read_csv(BASE / "data" / "cosmetics.csv")


df, ingredient_vectorizer, ingredient_matrix, product_vectorizer, product_matrix = (
    build_similarity_index(products)
)

@st.cache_data
def load_chemical_data():
    return load_chemical_identity(BASE / "data" / "chemical_identity.csv")


chemical_df = load_chemical_data()

# =========================================================
# LOAD SKIN-TYPE ML MODEL
# =========================================================


@st.cache_resource
def load_skin_model():

    return train_skin_type_model(
        BASE / "data" / "cosmetics.csv",
        chemical_df
    )


skin_model = load_skin_model()


# =========================================================
# LOAD STRUCTURE-BASED HAZARD ML MODEL
# =========================================================


@st.cache_resource
def load_hazard_model():
    return train_tox21_model(BASE / "data" / "tox21_cache")


def get_pubchem_smiles(name, cas_rn=""):
    name_norm = str(name).strip().lower()
    cas_norm = str(cas_rn).strip()

    # 1. Check the local chemical identity table first.
    local = lookup_local_structure(
        name,
        cas_rn,
        chemical_df
    )

    if local:
        return local["smiles"]

    # 2. Ingredient is not covered by the local structure table.
    #    PubChem/NCI should still be allowed to check it.
    return lookup_pubchem_smiles(name, cas_rn)


# =========================================================
# LOAD SAFETY REFERENCE + INGREDIENT IDENTITY
# =========================================================


@st.cache_data
def load_safety_data():
    safety = pd.read_csv(BASE / "data" / "ingredient_safety_reference.csv").fillna("")
    identity = load_identity_table(BASE / "data" / "ingredient_identity.csv")
    safety, lookup = build_safety_lookup(safety)
    return safety, identity, lookup


safety_df, identity_df, safety_lookup = load_safety_data()

def get_structure_unavailability_reason(ingredient):
    ingredient_norm = normalize_ingredient(ingredient)

    rows = chemical_df[
        (chemical_df["input_norm"] == ingredient_norm)
        | (
            chemical_df["canonical_name"]
            .astype(str)
            .map(normalize_ingredient)
            == ingredient_norm
        )
    ]

    if rows.empty:
        return "unresolved"

    source = str(
        rows.iloc[0].get("source", "")
    ).strip().lower()

    identity_type = str(
        rows.iloc[0].get("identity_type", "")
    ).strip().lower()

    if (
        "mixture" in source
        or identity_type == "mixture"
    ):
        return "mixture"

    if (
        "polymer" in source
        or identity_type == "polymer"
    ):
        return "polymer"

    if (
        "complex lipid" in source
        or identity_type == "complex lipid"
    ):
        return "complex"

    return "unresolved"


# =========================================================
# TABS
# =========================================================

tab1, tab2 = st.tabs([" Safety & Skin Scanner", " Potential Dupe Detection"])


# =========================================================
# TAB 1 — SAFETY + SKIN TYPE
# =========================================================

with tab1:
    with st.container(border=True, key="scanner_input"):
        st.markdown(
            """
            <div class="scanner-header">
                <div class="scanner-eyebrow">01 · Add your product</div>
                <h2>Scan a label or enter ingredients</h2>
                <div class="scanner-intro">
                    Choose the quickest way to share the ingredient list for analysis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # =====================================================
        # LABEL SCANNER + EDITABLE INGREDIENT TEXT
        # =====================================================

        if "ingredient_input" not in st.session_state:
            st.session_state["ingredient_input"] = st.session_state.get("ocr_text", "")

        image_column, separator_column, ingredient_column = st.columns(
            [1, 0.22, 1],
            gap="medium",
        )

        with image_column:
            st.markdown(
                """
                <div class="scanner-step">Scan product label</div>
                <div class="scanner-card-title">Upload the ingredient list</div>
                <div class="scanner-card-copy">
                    Use a clear, well-lit image of the ingredients section on the package.
                </div>
                <div class="scanner-supported">Supported: PNG, JPG, JPEG</div>
                """,
                unsafe_allow_html=True,
            )

            uploaded_image = st.file_uploader(
                "Upload product-label image",
                type=["png", "jpg", "jpeg"],
                help=(
                    "Take a clear photo of the ingredients " "section on the cosmetic product."
                ),
            )

            if uploaded_image:

                image = Image.open(uploaded_image)

                st.image(
                    image,
                    caption="Uploaded product label",
                    width=360,
                )

                if st.button(
                    "Extract Ingredients",
                    type="secondary",
                    use_container_width=True,
                ):

                    with st.spinner("Reading ingredient label..."):

                        try:

                            ocr_result = extract_text_from_image(image)
                            extracted_text = ocr_result["text"]

                            if extracted_text.strip():

                                st.session_state["ocr_text"] = extracted_text
                                st.session_state["ingredient_input"] = extracted_text
                                confidence = ocr_result["mean_confidence"]
                                confidence_text = (
                                    f"{confidence:.0%} mean recognition confidence"
                                    if confidence is not None
                                    else "confidence is unavailable for the fallback"
                                )
                                st.caption(
                                    f"{ocr_result['engine']} · orientation {ocr_result['rotation']} · "
                                    f"{confidence_text}"
                                )

                                if ocr_result["warning"]:
                                    st.warning(ocr_result["warning"])

                                if ocr_result["review_required"]:
                                    st.warning(
                                        "Review recommended: check the editable ingredient list "
                                        "against the image before analysis."
                                    )
                                    low_confidence = ocr_result["low_confidence_lines"]
                                    if low_confidence:
                                        st.caption(
                                            "Lower-confidence lines: "
                                            + " · ".join(low_confidence[:3])
                                        )
                                else:
                                    st.success(
                                        "Ingredient text extracted with high confidence. "
                                        "You can still edit it before analysis."
                                    )

                            else:

                                st.warning(
                                    "No readable text was detected. "
                                    "Please upload a clearer image."
                                )

                        except Exception as e:

                            st.error("OCR could not be performed.")

                            st.code(str(e))

        with separator_column:
            st.markdown(
                '<div class="scanner-or">OR</div>',
                unsafe_allow_html=True,
            )

        with ingredient_column:
            st.markdown(
                """
                <div class="scanner-step">Ingredient list</div>
                <div class="scanner-card-title">Review or enter ingredients</div>
                <div class="scanner-card-copy">
                    Match the extracted text against the label, then edit anything that needs correction.
                </div>
                """,
                unsafe_allow_html=True,
            )

            text = st.text_area(
                "Ingredient list",
                placeholder=("Water, Glycerin, Niacinamide, " "Salicylic Acid, Fragrance..."),
                height=290,
                key="ingredient_input",
            )

        # =====================================================
        # SKIN TYPE
        # =====================================================

        st.markdown('<div class="scanner-step">Your Skin Type</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="skin-type-copy">Choose the skin type you want the suitability estimate for.</div>',
            unsafe_allow_html=True,
        )
        skin_type = st.selectbox(
            "Your skin type", ["Dry", "Normal", "Oily", "Sensitive", "Combination"]
        )

        # =====================================================
        # ANALYZE PRODUCT
        # =====================================================

        st.markdown(
            '<div class="scanner-analyze-copy">Ready when you are. We will analyze the ingredient list you provided.</div>',
            unsafe_allow_html=True,
        )
        analyze_clicked = st.button(
            "Analyze Product",
            type="primary",
            use_container_width=True,
        )

    if analyze_clicked:
        st.session_state["analysis_active"] = True

    if st.session_state.get("analysis_active", False):

        if not text.strip():

            st.warning(
                "Please paste an ingredient list " "or scan a product label first."
            )

        else:

            # =================================================
            # CLEAN INPUT
            # =================================================

            cleaned_text = clean_ocr_text(text)

            # =================================================
            # SPLIT INGREDIENTS
            # =================================================

            ingredients = split_ingredients(cleaned_text)

            # =================================================
            # NORMALIZE INPUT INGREDIENTS
            # =================================================

            normalized_ingredients = set(
                normalize_ingredient(ingredient) for ingredient in ingredients
            )

            # =================================================
            # RESOLVE INGREDIENT IDENTITIES + SAFETY MATCHES
            # =================================================

            resolved_matches = []
            unresolved = []
            ambiguous = []

            for original in ingredients:
                result = resolve_ingredient(
                    original, identity_df, safety_df, safety_lookup, chemical_df
                )

                if result and result["status"] == "resolved":
                    canonical = result["canonical_name"]
                    canonical_norm = normalize_ingredient(canonical)

                    matched = safety_df[safety_df["ingredient_norm"] == canonical_norm]

                    for _, row in matched.iterrows():
                        resolved_matches.append(
                            {
                                "Ingredient": original.strip(),
                                "Potential Concern": row["concern_category"],
                                "CAS RN": row["cas_rn"],
                                "Authoritative List": row["authoritative_list"],
                                "When to Report": row["when_to_report"],
                            }
                        )

                elif result and result["status"] == "ambiguous":
                    ambiguous.append(original.strip())
                else:
                    unresolved.append(original.strip())

            matches = pd.DataFrame(resolved_matches).drop_duplicates()

            unique_ingredients = list(
                dict.fromkeys([i.strip() for i in ingredients if i.strip()])
            )

            # -------------------------------------------------
            # Advanced chemical screening: calculation layer
            # -------------------------------------------------
            hazard_rows = []
            unresolved_structure = []
            unresolved_structure_reasons = {}
            structure_resolved_names = set()
            identity_resolved_names = set()
            chemical_identity_resolved_names = set()
            hazard_model = None
            hazard_auc_mean = None
            hazard_error = False

            try:
                with st.spinner("Preparing advanced chemical screening..."):
                    hazard_model = load_hazard_model()
                    for ingredient in unique_ingredients:
                        resolved = resolve_ingredient(
                            ingredient, identity_df, safety_df, safety_lookup, chemical_df
                        )
                        canonical_name, _ = split_concentration(ingredient)
                        cas_rn = ""

                        if resolved:
                            resolution_status = resolved.get("status")

                            if resolution_status in {"resolved", "known_non_discrete"}:
                                chemical_identity_resolved_names.add(ingredient)

                            if resolution_status == "known_non_discrete":
                                unresolved_structure.append(ingredient)
                                unresolved_structure_reasons[ingredient] = (
                                    resolved.get("identity_type", "non_discrete")
                                )
                                continue
                            
                            if resolved.get("match_method") == "known local chemical identity without single structure":
                                unresolved_structure.append(ingredient)
                                unresolved_structure_reasons[ingredient] = get_structure_unavailability_reason(ingredient)
                                continue

                            canonical_name = (
                                resolved.get("canonical_name") or canonical_name
                            )
                            cas_rn = resolved.get("cas_rn") or ""

                        local = lookup_local_structure(
                            canonical_name, cas_rn, chemical_df
                        )
                        if local:
                            smiles = local["smiles"]
                            structure_source = "Local verified identity bridge"
                            structure_name = local["canonical_name"]

                            # Use the CAS RN from the verified local chemical identity
                            # when the ingredient identity resolver did not already provide it.
                            if not cas_rn:
                                cas_rn = local.get("cas_rn") or ""
                        else:
                            smiles = get_pubchem_smiles(canonical_name, cas_rn)
                            if smiles and not cas_rn:
                                cas_rn = lookup_pubchem_cas(canonical_name)


                            structure_source = (
                                "External exact identity lookup (PubChem/NCI)"
                                if smiles
                                else ""
                            )
                            structure_name = canonical_name

                        if not smiles:
                            unresolved_structure.append(ingredient)
                            unresolved_structure_reasons[ingredient] = (
                                get_structure_unavailability_reason(ingredient)
                            )
                            continue
                        chemical_identity_resolved_names.add(ingredient)

                        predictions_ml = predict_tox21(hazard_model, smiles)
                        if not predictions_ml:
                            unresolved_structure.append(ingredient)
                            unresolved_structure_reasons[ingredient] = (
                                get_structure_unavailability_reason(ingredient)
                            )
                            continue

                        structure_resolved_names.add(ingredient)
                        top_signals = sorted(
                            predictions_ml.items(), key=lambda x: x[1], reverse=True
                        )[:3]
                        hazard_rows.append(
                            {
                                "Ingredient": ingredient,
                                "Chemical identity": structure_name,
                                "CAS RN": cas_rn or "Not resolved",
                                "Top Tox21 signals": "; ".join(
                                    f"{task}: {score}% predicted activity"
                                    for task, score in top_signals
                                ),
                                "Highest predicted activity": f"{top_signals[0][1]}% predicted activity",
                                "Structure source": structure_source,
                            }
                        )

                    auc_values = [
                        m["roc_auc"] for m in hazard_model["metrics"].values()
                    ]
                    if auc_values:
                        hazard_auc_mean = sum(auc_values) / len(auc_values)
                        
            except Exception:
                hazard_error = True

            hazard_df = pd.DataFrame(hazard_rows)

            # -------------------------------------------------
            # Counts and selected skin-type result
            # -------------------------------------------------
            concern_count = (
                len(matches["Ingredient"].drop_duplicates()) if not matches.empty else 0
            )
            total_count = len(unique_ingredients)
            structure_count = len(structure_resolved_names)

            identity_resolved_count = len(chemical_identity_resolved_names)
            unresolved_identity_count = total_count - identity_resolved_count
            predictions = predict_skin_types(
                skin_model,
                cleaned_text
            )
            
            recognized_skin_ingredients, unrecognized_skin_ingredients = (
                            get_skin_type_ingredient_status(
                                skin_model,
                                cleaned_text
                            )
                        )
            selected_score = None
            if predictions:
                selected_score = predictions[skin_type]

            # =================================================
            # 1. PRODUCT RESULT
            # =================================================

            if concern_count:
                result_status = "🟠 Review recommended"
                result_variant = "review"
                result_summary = (
                    f"{concern_count} ingredient(s) have documented concern evidence "
                    "in the current reference set."
                )
            elif unresolved_identity_count > 0:
                result_status = "⚪ Limited evidence"
                result_variant = "limited"
                result_summary = (
                    f"{unresolved_identity_count} ingredient(s) could not be "
                    "confidently identified, so the reference screening is incomplete."
                )
            else:
                result_status = "🟢 No current reference concern found"
                result_variant = "clear"
                result_summary = (
                    "All detected ingredients were confidently identified, and none "
                    "matched a concern in the current reference set."
                )

            st.markdown("### Product Result")
            st.markdown(
                f"""<div class="result-card result-card--{result_variant}">
                    <div class="result-kicker">Evidence summary</div>
                    <div class="result-status">{result_status}</div>
                    <div style="margin:.45rem 0 .7rem 0;">{result_summary}</div>
                    <div class="result-disclaimer">ML screening result — not medical advice or a guarantee of product safety.</div>
                </div>""",
                unsafe_allow_html=True,
            )

            metric_cards = [
                ("Ingredients analyzed", total_count, "Detected in this list"),
                ("Need attention", concern_count, "Reference matches"),
                ("Identified", identity_resolved_count, "Confident identities"),
                ("Chemical ML available", structure_count, "Structure-based screening"),
                (
                    "Skin suitability",
                    f"{selected_score:.1f}%" if selected_score is not None else "—",
                    f"For {skin_type} skin" if selected_score is not None else "Not available",
                ),
            ]
            with st.container(key="product_summary_metrics"):
                metric_columns = st.columns(5)
                for column, (label, value, detail) in zip(metric_columns, metric_cards):
                    with column:
                        st.markdown(
                            f"""<div class="mini-card">
                                <div class="metric-card-label">{label}</div>
                                <div class="result-score" style="font-size:1.65rem;">{value}</div>
                                <div class="metric-card-detail">{detail}</div>
                            </div>""",
                            unsafe_allow_html=True,
                        )

            # =================================================
            # 2. SKIN-TYPE SUITABILITY
            # =================================================
            st.markdown("### Skin-Type Suitability")
            st.markdown(
                '<div class="section-note">The highlighted bar shows the estimate for your selected skin type. Each score is an independent suitability estimate.</div>',
                unsafe_allow_html=True,
            )

            if selected_score is not None:
                skin_type_order = ["Dry", "Normal", "Oily", "Sensitive", "Combination"]
                skin_scores = pd.DataFrame(
                    {
                        "Skin type": list(predictions.keys()),
                        "Suitability score": list(predictions.values()),
                    }
                )
                skin_scores["Selected"] = skin_scores["Skin type"] == skin_type
                skin_scores["Score label"] = skin_scores["Suitability score"].map(
                    lambda score: f"{score:.1f}%"
                )

                skin_bars = (
                    alt.Chart(skin_scores)
                    .mark_bar(cornerRadiusEnd=8, height=24)
                    .encode(
                        y=alt.Y(
                            "Skin type:N",
                            sort=skin_type_order,
                            title=None,
                            axis=alt.Axis(labelFontSize=13, labelFontWeight=600),
                        ),
                        x=alt.X(
                            "Suitability score:Q",
                            scale=alt.Scale(domain=[0, 100]),
                            title="Estimated suitability (%)",
                            axis=alt.Axis(format=".0f", grid=False, titleFontSize=12),
                        ),
                        color=alt.Color(
                            "Selected:N",
                            scale=alt.Scale(
                                domain=[True, False],
                                range=["#2f7f70", "#d9e6e3"],
                            ),
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("Skin type:N", title="Skin type"),
                            alt.Tooltip(
                                "Suitability score:Q",
                                title="Estimated suitability",
                                format=".1f",
                            ),
                        ],
                    )
                )
                score_labels = (
                    alt.Chart(skin_scores)
                    .mark_text(align="left", baseline="middle", dx=7, color="#334155")
                    .encode(
                        y=alt.Y("Skin type:N", sort=skin_type_order, title=None),
                        x=alt.X("Suitability score:Q", scale=alt.Scale(domain=[0, 100])),
                        text=alt.Text("Score label:N"),
                    )
                )
                st.altair_chart(
                    (skin_bars + score_labels).properties(height=210),
                    use_container_width=True,
                )
                st.caption(
                    f"Selected: {skin_type} skin — {selected_score:.1f}% estimated suitability."
                )
            else:
                st.info(
                    "Skin-type suitability is not available because no recognizable cosmetic ingredients were detected."
                )

            with st.expander("Understand this skin estimate"):
                if selected_score is not None:
                    if selected_score >= 70:
                        suitability_message = (
                            "The model estimates relatively higher suitability for your selected skin type."
                        )
                    elif selected_score >= 50:
                        suitability_message = (
                            "The model estimates moderate suitability for your selected skin type."
                        )
                    else:
                        suitability_message = (
                            "The model estimates lower suitability for your selected skin type."
                        )

                    st.markdown(
                        f"""<div class="skin-estimate-summary">
                            <div class="skin-estimate-kicker">Your selected skin type</div>
                            <div class="skin-estimate-title">{skin_type} skin · {selected_score:.1f}%</div>
                            <p class="skin-estimate-copy">{suitability_message} The estimate uses the ingredient names the model recognizes; it is not a medical diagnosis or a finished-product safety score.</p>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                with st.container(key="skin_coverage_summary"):
                    included_column, excluded_column = st.columns(2, gap="medium")
                    with included_column:
                        with st.container(border=True, key="skin_coverage_included"):
                            st.markdown(
                                f"""<div class="coverage-card-kicker">Included in estimate</div>
                                    <div class="coverage-card-title">{len(recognized_skin_ingredients)} recognized ingredient(s)</div>
                                    <p class="coverage-card-copy">These ingredient names were used by the skin-type model.</p>""",
                                unsafe_allow_html=True,
                            )
                            if recognized_skin_ingredients:
                                st.caption("Used by the model")
                                st.write(", ".join(recognized_skin_ingredients))
                            else:
                                st.caption("No ingredients from this list were recognized by the model.")

                    with excluded_column:
                        with st.container(border=True, key="skin_coverage_excluded"):
                            st.markdown(
                                f"""<div class="coverage-card-kicker">Not included</div>
                                    <div class="coverage-card-title">{len(unrecognized_skin_ingredients)} unrecognized ingredient(s)</div>
                                    <p class="coverage-card-copy">These names were not used to generate the skin-type estimate.</p>""",
                                unsafe_allow_html=True,
                            )
                            if unrecognized_skin_ingredients:
                                st.caption("Not used by the model")
                                st.write(", ".join(unrecognized_skin_ingredients))
                            else:
                                st.caption("Every detected ingredient was recognized by the model.")

            with st.expander("View all scores as a table"):
                score_table = (
                    skin_scores[["Skin type", "Suitability score"]]
                    if selected_score is not None
                    else pd.DataFrame(columns=["Skin type", "Suitability score"])
                )
                with st.container(key="skin_scores_table"):
                    st.dataframe(
                        style_ui_table(
                            score_table,
                            highlight_max_column="Suitability score",
                            formatters={"Suitability score": "{:.1f}%"},
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )

            # =================================================
            # 3. INGREDIENT ANALYSIS
            # =================================================

            st.markdown("### 🔬 Ingredient Analysis")
            st.markdown(
                '<div class="section-note">Every detected ingredient is shown. A reference match is an evidence flag; a missing match does not prove an ingredient is universally safe.</div>',
                unsafe_allow_html=True,
            )

            hazard_lookup = {
                row["Ingredient"]: row["Highest predicted activity"]
                for _, row in hazard_df.iterrows()
            } if not hazard_df.empty else {}

            # Use the advanced screening results as a fallback
            # for chemical identity and CAS RN in ingredient cards.
            hazard_identity_lookup = {}

            if not hazard_df.empty:
                for _, row in hazard_df.iterrows():
                    ingredient_key = normalize_ingredient(row["Ingredient"])

                    hazard_identity_lookup[ingredient_key] = {
                        "Chemical identity": row["Chemical identity"],
                        "CAS RN": row["CAS RN"],
                    }

            

            profile_rows = []

            for ingredient in unique_ingredients:
                result = resolve_ingredient(
                    ingredient,
                    identity_df,
                    safety_df,
                    safety_lookup,
                    chemical_df
                )

                canonical = ""
                cas_rn = ""
                concern_text = ""
                resolution_status = "unresolved"

                if result and result.get("status") in {"resolved", "known_non_discrete"}:
                    resolution_status = result.get("status")
                    canonical = result.get("canonical_name") or ingredient
                    cas_rn = result.get("cas_rn") or ""

                    canonical_norm = normalize_ingredient(canonical)

                    matched = safety_df[
                        safety_df["ingredient_norm"] == canonical_norm
                    ]

                    concern_values = [
                        str(x).strip()
                        for x in matched["concern_category"].dropna()
                        if str(x).strip()
                    ]

                    concern_text = "; ".join(
                        sorted(set(concern_values))
                    )

                elif result and result.get("status") == "ambiguous":
                    resolution_status = "ambiguous"
                # Fall back to the chemical identity resolved by advanced screening.
                # Keep any identity already supplied by the ingredient resolver.
                screening_identity = hazard_identity_lookup.get(
                    normalize_ingredient(ingredient),
                    {},
                )

                if not canonical:
                    screening_name = screening_identity.get("Chemical identity", "")
                    if str(screening_name).strip() not in {"", "Not resolved"}:
                        canonical = str(screening_name).strip()

                if not cas_rn:
                    screening_cas = screening_identity.get("CAS RN", "")
                    if str(screening_cas).strip() not in {"", "Not resolved"}:
                        cas_rn = str(screening_cas).strip()

                evidence = {}

                # Chemical structure availability is separate from
                # safety-reference identity resolution.
                structure_available = (
                    ingredient in structure_resolved_names
                )

                if concern_text:
                    status_label = "🟠 Review"
                    evidence_label = concern_text

                elif resolution_status == "resolved":
                    status_label = "🟢 No current concern found"
                    evidence_label = "No current reference match"
                
                elif resolution_status == "known_non_discrete":
                    status_label = "🔵 Known non-discrete ingredient"
                    evidence_label = (
                        "Ingredient identity recognized, but it does not represent "
                        "one single discrete chemical structure for chemical ML."
                    )

                elif structure_available:
                    status_label = "⚪ Limited safety evidence"
                    evidence_label = (
                        "Chemical structure resolved for ML, "
                        "but no confident safety-reference identity match"
                    )

                else:
                    status_label = "⚪ Limited evidence"
                    evidence_label = (
                        "Identity not confidently resolved"
                    )

                profile_rows.append(
                    {
                        "Ingredient": ingredient,
                        "Result": status_label,
                        "What we found": evidence_label,
                        "Chemical identity": canonical or "Not resolved",
                        "CAS RN": cas_rn or "Not resolved",
                        "Concentration": evidence.get(
                            "concentration",
                            "Not publicly disclosed"
                        ),
                        "Formulation evidence": evidence.get(
                            "evidence",
                            "Not available"
                        ),
                        "Structure ML": hazard_lookup.get(
                            ingredient,
                            "Not available"
                        ),
                    }
                )

            profile_df = pd.DataFrame(profile_rows)

            with st.container(key="ingredient_grid"):
                ingredient_columns = st.columns(2, gap="medium")

                for index, profile in enumerate(profile_rows):
                    with ingredient_columns[index % 2]:
                        status_label = profile["Result"]
                        if status_label.startswith("🟠"):
                            status_variant = "review"
                        elif status_label.startswith("🟢"):
                            status_variant = "clear"
                        elif status_label.startswith("🔵"):
                            status_variant = "non-discrete"
                        else:
                            status_variant = "limited"

                        structure_screening = (
                            "Available — see details"
                            if profile["Structure ML"] != "Not available"
                            else "Not available"
                        )

                        with st.container(border=True, key=f"ingredient_card_{index}"):
                            title_column, status_column = st.columns([2.2, 1], gap="medium")
                            with title_column:
                                st.markdown(f"#### {profile['Ingredient']}")
                            with status_column:
                                st.markdown(
                                    f'<div class="ingredient-status-pill ingredient-status-pill--{status_variant}">{status_label}</div>',
                                    unsafe_allow_html=True,
                                )

                            st.markdown(
                                '<div class="ingredient-evidence-label">What we found</div>',
                                unsafe_allow_html=True,
                            )
                            st.write(profile["What we found"])

                            identity_column, screening_column = st.columns(2, gap="medium")
                            with identity_column:
                                st.markdown(
                                    '<div class="ingredient-quick-fact">Chemical identity</div>',
                                    unsafe_allow_html=True,
                                )
                                st.write(profile["Chemical identity"])
                            with screening_column:
                                st.markdown(
                                    '<div class="ingredient-quick-fact">Chemical screening</div>',
                                    unsafe_allow_html=True,
                                )
                                st.write(structure_screening)

                            with st.expander("View ingredient details"):
                                identity_detail, cas_detail = st.columns(2, gap="medium")
                                with identity_detail:
                                    st.caption("Chemical identity")
                                    st.write(profile["Chemical identity"])
                                with cas_detail:
                                    st.caption("CAS RN")
                                    st.write(profile["CAS RN"])

                                st.caption("Structure-based ML result")
                                st.write(profile["Structure ML"])

            # =================================================
            # 5. ADVANCED CHEMICAL SCREENING
            # =================================================

            st.markdown("### 🧪 Advanced Chemical Screening")
            st.markdown(
                '<div class="section-note">Additional ML screening is available when an ingredient can be confidently mapped to a chemical structure.</div>',
                unsafe_allow_html=True,
            )
            with st.expander("View technical ML results"):
                if not hazard_df.empty:
                    with st.container(key="hazard_results_table"):
                        st.dataframe(
                            style_ui_table(hazard_df),
                            hide_index=True,
                            use_container_width=True,
                        )
                with st.container(border=True, key="chemical_explanation"):
                    if hazard_df.empty:
                        st.markdown(
                            '<div class="ui-info-heading">Structure availability</div>'
                            '<p class="ui-info-copy">No ingredient could currently be resolved to a single chemical structure suitable for the Tox21 model.</p>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<div class="ui-info-heading">How to interpret the screening</div>'
                            '<p class="ui-info-copy">These are predicted assay-activity signals. They are not toxicity percentages, concentration limits, or a finished-product safety score.</p>',
                            unsafe_allow_html=True,
                        )

                    if unresolved_structure:
                        st.markdown(
                            '<div class="ui-info-heading" style="margin-top:0.9rem;">Structure-resolution notes</div>',
                            unsafe_allow_html=True,
                        )
                        mixtures = [
                            name for name in unresolved_structure
                            if unresolved_structure_reasons.get(name) == "mixture"
                        ]

                        polymers = [
                            name for name in unresolved_structure
                            if unresolved_structure_reasons.get(name) == "polymer"
                        ]

                        complex_items = [
                            name for name in unresolved_structure
                            if unresolved_structure_reasons.get(name) == "complex"
                        ]
                        
                        non_discrete_items = [
                            name for name in unresolved_structure
                            if unresolved_structure_reasons.get(name)
                            in {
                                "botanical_extract",
                                "fragrance",
                            }
                        ]

                        unresolved_items = [
                            name for name in unresolved_structure
                            if unresolved_structure_reasons.get(name) == "unresolved"
                        ]

                        if mixtures:
                            st.caption(
                                "🧩 Mixture / variable composition: "
                                + ", ".join(dict.fromkeys(mixtures))
                                + ". No single molecular structure is assigned, so structure-based ML is not scored."
                            )

                        if polymers:
                            st.caption(
                                "🔗 Polymer / variable structure: "
                                + ", ".join(dict.fromkeys(polymers))
                                + ". No single molecular structure is assigned, so structure-based ML is not scored."
                            )

                        if complex_items:
                            st.caption(
                                "🧬 Complex chemical identity: "
                                + ", ".join(dict.fromkeys(complex_items))
                                + ". No single molecular structure is assigned, so structure-based ML is not scored."
                            )
                            
                        if non_discrete_items:
                            st.caption(
                                "🔵 Known non-discrete ingredient: "
                                + ", ".join(dict.fromkeys(non_discrete_items))
                                + ". The ingredient identity is recognized, but no single molecular structure is assigned, so structure-based ML is not scored."
                            )

                        if unresolved_items:
                            st.caption(
                                "❓ Identity not confidently resolved: "
                                + ", ".join(dict.fromkeys(unresolved_items))
                                + ". Structure-based ML is not scored."
                            )
                    if hazard_auc_mean is not None:
                        st.caption(
                            f"Model validation: mean hold-out ROC-AUC across available Tox21 endpoints = {hazard_auc_mean:.3f}."
                        )
                    if hazard_error:
                        st.caption(
                            "Advanced chemical screening could not be completed for this analysis; the other analysis layers remain available."
                        )

            # =================================================
            # 6. ANALYSIS SUMMARY
            # =================================================

            st.markdown("### Analysis Overview")
            summary_df = pd.DataFrame(
                [
                    {"Measure": "Ingredients analyzed", "Result": total_count},
                    {
                        "Measure": "Ingredients needing attention",
                        "Result": concern_count,
                    },
                    {
                        "Measure": "Ingredients confidently identified",
                        "Result": identity_resolved_count,
                    },
                    {
                        "Measure": "Ingredients available for chemical ML",
                        "Result": structure_count,
                    },
                    {
                        "Measure": "Ingredients needing identification",
                        "Result": unresolved_identity_count,
                    },
                ]
            )
            st.markdown(
                '<div class="section-note">A quick count of how the current reference, identity, and structure checks processed this ingredient list.</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="analysis_summary_metrics"):
                summary_columns = st.columns(5)
                for column, summary_metric in zip(
                    summary_columns,
                    summary_df.to_dict(orient="records"),
                ):
                    with column:
                        st.markdown(
                            f"""<div class="mini-card">
                                <div class="metric-card-label">{summary_metric['Measure']}</div>
                                <div class="result-score" style="font-size:1.65rem;">{summary_metric['Result']}</div>
                            </div>""",
                            unsafe_allow_html=True,
                        )

            with st.expander("Interpretation and limitations"):
                with st.container(key="interpretation_content"):
                    if concern_count:
                        st.warning(
                            f"{concern_count} ingredient(s) matched the current reference. This is an evidence flag, not a declaration that the finished product is harmful."
                        )
                    else:
                        st.success(
                            "No ingredient matched the current reference. This does not establish that the product is universally safe."
                        )

                    st.markdown(
                        '<div class="ui-info-heading">Finished-product interpretation</div>'
                        '<p class="ui-info-copy">Final interpretation depends on ingredient identity, formulation evidence, exposure, product type, and individual factors. The results should be considered as screening evidence rather than a definitive assessment of the finished product.</p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        '<div class="ui-info-heading" style="margin-top:0.9rem;">Model limitations</div>'
                        '<p class="ui-info-copy">The skin-type result is generated by a machine-learning model trained on the Kaggle cosmetics dataset. It represents a learned prediction, not medical advice or a clinical determination of product suitability.</p>',
                        unsafe_allow_html=True,
                    )


# =========================================================
# TAB 2 — DUPE DETECTION
# =========================================================

with tab2:

    st.subheader("Potential Dupe Detection")
    st.markdown(
        '<div class="section-note">Find cheaper products from the same category ranked by ingredient similarity.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True, key="dupe_controls"):
        st.markdown(
            '<div class="dupe-card-kicker">Build your comparison</div>',
            unsafe_allow_html=True,
        )
        product_type_column, brand_column, product_column = st.columns(
            3,
            gap="medium",
        )

        product_types = sorted(
            df["Label"].dropna().astype(str).str.strip().unique()
        )

        with product_type_column:
            selected_type = st.selectbox(
                "Product Type",
                product_types,
            )

        filtered_by_type = df[
            df["Label"].astype(str).str.strip().str.lower()
            == selected_type.strip().lower()
        ]

        brands = sorted(
            filtered_by_type["Brand"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
        )

        with brand_column:
            selected_brand = st.selectbox(
                "Brand",
                brands,
            )

        filtered_by_brand = filtered_by_type[
            filtered_by_type["Brand"].astype(str).str.strip().str.lower()
            == selected_brand.strip().lower()
        ]

        with product_column:
            selected = st.selectbox(
                "Select a product",
                filtered_by_brand["Name"].tolist(),
            )

        selected_row = filtered_by_brand[
            filtered_by_brand["Name"] == selected
        ].iloc[0]

        # Optional recommendation filters
        with st.container(key="dupe_filter_toggle"):
            st.markdown(
                '<div class="dupe-card-kicker">Recommendation filters</div>',
                unsafe_allow_html=True,
            )
            use_filters = st.toggle(
                "Enable recommendation filters",
                value=False,
            )

        filter_brand = "Any Brand"
        max_price = None

        if use_filters:
            filter_brands = sorted(
                filtered_by_type["Brand"]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
            )
            filter_brand_column, price_column = st.columns(2, gap="medium")

            with filter_brand_column:
                filter_brand = st.selectbox(
                    "Preferred Brand",
                    ["Any Brand"] + filter_brands
                )

            with price_column:
                max_price = st.number_input(
                    "Maximum Price (USD)",
                    min_value=0.0,
                    value=float(selected_row["Price"]),
                    step=1.0
                )

    with st.container(key="dupe_selected"):
        st.markdown(
            f"""<div class="result-card">
                <div class="result-kicker">Selected product</div>
                <div style="font-size:1.25rem;font-weight:700;">{selected_row['Name']}</div>
                <div class="result-muted">{selected_row['Brand']} · ${selected_row['Price']:.2f}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    if st.button("Find Potential Dupes", type="primary"):
        results = find_potential_dupes(
            selected_row["product_id"],
            df,
            ingredient_matrix,
            product_matrix,
            top_k=5,
            preferred_brand=filter_brand if use_filters else None,
            max_price=max_price if use_filters else None,
        )

        if results.empty:
            st.info("No ingredient-based dupes were found.")

            cheaper_alternatives = df[
                (df["Label"] == selected_row["Label"]) &
                (df["Price"] < selected_row["Price"]) &
                (df["product_id"] != selected_row["product_id"])
            ].copy()

            if not cheaper_alternatives.empty:
                st.subheader("Cheaper Alternatives")
                st.caption(
                    "These products are cheaper and belong to the same category, "
                    "but they are not classified as potential dupes because no "
                    "meaningful ingredient similarity was found."
                )

                cheaper_alternatives = cheaper_alternatives.sort_values(
                    by="Price", ascending=True
                ).head(5)

                with st.container(key="cheaper_alternative_grid"):
                    alternative_columns = st.columns(2, gap="medium")
                    for alternative_index, (_, alt) in enumerate(
                        cheaper_alternatives.iterrows(),
                        start=1,
                    ):
                        savings = selected_row["Price"] - alt["Price"]

                        with alternative_columns[(alternative_index - 1) % 2]:
                            with st.container(
                                border=True,
                                key=f"cheaper_alternative_{alternative_index}",
                            ):
                                st.markdown(f"#### {alt['Name']}")
                                brand_column, type_column = st.columns(2, gap="small")
                                with brand_column:
                                    st.markdown(
                                        '<div class="dupe-metadata-label">Brand</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.write(alt["Brand"])
                                with type_column:
                                    st.markdown(
                                        '<div class="dupe-metadata-label">Product Type</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.write(alt["Label"])
                                price_column, savings_column = st.columns(2, gap="small")
                                with price_column:
                                    st.markdown(
                                        '<div class="dupe-card-kicker">Price · USD</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.markdown(f"**${alt['Price']:.2f}**")
                                with savings_column:
                                    st.markdown(
                                        '<div class="dupe-card-kicker">You save</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.markdown(
                                        f'<div class="dupe-card-savings">${savings:.2f}</div>',
                                        unsafe_allow_html=True,
                                    )
            else:
                st.info("No cheaper alternatives were found in the same category.")
        else:
            st.markdown(
                f"""<div class="dupe-result-summary">
                    <div class="dupe-result-summary-label">Potential Dupes Found</div>
                    <div class="dupe-result-summary-count">{len(results)} products</div>
                </div>""",
                unsafe_allow_html=True,
            )

            with st.container(key="dupe_result_grid"):
                result_columns = st.columns(2, gap="medium")
                for result_index, (_, result) in enumerate(
                    results.iterrows(),
                    start=1,
                ):
                    similarity_score = float(result["ingredient_similarity"])
                    overlap_score = float(result["ingredient_overlap"])

                    with result_columns[(result_index - 1) % 2]:
                        with st.container(
                            border=True,
                            key=f"dupe_result_{result_index}",
                        ):
                            st.markdown(f"#### {result['Name']}")
                            brand_column, type_column = st.columns(2, gap="small")
                            with brand_column:
                                st.markdown(
                                    '<div class="dupe-metadata-label">Brand</div>',
                                    unsafe_allow_html=True,
                                )
                                st.write(result["Brand"])
                            with type_column:
                                st.markdown(
                                    '<div class="dupe-metadata-label">Product Type</div>',
                                    unsafe_allow_html=True,
                                )
                                st.write(result["Label"])

                            price_column, strength_column, savings_column = st.columns(
                                [1, 1, 1],
                                gap="small",
                            )
                            with price_column:
                                st.markdown(
                                    '<div class="dupe-card-kicker">Price · USD</div>',
                                    unsafe_allow_html=True,
                                )
                                st.markdown(f"**${result['Price']:.2f}**")
                            with strength_column:
                                st.markdown(
                                    '<div class="dupe-card-kicker">Match strength</div>',
                                    unsafe_allow_html=True,
                                )
                                st.markdown(f"**{result['match_strength']}**")
                            with savings_column:
                                st.markdown(
                                    '<div class="dupe-card-kicker">You save</div>',
                                    unsafe_allow_html=True,
                                )
                                st.markdown(
                                    f'<div class="dupe-card-savings">${result["savings"]:.2f}</div>',
                                    unsafe_allow_html=True,
                                )
                                st.caption(f"{result['savings_percent']:.1f}%")
                            st.progress(
                                similarity_score,
                                text=f"Ingredient similarity · {similarity_score * 100:.1f}%",
                            )
                            st.caption(
                                f"Ingredient overlap: {overlap_score * 100:.1f}%"
                            )

            show = results[
                [
                    "Brand",
                    "Name",
                    "Label",
                    "Price",
                    "ingredient_similarity",
                    "ingredient_overlap",
                    "match_strength",
                    "savings",
                    "savings_percent",
                ]
            ].copy()

            show["ingredient_similarity"] = (
                show["ingredient_similarity"] * 100
            ).round(1).astype(str) + "%"

            show["ingredient_overlap"] = (
                show["ingredient_overlap"] * 100
            ).round(1).astype(str) + "%"

            show["savings_percent"] = (
                show["savings_percent"]
                .round(1)
                .astype(str)
                + "%"
            )

            show["savings"] = (
                "$" + show["savings"].round(2).astype(str)
            )

            show = show.rename(
                columns={
                    "Name": "Product",
                    "Label": "Product Type",
                    "Price": "Price (USD)",
                    "ingredient_similarity": "Ingredient Similarity",
                    "ingredient_overlap": "Ingredient Overlap",
                    "match_strength": "Match Strength",
                    "savings": "You Save",
                    "savings_percent": "Savings %",
                }
            )

            with st.expander("View detailed comparison table"):
                with st.container(key="dupe_comparison_table"):
                    st.dataframe(
                        style_ui_table(show),
                        hide_index=True,
                        use_container_width=True,
                    )
            with st.container(border=True, key="dupe_explanation"):
                st.markdown(
                    '<div class="ui-info-heading">How to interpret these results</div>'
                    '<p class="ui-info-copy">Potential dupes are products with meaningful ingredient similarity, not confirmed identical formulations. Match Strength is a relative ranking based on the similarity evidence used by this system. Results are limited to lower-priced products within the same product category.</p>',
                    unsafe_allow_html=True,
                )
