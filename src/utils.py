"""
UI custom CSS styling, helper functions, and summary download utilities for PlantCare AI.
Includes top-navigation bar styling, glassmorphism, glowing accents, and modern typography.
"""

import streamlit as st
import datetime
from typing import Dict, Any, List


CUSTOM_CSS = """
<style>
/* PlantCare AI - Modern Emerald & Dark Glassmorphism Design System */
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

h1, h2, h3, h4, h5, h6, .brand-title {
    font-family: 'Outfit', sans-serif;
    color: #ffffff !important;
}

/* Global Body Styling & High Contrast Base Text */
.stApp {
    background: radial-gradient(circle at 50% -20%, #0d1b2a 0%, #080d1a 60%, #04070e 100%) !important;
    color: #f8fafc !important;
}

/* Ensure all standard paragraphs, spans, markdown text, and list items are bright & readable */
.stApp p, .stApp span, .stApp label, .stApp li, .stApp div, .stApp small {
    color: #e2e8f0;
}

.stMarkdown p, .stMarkdown li, .stMarkdown span {
    color: #f1f5f9 !important;
    font-size: 0.98rem;
    line-height: 1.6;
}

/* Top Header Navbar Container */
.top-navbar-container {
    background: rgba(15, 23, 42, 0.75);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 1.2rem 1.6rem 0.8rem 1.6rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.6);
}

.brand-header-flex {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.5rem;
    flex-wrap: wrap;
    gap: 1rem;
}

.brand-logo-text {
    font-family: 'Outfit', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff 0%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
    margin: 0;
}

.brand-tagline-text {
    font-size: 0.9rem;
    color: #cbd5e1 !important;
    margin-top: 0.1rem;
}

.status-pill-ready {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #34d399 !important;
    padding: 6px 16px;
    border-radius: 30px;
    font-size: 0.82rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.status-pill-unavail {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.4);
    color: #f87171 !important;
    padding: 6px 16px;
    border-radius: 30px;
    font-size: 0.82rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

/* CLEAN MODERN STREAMLIT TAB BUTTONS (st.tabs) STYLING */
div[data-baseweb="tab-list"] {
    background: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 16px !important;
    padding: 6px 10px !important;
    gap: 8px !important;
    box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.5) !important;
    margin-bottom: 1.5rem !important;
}

button[data-baseweb="tab"] {
    height: auto !important;
    padding: 10px 22px !important;
    border-radius: 12px !important;
    background-color: transparent !important;
    border: 1px solid transparent !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
}

button[data-baseweb="tab"] p,
button[data-baseweb="tab"] div,
button[data-baseweb="tab"] span {
    font-family: 'Outfit', 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    color: #cbd5e1 !important;
    transition: color 0.25s ease !important;
}

button[data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    border-color: rgba(255, 255, 255, 0.12) !important;
}

button[data-baseweb="tab"]:hover p,
button[data-baseweb="tab"]:hover div,
button[data-baseweb="tab"]:hover span {
    color: #ffffff !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #10b981 0%, #047857 100%) !important;
    border: 1px solid rgba(52, 211, 153, 0.4) !important;
    box-shadow: 0 4px 18px rgba(16, 185, 129, 0.4) !important;
}

button[data-baseweb="tab"][aria-selected="true"] p,
button[data-baseweb="tab"][aria-selected="true"] div,
button[data-baseweb="tab"][aria-selected="true"] span {
    color: #ffffff !important;
    font-weight: 700 !important;
}

div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* Fallback Radio Buttons (styled as clean tab pills if used) */
div[role="radiogroup"] {
    background: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 14px !important;
    padding: 6px !important;
    gap: 6px !important;
    width: 100% !important;
}

div[role="radiogroup"] label {
    background: transparent !important;
    border-radius: 10px !important;
    padding: 10px 18px !important;
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    transition: all 0.25s ease !important;
    border: 1px solid transparent !important;
    cursor: pointer !important;
}

div[role="radiogroup"] label:hover {
    color: #ffffff !important;
    background: rgba(255, 255, 255, 0.08) !important;
}

div[role="radiogroup"] label[data-checked="true"] {
    background: linear-gradient(135deg, #10b981 0%, #047857 100%) !important;
    color: #ffffff !important;
    border-color: rgba(52, 211, 153, 0.4) !important;
    box-shadow: 0 4px 15px rgba(16, 185, 129, 0.35) !important;
}

div[role="radiogroup"] label div[data-testid="stRadioButtonCustomIcon"] {
    display: none !important;
}

/* HIGH CONTRAST FORM CONTROLS & WIDGETS */

/* Widget Labels */
label, [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span {
    color: #f1f5f9 !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}

/* Selectbox & Dropdown Popovers */
div[data-baseweb="select"] > div {
    background-color: #0f172a !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
}

div[data-baseweb="select"] span, div[data-baseweb="select"] input {
    color: #f8fafc !important;
}

/* Dropdown Menu Popover Options */
div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
    background-color: #0f172a !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-radius: 12px !important;
    box-shadow: 0 15px 30px rgba(0,0,0,0.6) !important;
}

ul[role="listbox"] li, li[role="option"] {
    background-color: #0f172a !important;
    color: #f8fafc !important;
}

ul[role="listbox"] li:hover, li[role="option"]:hover, li[aria-selected="true"] {
    background-color: rgba(16, 185, 129, 0.25) !important;
    color: #ffffff !important;
}

/* Text Input & File Uploader Inputs */
div[data-baseweb="input"] input {
    background-color: #0f172a !important;
    color: #f8fafc !important;
    border-radius: 8px !important;
}

/* File Uploader Container */
[data-testid="stFileUploader"] {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px dashed rgba(52, 211, 153, 0.4) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
}

[data-testid="stFileUploader"] p, [data-testid="stFileUploader"] span, [data-testid="stFileUploader"] small {
    color: #cbd5e1 !important;
}

/* HIGH CONTRAST DATAFRAMES & TABLES */
[data-testid="stTable"], [data-testid="stDataFrame"], table {
    background: rgba(15, 23, 42, 0.8) !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #f8fafc !important;
}

table th {
    background-color: rgba(8, 15, 29, 0.95) !important;
    color: #34d399 !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    border-bottom: 2px solid rgba(16, 185, 129, 0.3) !important;
}

table td {
    color: #f8fafc !important;
    font-size: 0.9rem !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08) !important;
}

/* HIGH CONTRAST EXPANDERS */
[data-testid="stExpander"] {
    background: rgba(15, 23, 42, 0.7) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 14px !important;
}

[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span {
    color: #f8fafc !important;
    font-weight: 600 !important;
}

[data-testid="stExpander"] summary svg {
    fill: #34d399 !important;
    color: #34d399 !important;
}

/* HIGH CONTRAST METRIC CARDS */
[data-testid="stMetric"] {
    background: rgba(15, 23, 42, 0.75) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-top: 3px solid #10b981 !important;
    border-radius: 14px !important;
    padding: 1rem !important;
}

[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    font-size: 0.8rem !important;
}

[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
    color: #ffffff !important;
    font-weight: 800 !important;
}

/* HIGH CONTRAST ALERT NOTIFICATIONS */
div[data-testid="stAlert"] {
    border-radius: 12px !important;
    padding: 1rem 1.2rem !important;
}

div[data-testid="stAlert"] p, div[data-testid="stAlert"] span, div[data-testid="stAlert"] div {
    color: #f8fafc !important;
    font-weight: 500 !important;
}

/* Custom Hero Section Card */
.hero-card {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(15, 23, 42, 0.85) 60%, rgba(6, 78, 59, 0.2) 100%);
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: 20px;
    padding: 2.5rem 2.2rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 40px -10px rgba(0, 0, 0, 0.5);
}

.hero-card::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(16, 185, 129, 0.25) 0%, transparent 70%);
    pointer-events: none;
}

.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff !important;
    margin-bottom: 0.4rem;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 1.2rem;
    color: #34d399 !important;
    font-weight: 600;
    margin-bottom: 1rem;
}

.hero-desc {
    color: #e2e8f0 !important;
    font-size: 1.02rem;
    line-height: 1.65;
    max-width: 820px;
}

/* Modern Card Containers */
.plant-card {
    background: rgba(21, 32, 51, 0.7);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
}

.plant-card:hover {
    border-color: rgba(16, 185, 129, 0.5);
    transform: translateY(-3px);
    box-shadow: 0 15px 35px -5px rgba(16, 185, 129, 0.15);
}

.plant-card p {
    color: #cbd5e1 !important;
}

/* Glassmorphic Metric Box */
.metric-box {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-top: 3px solid #10b981;
    border-radius: 16px;
    padding: 1.4rem 1rem;
    text-align: center;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
    transition: transform 0.2s ease;
}

.metric-box:hover {
    transform: translateY(-2px);
}

.metric-val {
    font-family: 'Outfit', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff 0%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.metric-lbl {
    font-size: 0.82rem;
    color: #cbd5e1 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
}

/* Custom Upload Zone */
.upload-card-box {
    background: rgba(15, 23, 42, 0.6);
    border: 2px dashed rgba(16, 185, 129, 0.4);
    border-radius: 18px;
    padding: 2rem 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}

.upload-card-box:hover {
    border-color: #10b981;
    background: rgba(16, 185, 129, 0.05);
}

/* Confidence Badges */
.badge-high {
    background: rgba(16, 185, 129, 0.18);
    color: #34d399 !important;
    border: 1px solid rgba(16, 185, 129, 0.5);
    padding: 5px 14px;
    border-radius: 30px;
    font-weight: 600;
    font-size: 0.85rem;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.badge-moderate {
    background: rgba(245, 158, 11, 0.18);
    color: #fbbf24 !important;
    border: 1px solid rgba(245, 158, 11, 0.5);
    padding: 5px 14px;
    border-radius: 30px;
    font-weight: 600;
    font-size: 0.85rem;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

.badge-low {
    background: rgba(239, 68, 68, 0.18);
    color: #f87171 !important;
    border: 1px solid rgba(239, 68, 68, 0.5);
    padding: 5px 14px;
    border-radius: 30px;
    font-weight: 600;
    font-size: 0.85rem;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}

/* Modern Styled Buttons */
div.stButton > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-family: 'Outfit', sans-serif !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.25s ease !important;
    color: #ffffff !important;
}

button[kind="primary"] {
    background: linear-gradient(135deg, #10b981 0%, #047857 100%) !important;
    border: 1px solid rgba(52, 211, 153, 0.3) !important;
    box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3) !important;
    color: #ffffff !important;
}

button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(16, 185, 129, 0.45) !important;
}

/* Hide Sidebar by default or make it subtle */
section[data-testid="stSidebar"] {
    background-color: #080d1a !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}

section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] div {
    color: #e2e8f0 !important;
}

/* Hide Streamlit default branding footer & menu */
footer {visibility: hidden;}
#MainMenu {visibility: hidden;}

</style>
"""


def inject_custom_css():
    """Inject custom modern SaaS styling into Streamlit app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def format_analysis_summary(
    predicted_class: str,
    confidence: float,
    disease_info: Dict[str, Any],
    top_predictions: List[Dict[str, Any]],
    image_meta: Dict[str, Any]
) -> str:
    """
    Generates a readable text summary report suitable for file download.
    """
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report = f"""====================================================
🌿 PLANTCARE AI — PLANT DISEASE ANALYSIS REPORT
====================================================
Generated At: {now_str}

1. EXECUTIVE DIAGNOSIS
----------------------------------------------------
Predicted Condition: {disease_info.get('display_name', predicted_class)}
Internal Label:      {predicted_class}
Confidence Score:    {confidence * 100:.2f}%
Category:            {disease_info.get('category', 'N/A')}
Severity Level:      {disease_info.get('severity', 'N/A')}

2. TOP 3 PROBABILITY BREAKDOWN
----------------------------------------------------
"""
    for idx, item in enumerate(top_predictions[:3], 1):
        report += f"  {idx}. {item['class_name'].replace('_', ' '):<28} {item['probability']*100:.2f}%\n"

    report += f"""
3. CONDITION OVERVIEW
----------------------------------------------------
{disease_info.get('overview', '')}

4. COMMON VISUAL INDICATORS
----------------------------------------------------
"""
    for item in disease_info.get('visual_indicators', []):
        report += f"  • {item}\n"

    report += f"""
5. GENERAL CARE RECOMMENDATIONS
----------------------------------------------------
"""
    for item in disease_info.get('general_care', []):
        report += f"  • {item}\n"

    report += f"""
6. ORGANIC PREVENTION ADVICE
----------------------------------------------------
"""
    for item in disease_info.get('prevention', []):
        report += f"  • {item}\n"

    report += f"""
7. IMAGE TECHNICAL METADATA
----------------------------------------------------
Original Resolution: {image_meta.get('original_size', 'N/A')}
Input Resolution:    {image_meta.get('resized_size', 'N/A')}
Feature Dimension:   {image_meta.get('input_features', 3072)} features

----------------------------------------------------
DISCLAIMER:
This prediction is generated by a fundamental Multi-Layer Perceptron (MLP)
neural network model for demonstration and preliminary visual scanning.
It should not replace formal agricultural laboratory or field diagnosis.
====================================================
"""
    return report
