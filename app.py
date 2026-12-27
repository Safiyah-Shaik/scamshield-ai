import os
import html
import ipaddress
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse
from typing import List

import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from pydantic import BaseModel
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import pytesseract


# -------------------------------------------------------------------
# App configuration
# -------------------------------------------------------------------
APP_DIR = Path(__file__).parent
LOGO_PATH = APP_DIR / "assets" / "scamshield_logo.png"
MODEL_NAME = "gemini-3.5-flash-lite"
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "tiny")

st.set_page_config(
    page_title="ScamShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# -------------------------------------------------------------------
# Styling
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --navy: #06152f;
        --panel: #101f40;
        --panel-light: #14294f;
        --cyan: #06b6d4;
        --blue: #0878ff;
        --white: #f1f5ff;
        --muted: #cbd5e1;
    }

    .stApp {
        background: linear-gradient(135deg, #06152f 0%, #0b1b3a 55%, #101b46 100%);
        color: var(--white);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1250px;
        padding-top: 1.6rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3, h4 {
        color: #38bdf8 !important;
        font-weight: 800 !important;
    }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #e2e8f0;
    }

    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1.05rem;
        line-height: 1.6;
    }

    .safety {
        background: linear-gradient(135deg, #30251a, #211e2c);
        border: 2px solid #fbbf24;
        border-radius: 14px;
        padding: 14px 20px;
        margin: 12px 0 18px 0;
    }
    .safety h3 {
        color: #fbbf24 !important;
        margin: 0 0 8px 0;
        font-size: 1.2rem !important;
    }
    .safety p {
        color: #fff7df !important;
        margin: 5px 0;
    }

    /* Inputs and dropdowns */
    .stTextInput input, .stTextArea textarea {
        background: #101f40 !important;
        color: #ffffff !important;
        border: 1px solid #31558c !important;
        border-radius: 10px !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border: 1px solid #22d3ee !important;
        box-shadow: 0 0 0 2px rgba(34, 211, 238, .18) !important;
        outline: none !important;
    }
    /* Explanation language label and dropdown */
    [data-testid="stSelectbox"] [data-testid="stWidgetLabel"],
    [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSelectbox"] label,
    .stSelectbox label {
        color: #67e8f9 !important;
        font-size: 1.25rem !important;
        font-weight: 800 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSelectbox"] [role="combobox"] {
        background: #101f40 !important;
        border: 0 !important;
        border-radius: 10px !important;
        color: #ffffff !important;
        outline: 0 !important;
        box-shadow: none !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [role="combobox"] > div {
        background: #101f40 !important;
        border: 1px solid #31558c !important;
        border-radius: 10px !important;
        color: #ffffff !important;
        box-shadow: none !important;
        outline: 0 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within > div,
    [data-testid="stSelectbox"] [role="combobox"]:focus-within > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
        border: 2px solid #67e8f9 !important;
        box-shadow: 0 0 0 2px rgba(103, 232, 249, .16) !important;
        outline: 0 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"]::before,
    [data-testid="stSelectbox"] [data-baseweb="select"]::after,
    [data-testid="stSelectbox"] [role="combobox"]::before,
    [data-testid="stSelectbox"] [role="combobox"]::after {
        border-color: #31558c !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    [data-testid="stSelectbox"] [role="combobox"] * {
        outline: 0 !important;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"] *:focus,
    [data-testid="stSelectbox"] [role="combobox"] *:focus {
        outline: 0 !important;
        box-shadow: none !important;
    }
    [data-baseweb="select"] * { color: #ffffff !important; }

    [data-testid="stFileUploader"] section {
        background: #101f40;
        border: 1px dashed #38bdf8;
        border-radius: 12px;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #67e8f9;
    }

    
/* =========================================================
   SCAMSHIELD AI - ROUNDED BUTTON-STYLE ANALYSIS TABS
   ========================================================= */

[data-testid="stTabs"] {
    width: 100%;
}

/* Horizontal row and spacing */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    justify-content: flex-start !important;
    align-items: center !important;
    gap: 16px !important;
    padding: 8px 2px 14px 2px !important;
    border: none !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    scrollbar-width: thin;
    scrollbar-color: #22d3ee #101f40;
}

/* Remove Streamlit's default underline */
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important;
}

/* Each tab becomes a proper rounded button */
[data-testid="stTabs"] button[data-baseweb="tab"],
[data-testid="stTabs"] button[role="tab"] {
    flex: 0 0 auto !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;

    min-height: 58px !important;
    padding: 14px 22px !important;

    background: linear-gradient(110deg, #0878ff, #06b6d4) !important;
    color: #ffffff !important;

    border: 1px solid #168fca !important;
    border-radius: 13px !important;
    border-bottom: 1px solid #168fca !important;

    font-size: 17px !important;
    font-weight: 800 !important;
    white-space: nowrap !important;

    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.20) !important;
    transition: all 0.2s ease !important;
}

/* Ensure tab labels and icons remain visible */
[data-testid="stTabs"] button[data-baseweb="tab"] *,
[data-testid="stTabs"] button[role="tab"] * {
    color: #ffffff !important;
    font-weight: 800 !important;
}

/* Hover effect */
[data-testid="stTabs"] button[data-baseweb="tab"]:hover,
[data-testid="stTabs"] button[role="tab"]:hover {
    background: linear-gradient(110deg, #0868df, #059bb8) !important;
    border: 1px solid #67e8f9 !important;
    filter: brightness(1.10);
}

/* Selected tab */
[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: linear-gradient(110deg, #0878ff, #06b6d4) !important;
    color: #ffffff !important;
    border: 2px solid #67e8f9 !important;
    border-bottom: 2px solid #67e8f9 !important;
    box-shadow: 0 0 12px rgba(34, 211, 238, 0.30) !important;
}

/* Prevent default tab focus styling from changing the appearance */
[data-testid="stTabs"] button[data-baseweb="tab"]:focus,
[data-testid="stTabs"] button[data-baseweb="tab"]:focus-visible {
    outline: none !important;
}

/* Mobile: keep one horizontal row with scrolling */
@media (max-width: 700px) {
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 12px !important;
    }

    [data-testid="stTabs"] button[data-baseweb="tab"],
    [data-testid="stTabs"] button[role="tab"] {
        min-height: 50px !important;
        padding: 11px 14px !important;
        font-size: 15px !important;
    }
}


    /* Hide Streamlit's default active-tab indicator */
    [data-testid="stTabs"] [data-baseweb="tab-highlight"],
    [data-testid="stTabs"] [data-baseweb="tab-border"],
    [data-testid="stTabs"] [data-baseweb="tab-list"]::after {
        display: none !important;
        height: 0 !important;
        opacity: 0 !important;
        border: 0 !important;
        background: transparent !important;
    }

    [data-testid="stTabs"] button[role="tab"] {
        display: inline-flex !important;
        flex: 0 0 auto !important;
        align-items: center !important;
        justify-content: center !important;
        white-space: nowrap !important;
        color: #ffffff !important;
        background: linear-gradient(90deg, #0878ff, #06b6d4) !important;
        border: 1px solid #168fca !important;
        border-bottom: 1px solid #168fca !important;
        border-radius: 12px !important;
        font-size: 1.18rem !important;
        font-weight: 800 !important;
        padding: 14px 20px !important;
        min-height: 56px !important;
        margin: 0 !important;
        outline: none !important;
        box-shadow: none !important;
        text-decoration: none !important;
        transition: filter .2s ease, border-color .2s ease, box-shadow .2s ease;
    }
    [data-testid="stTabs"] button[role="tab"]:hover {
        color: #ffffff !important;
        background: linear-gradient(90deg, #0868df, #059bb8) !important;
        border-color: #67e8f9 !important;
        filter: brightness(1.08);
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #ffffff !important;
        background: linear-gradient(90deg, #0878ff, #06b6d4) !important;
        border: 2px solid #67e8f9 !important;
        border-bottom: 2px solid #67e8f9 !important;
        box-shadow: 0 0 0 2px rgba(34, 211, 238, .16) !important;
    }
    [data-testid="stTabs"] button[role="tab"]:focus,
    [data-testid="stTabs"] button[role="tab"]:focus-visible {
        outline: none !important;
        box-shadow: none !important;
    }
    [data-testid="stTabs"] button[role="tab"]::after,
    [data-testid="stTabs"] button[role="tab"]::before {
        display: none !important;
        content: none !important;
    }

    .stButton > button {
        background: linear-gradient(90deg, #0878ff, #06b6d4);
        color: white !important;
        border: 0;
        border-radius: 12px;
        padding: .7rem 1.2rem;
        font-size: 1rem;
        font-weight: 750;
        min-height: 46px;
    }
    .stButton > button:hover {
        border: 1px solid #67e8f9;
        color: white !important;
        filter: brightness(1.08);
    }

    .result-card {
        background: rgba(16, 31, 64, .94);
        border: 1px solid #31558c;
        border-radius: 14px;
        padding: 18px 20px;
        margin: 12px 0;
        min-height: 112px;
    }
    .result-label {
        color: #bae6fd;
        font-size: .98rem;
        font-weight: 750;
        margin-bottom: 10px;
        letter-spacing: .02em;
    }
    .result-value {
        color: #ffffff;
        font-size: 1.65rem;
        line-height: 1.25;
        font-weight: 850;
    }
    .result-value.spam { color: #fca5a5; }
    .result-value.not-spam { color: #86efac; }
    .result-value.uncertain { color: #fde68a; }
    .result-value.low { color: #86efac; }
    .result-value.medium { color: #fde68a; }
    .result-value.high { color: #fca5a5; }

    .section-heading {
        color: #67e8f9;
        font-size: 1.12rem;
        font-weight: 800;
        margin: 18px 0 7px 0;
    }
    div[data-testid="stAlert"] { border-radius: 12px; }
    footer { visibility: hidden; }

    @media (max-width: 700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        [data-testid="stTabs"] [role="tab"] {
            font-size: 1rem !important;
            padding: 10px 12px !important;
            min-height: 48px !important;
        }
        .result-value { font-size: 1.35rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# Data model and Gemini client
# -------------------------------------------------------------------
class ScamAnalysis(BaseModel):
    classification: str
    risk_level: str
    explanation: str
    suspicious_indicators: List[str]
    safety_recommendations: List[str]


@st.cache_resource
def get_gemini_client(api_key: str):
    return genai.Client(api_key=api_key)


def get_api_client():
    key = None
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = os.getenv("GEMINI_API_KEY")

    if not key:
        st.error(
            "Gemini API key is not configured. "
            "Add GEMINI_API_KEY in Streamlit app Secrets."
        )
        st.stop()

    return get_gemini_client(key)


def detect_scam(message: str, language: str, client) -> ScamAnalysis:
    supported_languages = ["English", "Telugu", "Hindi"]
    if language not in supported_languages:
        raise ValueError("Choose English, Telugu, or Hindi.")

    prompt = f"""
You are ScamShield AI, a careful multilingual scam-detection assistant.
Understand and analyse the supplied content even when it is written in
English, Telugu, Hindi, or a mixture of these languages. The input language
may be different from the selected explanation language.

Analyse the original meaning and context. Do not reject or misclassify content
merely because it is not written in English. Do not translate names, URLs,
email addresses, account identifiers, or other exact evidence unnecessarily.

Consider prize/lottery, banking, UPI/payment, fake jobs and internships,
OTP theft, fake delivery, impersonation, investment, social media,
suspicious links, fraudulent work-from-home, fake training/placement,
suspicious fees, fake certificates and guaranteed placement claims.
Also recognise genuine personal, educational and business messages.

Assess context, suspicious requests, urgency or threats, requests for
sensitive data, unrealistic promises, impersonation, payment instructions,
recruiter identity and available evidence. Do not invent evidence.

CONTENT TO ANALYSE:
{message}

Classification must be exactly one of: Spam, Not Spam, Uncertain.
Risk level must be exactly one of: Low, Medium, High.
Use Spam only when there is clear evidence of spam/scam activity.
Use Not Spam when there are no meaningful indicators.
Use Uncertain when evidence is insufficient.
A registration fee alone does not prove an internship is fraudulent.
Never claim that a message, sender, email, or link is guaranteed safe.

Write explanation, suspicious indicators and safety recommendations in
{language}. For Telugu use Telugu script; for Hindi use Devanagari script.
Keep classification and risk level in English.
"""
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ScamAnalysis,
                ),
            )
            return ScamAnalysis.model_validate_json(response.text)
        except ServerError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


# -------------------------------------------------------------------
# Result display
# -------------------------------------------------------------------
def show_analysis(result: ScamAnalysis):
    classification = result.classification.strip()
    risk = result.risk_level.strip()

    classification_class = {
        "Spam": "spam",
        "Not Spam": "not-spam",
        "Uncertain": "uncertain",
    }.get(classification, "uncertain")

    risk_class = {
        "Low": "low",
        "Medium": "medium",
        "High": "high",
    }.get(risk, "uncertain")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">CLASSIFICATION</div>
                <div class="result-value {classification_class}">
                    {html.escape(classification)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">RISK LEVEL</div>
                <div class="result-value {risk_class}">
                    {html.escape(risk)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-heading">Explanation</div>', unsafe_allow_html=True)
    st.write(result.explanation)

    st.markdown(
        '<div class="section-heading">Suspicious Indicators</div>',
        unsafe_allow_html=True,
    )
    if result.suspicious_indicators:
        for item in result.suspicious_indicators:
            st.write(f"• {item}")
    else:
        st.write("No specific indicators returned.")

    st.markdown(
        '<div class="section-heading">Safety Recommendations</div>',
        unsafe_allow_html=True,
    )
    if result.safety_recommendations:
        for item in result.safety_recommendations:
            st.write(f"• {item}")
    else:
        st.write("No recommendations returned.")


# -------------------------------------------------------------------
# URL and email analysis
# -------------------------------------------------------------------
def analyze_url(url: str, language: str, client):
    if not url or not url.strip():
        raise ValueError("Please enter a URL.")

    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    domain = parsed.hostname
    if not domain:
        raise ValueError("Invalid URL. Please enter a valid web address.")

    indicators = []
    if parsed.scheme == "http":
        indicators.append("URL does not use HTTPS.")

    try:
        ipaddress.ip_address(domain)
        indicators.append("URL uses an IP address instead of a domain name.")
    except ValueError:
        pass

    if "@" in parsed.netloc:
        indicators.append("URL contains an @ symbol.")

    shorteners = ["bit.ly", "tinyurl.com", "t.co", "shorturl.at", "is.gd"]
    if domain.lower() in shorteners:
        indicators.append("URL uses a shortened link.")

    info = f"""
Analyse this URL for possible scams and phishing.
URL: {url}
Extracted domain: {domain}
Preliminary indicators: {indicators if indicators else "No basic suspicious patterns detected."}
Do not visit or open the URL. Do not assume HTTPS proves safety.
Use Uncertain if evidence is insufficient.
"""
    return url, domain, detect_scam(info, language, client)


def analyze_email(sender: str, subject: str, body: str, language: str, client):
    if not sender.strip():
        raise ValueError("Please enter the sender email address.")
    if not subject.strip():
        raise ValueError("Please enter the email subject.")
    if not body.strip():
        raise ValueError("Please enter the email body.")

    info = f"""
Analyse this email for possible scams, phishing and fraudulent activity.
The sender address, subject and body may be in English, Telugu, Hindi,
or a mixture of languages. Understand the original meaning; do not require
the email to be in English.

Sender email address: {sender}
Subject: {subject}
Email body: {body}

Examine sender patterns, subject and content, suspicious links, payment
requests, OTP requests, threats, impersonation and unrealistic promises.
Do not assume the sender is authentic based only on the typed address.
Do not claim SPF, DKIM or DMARC checks were performed.
Use Uncertain if evidence is insufficient.
"""
    return detect_scam(info, language, client)


# -------------------------------------------------------------------
# Image OCR helpers
# -------------------------------------------------------------------
def prepare_ocr_images(image: Image.Image):
    """Create a few readable variants for OCR without changing the source."""
    rgb = image.convert("RGB")
    width, height = rgb.size

    # Upscale small screenshots to help OCR read small Telugu/English text.
    scale = 2 if max(width, height) < 2200 else 1
    if scale > 1:
        rgb = rgb.resize((width * scale, height * scale), Image.Resampling.LANCZOS)

    gray = ImageOps.grayscale(rgb)
    gray = ImageOps.autocontrast(gray)
    sharpened = gray.filter(ImageFilter.SHARPEN)
    enhanced = ImageEnhance.Contrast(sharpened).enhance(1.35)

    return [rgb, gray, enhanced]


def extract_multilingual_text(image: Image.Image) -> str:
    """Try multilingual Tesseract OCR with alternate page segmentation modes."""
    variants = prepare_ocr_images(image)
    candidates = []

    # eng/tel/hin data are installed through packages.txt.
    for variant in variants:
        for psm in (6, 11):
            text = pytesseract.image_to_string(
                variant,
                lang="eng+tel+hin",
                config=f"--oem 1 --psm {psm}",
            ).strip()
            if text:
                candidates.append(text)

    if not candidates:
        return ""

    # Prefer the OCR result containing the most non-whitespace characters.
    return max(candidates, key=lambda value: len("".join(value.split())))


# -------------------------------------------------------------------
# Voice model
# -------------------------------------------------------------------
@st.cache_resource
def load_whisper_model(model_name: str):
    import whisper
    return whisper.load_model(model_name)


# -------------------------------------------------------------------
# Header
# -------------------------------------------------------------------
def render_header():
    left, right = st.columns([1.15, 5], vertical_alignment="center")
    with left:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.markdown(
                "<div style='font-size:68px;text-align:center'>🛡️</div>",
                unsafe_allow_html=True,
            )
    with right:
        st.title("ScamShield AI")
        st.subheader("AI-Powered Multilingual Scam Detection")
        st.markdown(
            '<div class="hero-subtitle">Detect suspicious messages, screenshots, '
            'voice recordings, URLs and emails using Generative AI.</div>',
            unsafe_allow_html=True,
        )


# -------------------------------------------------------------------
# Main interface
# -------------------------------------------------------------------
render_header()
st.markdown("---")

# Safety notice intentionally appears before the language selector.
st.markdown(
    """
    <div class="safety">
        <h3>⚠️ Safety Notice</h3>
        <p>ScamShield AI provides AI-generated assessments, not guaranteed security verification.</p>
        <p>⚠️ Never share passwords, OTPs or banking details.
        &nbsp;&nbsp; ⚠️ Verify messages through official sources.
        &nbsp;&nbsp; ⚠️ Low risk does not guarantee safety.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

language = st.selectbox(
    "🌐 Select Explanation Language",
    ["English", "Telugu", "Hindi"],
)

client = get_api_client()

tab_text, tab_image, tab_voice, tab_url, tab_email = st.tabs(
    [
        "💬 Text Analysis",
        "🖼️ Image Analysis",
        "🎙️ Voice Analysis",
        "🔗 URL Analysis",
        "📧 Email Analysis",
    ]
)


with tab_text:
    st.markdown("### Analyse suspicious text messages")
    message = st.text_area(
        "Enter Your Message",
        placeholder="Paste a suspicious message here...",
        height=160,
        key="text_message",
    )
    if st.button("🔍 Analyze Message", key="analyze_text"):
        if not message.strip():
            st.warning("Please enter a message.")
        else:
            with st.spinner("Analysing message..."):
                try:
                    show_analysis(detect_scam(message, language, client))
                except Exception as exc:
                    st.error(f"Text analysis error: {exc}")


with tab_image:
    st.markdown("### Analyse screenshots and images")
    st.caption(
        "Supports screenshots containing English, Telugu, Hindi or mixed-language text. "
        "OCR accuracy can vary with image quality and font style."
    )
    image_file = st.file_uploader(
        "Upload Image or Screenshot",
        type=["png", "jpg", "jpeg", "webp"],
        key="image_upload",
    )
    if image_file is not None:
        image = Image.open(image_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("🔍 Analyze Image", key="analyze_image"):
            with st.spinner("Reading English, Telugu and Hindi text, then analysing..."):
                try:
                    extracted_text = extract_multilingual_text(image)
                    st.markdown("#### Extracted Text")
                    st.text(extracted_text or "No readable text available.")

                    if extracted_text:
                        show_analysis(detect_scam(extracted_text, language, client))
                    else:
                        st.info(
                            "No readable text was extracted, so text-based scam analysis "
                            "could not be performed."
                        )
                        st.caption(
                            "Image appearance alone is not enough to judge trustworthiness. "
                            "Try a clearer screenshot if text was expected."
                        )
                except Exception as exc:
                    st.error(f"Image analysis error: {exc}")


with tab_voice:
    st.markdown("### Analyse voice recordings")
    st.caption(
        "The first audio analysis may take longer while the speech model is downloaded."
    )
    audio_file = st.file_uploader(
        "Upload Audio Recording",
        type=["wav", "mp3", "m4a", "ogg", "webm"],
        key="audio_upload",
    )
    if st.button("🎙️ Analyze Audio", key="analyze_audio"):
        if audio_file is None:
            st.warning("Please upload an audio recording.")
        else:
            language_codes = {"English": "en", "Telugu": "te", "Hindi": "hi"}
            with st.spinner(
                f"Loading speech model ({WHISPER_MODEL_NAME}) and transcribing audio..."
            ):
                try:
                    model = load_whisper_model(WHISPER_MODEL_NAME)
                    suffix = Path(audio_file.name).suffix or ".wav"

                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=suffix
                    ) as temp_audio:
                        temp_audio.write(audio_file.getvalue())
                        temp_path = temp_audio.name

                    try:
                        transcript_result = model.transcribe(
                            temp_path,
                            language=language_codes[language],
                            task="transcribe",
                            temperature=0,
                            condition_on_previous_text=False,
                            fp16=False,
                        )
                        transcript = transcript_result["text"].strip()
                    finally:
                        Path(temp_path).unlink(missing_ok=True)

                    st.markdown("#### Transcribed Text")
                    st.write(transcript or "Could not understand the audio.")
                    if transcript:
                        show_analysis(detect_scam(transcript, language, client))
                except Exception as exc:
                    st.error(f"Audio analysis error: {exc}")


with tab_url:
    st.markdown("### Check suspicious website links")
    st.warning(
        "For privacy, this prototype checks URL structure and AI-interprets the text. "
        "It does not visit the website or check live threat-intelligence databases."
    )
    url = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com",
        key="url_input",
    )
    if st.button("🔗 Analyze URL", key="analyze_url"):
        with st.spinner("Analysing URL structure..."):
            try:
                checked_url, domain, result = analyze_url(url, language, client)
                st.caption(f"URL: {checked_url}  |  Domain: {domain}")
                show_analysis(result)
            except Exception as exc:
                st.error(f"URL analysis error: {exc}")


with tab_email:
    st.markdown("### Check suspicious emails")
    st.caption(
        "Email sender, subject and body can be entered in English, Telugu, Hindi "
        "or a mixture of languages."
    )
    sender = st.text_input(
        "Sender Email Address",
        placeholder="example@domain.com",
        key="email_sender",
    )
    subject = st.text_input(
        "Email Subject",
        placeholder="Enter the email subject",
        key="email_subject",
    )
    body = st.text_area(
        "Email Body",
        placeholder="Paste the email content here...",
        height=190,
        key="email_body",
    )
    if st.button("📧 Analyze Email", key="analyze_email"):
        with st.spinner("Analysing email..."):
            try:
                show_analysis(analyze_email(sender, subject, body, language, client))
            except Exception as exc:
                st.error(f"Email analysis error: {exc}")


st.markdown("---")
st.markdown(
    "<div style='text-align:center;padding:12px;color:#a5e8ff'>"
    "<h3>🛡️ ScamShield AI</h3>"
    "<p>Built with AI for a Safer Digital World</p>"
    "<p>Be Alert. Stay Secure.</p></div>",
    unsafe_allow_html=True,
)
