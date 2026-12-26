import os
import ipaddress
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from pydantic import BaseModel
from typing import List
from PIL import Image
import pytesseract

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

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #06152f 0%, #0b1b3a 55%, #101b46 100%);
    color: #f1f5ff;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 2rem; }
h1, h2, h3 { color: #38bdf8 !important; font-weight: 800 !important; }
p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: #e2e8f0; }
.stButton > button {
    background: linear-gradient(90deg, #0878ff, #06b6d4);
    color: white; border: 0; border-radius: 12px;
    padding: .65rem 1.1rem; font-weight: 700; min-height: 44px;
}
.stButton > button:hover { border: 1px solid #67e8f9; color: white; }
.stTextInput input, .stTextArea textarea {
    background: #101f40; color: white; border: 1px solid #31558c;
    border-radius: 10px;
}
[data-baseweb="select"] > div {
    background: #101f40; border-color: #31558c; color: white;
}
[data-testid="stFileUploader"] section {
    background: #101f40; border: 1px dashed #3b82f6; border-radius: 12px;
}
div[data-testid="stTabs"] button {
    color: #c9eaff; font-weight: 700;
}
div[data-testid="stAlert"] { border-radius: 12px; }
.result-card {
    background: rgba(16, 31, 64, .88);
    border: 1px solid #244b7a; border-radius: 14px;
    padding: 16px 18px; margin: 10px 0;
}
.safety {
    background: linear-gradient(135deg, #30251a, #211e2c);
    border: 2px solid #fbbf24; border-radius: 14px;
    padding: 14px 20px; margin: 14px 0 22px 0;
}
.safety h3 { color: #fbbf24 !important; margin-top: 0; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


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
        st.error("Gemini API key is not configured. Add GEMINI_API_KEY in Streamlit app Secrets.")
        st.stop()
    return get_gemini_client(key)


def detect_scam(message: str, language: str, client) -> ScamAnalysis:
    supported_languages = ["English", "Telugu", "Hindi"]
    if language not in supported_languages:
        raise ValueError("Choose English, Telugu, or Hindi.")

    prompt = f"""
You are ScamShield AI, an intelligent and careful multilingual scam-detection assistant.
Analyse the supplied content for possible scams, spam and phishing.

Consider prize/lottery, banking, UPI/payment, fake jobs and internships, OTP theft,
fake delivery, impersonation, investment, social media, suspicious links, fraudulent
work-from-home, fake training/placement, suspicious fees, fake certificates and
guaranteed placement claims. Also recognise genuine personal, educational and business
messages.

Assess context, suspicious requests, urgency or threats, requests for sensitive data,
unrealistic promises, impersonation, payment instructions, recruiter identity and
available evidence. Do not invent evidence.

CONTENT TO ANALYSE:
{message}

Classification must be exactly one of: Spam, Not Spam, Uncertain.
Risk level must be exactly one of: Low, Medium, High.
Use Spam only when there is clear evidence of spam/scam activity.
Use Not Spam when there are no meaningful indicators.
Use Uncertain when evidence is insufficient.
A registration fee alone does not prove an internship is fraudulent.
Never claim that a message or link is guaranteed safe.

Write explanation, suspicious indicators and safety recommendations in {language}.
For Telugu use Telugu script; for Hindi use Devanagari script.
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
            import time
            time.sleep(2 ** attempt)


def show_analysis(result: ScamAnalysis):
    c1, c2 = st.columns(2)
    c1.metric("Classification", result.classification)
    c2.metric("Risk Level", result.risk_level)
    st.markdown("#### Explanation")
    st.write(result.explanation)
    st.markdown("#### Suspicious Indicators")
    if result.suspicious_indicators:
        for item in result.suspicious_indicators:
            st.write(f"• {item}")
    else:
        st.write("No specific indicators returned.")
    st.markdown("#### Safety Recommendations")
    if result.safety_recommendations:
        for item in result.safety_recommendations:
            st.write(f"• {item}")
    else:
        st.write("No recommendations returned.")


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
Sender email address: {sender}
Subject: {subject}
Email body: {body}
Examine sender patterns, subject and content, suspicious links, payment requests,
OTP requests, threats and unrealistic promises. Do not assume the sender is authentic
based only on the typed address. Do not claim SPF, DKIM or DMARC checks were performed.
Use Uncertain if evidence is insufficient.
"""
    return detect_scam(info, language, client)


@st.cache_resource
def load_whisper_model(model_name: str):
    import whisper
    return whisper.load_model(model_name)


def render_header():
    left, right = st.columns([1, 5], vertical_alignment="center")
    with left:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.markdown("<div style='font-size:68px;text-align:center'>🛡️</div>", unsafe_allow_html=True)
    with right:
        st.title("ScamShield AI")
        st.subheader("AI-Powered Multilingual Scam Detection")
        st.write("Detect suspicious messages, screenshots, voice recordings, URLs and emails using Generative AI.")


render_header()
st.markdown("---")
language = st.selectbox("🌐 Select Explanation Language", ["English", "Telugu", "Hindi"])

st.markdown("""
<div class="safety">
<h3>⚠️ Safety Notice</h3>
<p>ScamShield AI provides AI-generated assessments, not guaranteed security verification.</p>
<p>⚠️ Never share passwords, OTPs or banking details. &nbsp;&nbsp;
⚠️ Verify messages through official sources. &nbsp;&nbsp;
⚠️ Low risk does not guarantee safety.</p>
</div>
""", unsafe_allow_html=True)

client = get_api_client()

tab_text, tab_image, tab_voice, tab_url, tab_email = st.tabs([
    "💬 Text Analysis", "🖼️ Image Analysis", "🎙️ Voice Analysis",
    "🔗 URL Analysis", "📧 Email Analysis"
])

with tab_text:
    st.markdown("### Analyse suspicious text messages")
    message = st.text_area("Enter Your Message", placeholder="Paste a suspicious message here...", height=150, key="text_message")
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
    image_file = st.file_uploader("Upload Image or Screenshot", type=["png", "jpg", "jpeg", "webp"], key="image_upload")
    if image_file is not None:
        image = Image.open(image_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("🔍 Analyze Image", key="analyze_image"):
            with st.spinner("Extracting text and analysing image..."):
                try:
                    extracted_text = pytesseract.image_to_string(image).strip()
                    st.markdown("#### Extracted Text")
                    st.text(extracted_text or "No readable text available.")
                    if extracted_text:
                        show_analysis(detect_scam(extracted_text, language, client))
                    else:
                        st.info("No text-based scam analysis was performed because no readable text was found.")
                        st.caption("Image appearance alone is not enough to judge trustworthiness.")
                except Exception as exc:
                    st.error(f"Image analysis error: {exc}")

with tab_voice:
    st.markdown("### Analyse voice recordings")
    st.caption("The first audio analysis may take longer while the speech model is downloaded.")
    audio_file = st.file_uploader("Upload Audio Recording", type=["wav", "mp3", "m4a", "ogg", "webm"], key="audio_upload")
    if st.button("🎙️ Analyze Audio", key="analyze_audio"):
        if audio_file is None:
            st.warning("Please upload an audio recording.")
        else:
            language_codes = {"English": "en", "Telugu": "te", "Hindi": "hi"}
            with st.spinner(f"Loading speech model ({WHISPER_MODEL_NAME}) and transcribing audio..."):
                try:
                    model = load_whisper_model(WHISPER_MODEL_NAME)
                    suffix = Path(audio_file.name).suffix or ".wav"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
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
    st.warning("For privacy, this prototype checks URL structure and AI-interprets the text. It does not visit the website or check live threat-intelligence databases.")
    url = st.text_input("Enter Website URL", placeholder="https://example.com", key="url_input")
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
    sender = st.text_input("Sender Email Address", placeholder="example@domain.com")
    subject = st.text_input("Email Subject", placeholder="Enter email subject")
    body = st.text_area("Email Body", placeholder="Paste the email content here...", height=180)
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
    "<p>Built with AI for a Safer Digital World</p><p>Be Alert. Stay Secure.</p></div>",
    unsafe_allow_html=True,
)
