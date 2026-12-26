# 🛡️ ScamShield AI

AI-powered multilingual scam detection prototype built with Streamlit and Google Gemini.

## Features

- Text message analysis
- Screenshot/image OCR and text analysis
- Voice transcription and analysis (Whisper)
- URL structure analysis (does not visit the URL)
- Email sender, subject and body analysis
- English, Telugu and Hindi explanations

## Important limitations

ScamShield AI provides AI-generated assessments, not guaranteed security verification.
A low-risk result does not prove that content is safe. URL analysis does not query live
threat-intelligence databases or open the submitted website. Email sender addresses are
not authenticated through SPF, DKIM or DMARC checks.

## Run locally

1. Install Python 3.10–3.12 (recommended for compatibility with the dependencies).
2. Install Tesseract OCR and FFmpeg on your computer.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set your Gemini API key as an environment variable named `GEMINI_API_KEY`.
5. Start the app:

   ```bash
   streamlit run app.py
   ```

The speech model defaults to Whisper `tiny` to reduce hosting memory use. You can change
it by setting `WHISPER_MODEL` to another supported Whisper model, but larger models need
more memory and may be slow or unavailable on free hosting.

## Streamlit Community Cloud

- Set the main file path to `app.py`.
- In App settings → Secrets, add:

  ```toml
  GEMINI_API_KEY = "your-key-here"
  ```

- Never commit API keys or secrets to GitHub.

The app also needs the operating-system packages listed in `packages.txt`.
