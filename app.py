"""
🎙️ Voice Assistant — Streamlit Web UI
======================================
A beautiful web interface for the Ollama-powered voice assistant
with real-time communication analysis.

Run:  streamlit run app.py
"""

import json
import os
import sys
import queue
import threading
import time
import re
from collections import Counter
import requests
import numpy as np
import sounddevice as sd
import pyttsx3
import streamlit as st
from vosk import Model, KaldiRecognizer

# ─── Configuration ───────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "tinyllama"
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

# ─── Page Config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Voice Assistant + Analysis",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg-primary: #0f0f1a;
    --bg-secondary: #1a1a2e;
    --bg-card: #16213e;
    --accent-blue: #0ea5e9;
    --accent-purple: #8b5cf6;
    --accent-green: #22c55e;
    --accent-red: #ef4444;
    --accent-amber: #f59e0b;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --glass-bg: rgba(255, 255, 255, 0.05);
    --glass-border: rgba(255, 255, 255, 0.1);
}

.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    font-family: 'Inter', sans-serif;
}

/* Header */
.hero-title {
    text-align: center;
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, #0ea5e9, #8b5cf6, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 1rem;
    font-weight: 300;
    margin-bottom: 1.5rem;
}

/* Status badges */
.status-container {
    display: flex;
    justify-content: center;
    gap: 10px;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    backdrop-filter: blur(10px);
    border: 1px solid var(--glass-border);
}

.status-online {
    background: rgba(34, 197, 94, 0.12);
    color: #4ade80;
    border-color: rgba(34, 197, 94, 0.3);
}

.status-offline {
    background: rgba(239, 68, 68, 0.12);
    color: #f87171;
    border-color: rgba(239, 68, 68, 0.3);
}

/* Chat bubbles */
.chat-bubble {
    padding: 12px 16px;
    border-radius: 14px;
    margin-bottom: 10px;
    font-size: 0.9rem;
    line-height: 1.55;
    backdrop-filter: blur(10px);
    animation: fadeIn 0.3s ease-out;
    max-width: 92%;
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}

.user-bubble {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.15), rgba(139, 92, 246, 0.1));
    border: 1px solid rgba(14, 165, 233, 0.2);
    color: #e2e8f0;
    margin-left: auto;
    border-bottom-right-radius: 4px;
}

.ai-bubble {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.12), rgba(236, 72, 153, 0.08));
    border: 1px solid rgba(139, 92, 246, 0.2);
    color: #e2e8f0;
    margin-right: auto;
    border-bottom-left-radius: 4px;
}

.bubble-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
}

.user-label { color: #38bdf8; }
.ai-label { color: #a78bfa; }

/* Waveform visualizer */
.waveform-container {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 3px;
    height: 40px;
    margin: 10px 0;
}

.wave-bar {
    width: 4px;
    border-radius: 2px;
    background: linear-gradient(180deg, #0ea5e9, #8b5cf6);
    animation: wave 1.2s ease-in-out infinite;
}

@keyframes wave {
    0%, 100% { height: 8px; opacity: 0.4; }
    50% { height: 28px; opacity: 1; }
}

/* Glass card */
.glass-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 20px;
    backdrop-filter: blur(12px);
    margin-bottom: 1rem;
}

/* Analysis cards */
.analysis-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 18px;
    backdrop-filter: blur(10px);
    margin-bottom: 14px;
    transition: border-color 0.3s ease;
}

.analysis-card:hover {
    border-color: rgba(139, 92, 246, 0.3);
}

.analysis-card-title {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 10px;
}

/* Metric cards */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
    margin-bottom: 14px;
}

.metric-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    transition: all 0.25s ease;
}

.metric-card:hover {
    border-color: rgba(14, 165, 233, 0.3);
    transform: translateY(-1px);
}

.metric-value {
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #0ea5e9, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.metric-label {
    font-size: 0.72rem;
    color: #64748b;
    margin-top: 3px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Sentiment bars */
.sentiment-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}

.sentiment-label {
    font-size: 0.82rem;
    color: #cbd5e1;
    min-width: 76px;
    font-weight: 500;
}

.sentiment-bar-bg {
    flex: 1;
    height: 8px;
    background: rgba(255, 255, 255, 0.06);
    border-radius: 4px;
    overflow: hidden;
}

.sentiment-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1);
}

.sentiment-pct {
    font-size: 0.78rem;
    color: #94a3b8;
    min-width: 38px;
    text-align: right;
    font-weight: 600;
}

/* Topic tags */
.topic-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

.topic-tag {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 16px;
    font-size: 0.78rem;
    font-weight: 500;
    border: 1px solid rgba(255, 255, 255, 0.1);
    transition: all 0.2s ease;
}

.topic-tag:hover {
    transform: scale(1.05);
}

/* Emotion pill */
.emotion-display {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    background: rgba(255, 255, 255, 0.04);
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.08);
}

.emotion-emoji {
    font-size: 2rem;
}

.emotion-text {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0;
}

.emotion-desc {
    font-size: 0.8rem;
    color: #94a3b8;
}

/* AI insight */
.ai-insight {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.08), rgba(236, 72, 153, 0.05));
    border: 1px solid rgba(139, 92, 246, 0.15);
    border-radius: 12px;
    padding: 16px;
    color: #cbd5e1;
    font-size: 0.88rem;
    line-height: 1.6;
}

/* Streamlit tab overrides */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(255, 255, 255, 0.03);
    border-radius: 12px;
    padding: 4px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background: rgba(139, 92, 246, 0.15) !important;
    color: #e2e8f0 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a, #1a1a2e) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
}

div[data-testid="stVerticalBlock"] > div {
    gap: 0.4rem;
}

.stAlert {
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ───────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = []


# ─── Helper Functions ────────────────────────────────────────────
@st.cache_resource
def load_vosk_model():
    if not os.path.exists(MODEL_DIR):
        return None
    return Model(MODEL_DIR)


def check_ollama():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_tts_engine():
    engine = pyttsx3.init()
    engine.setProperty('rate', 170)
    engine.setProperty('volume', 0.9)
    voices = engine.getProperty('voices')
    for v in voices:
        if "zira" in v.name.lower() or "david" in v.name.lower():
            engine.setProperty('voice', v.id)
            break
    return engine


def record_audio(duration_sec=6):
    model = load_vosk_model()
    if model is None:
        return None, "Vosk model not found"

    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    recognizer.SetWords(True)
    audio_queue = queue.Queue()

    def callback(indata, frames, time_info, status):
        audio_queue.put(bytes(indata))

    full_text_parts = []

    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
            dtype='int16', channels=1, callback=callback
        ):
            silence_count = 0
            max_silence = 12
            has_speech = False
            start_time = time.time()

            while True:
                elapsed = time.time() - start_time
                if elapsed > duration_sec + 5:
                    break
                try:
                    data = audio_queue.get(timeout=0.25)
                except queue.Empty:
                    silence_count += 1
                    if has_speech and silence_count > max_silence:
                        break
                    if elapsed > duration_sec and not has_speech:
                        break
                    continue

                audio_array = np.frombuffer(data, dtype=np.int16)
                energy = np.abs(audio_array).mean()

                if energy > 300:
                    silence_count = 0
                    has_speech = True
                else:
                    silence_count += 1

                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "").strip()
                    if text:
                        full_text_parts.append(text)

                if has_speech and silence_count > max_silence:
                    break

        final = json.loads(recognizer.FinalResult())
        final_text = final.get("text", "").strip()
        if final_text:
            full_text_parts.append(final_text)

        combined = " ".join(full_text_parts).strip()
        return combined if combined else None, None

    except Exception as e:
        return None, str(e)


def ask_ollama(prompt):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 250}
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.ConnectionError:
        return "❌ Could not connect to Ollama."
    except requests.Timeout:
        return "⏱️ Response timed out."
    except Exception as e:
        return f"❌ Error: {e}"


def speak_text(text):
    def _speak():
        try:
            engine = get_tts_engine()
            engine.say(text)
            engine.runAndWait()
        except Exception:
            pass
    threading.Thread(target=_speak, daemon=True).start()


# ─── Communication Analysis Functions ────────────────────────────

STOP_WORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "about", "but", "or",
    "and", "not", "no", "so", "if", "then", "than", "that", "this",
    "what", "which", "who", "when", "where", "how", "all", "each",
    "very", "just", "also", "more", "some", "any", "there", "their",
    "its", "up", "out", "one", "two", "been", "these", "those", "am",
    "much", "many", "well", "back", "now", "here", "still", "too",
    "only", "even", "over", "such", "after", "before", "between",
}


def compute_basic_metrics(messages):
    """Compute word count, message stats, vocabulary richness."""
    user_msgs = [m["content"] for m in messages if m["role"] == "user"]
    ai_msgs = [m["content"] for m in messages if m["role"] == "assistant"]

    user_words = " ".join(user_msgs).split()
    ai_words = " ".join(ai_msgs).split()
    all_user_text = " ".join(user_msgs).lower()

    # Vocabulary richness (unique words / total words)
    unique_user = len(set(w.lower() for w in user_words)) if user_words else 0
    vocab_richness = (unique_user / len(user_words) * 100) if user_words else 0

    # Average words per message
    avg_user_len = len(user_words) / len(user_msgs) if user_msgs else 0
    avg_ai_len = len(ai_words) / len(ai_msgs) if ai_msgs else 0

    # Question detection
    question_count = sum(1 for m in user_msgs if "?" in m)

    return {
        "total_messages": len(messages),
        "user_messages": len(user_msgs),
        "ai_messages": len(ai_msgs),
        "user_word_count": len(user_words),
        "ai_word_count": len(ai_words),
        "avg_user_words": round(avg_user_len, 1),
        "avg_ai_words": round(avg_ai_len, 1),
        "vocab_richness": round(vocab_richness, 1),
        "unique_words": unique_user,
        "questions_asked": question_count,
    }


def extract_top_keywords(messages, top_n=8):
    """Extract most frequent meaningful words from user messages."""
    user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
    words = re.findall(r'[a-z]+', user_text.lower())
    meaningful = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    return Counter(meaningful).most_common(top_n)


def analyze_communication_with_ollama(messages):
    """Use Ollama to perform deep communication analysis."""
    conversation_text = ""
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        conversation_text += f"{role}: {m['content']}\n"

    prompt = f"""Analyze this conversation and respond ONLY with valid JSON, no other text.
The JSON must have exactly these keys:
- "sentiment": object with "positive", "negative", "neutral" as integer percentages summing to 100
- "dominant_emotion": one of "happy", "curious", "frustrated", "neutral", "confused", "excited", "thoughtful"
- "emotion_confidence": integer 1-100
- "communication_style": one of "formal", "casual", "technical", "conversational", "inquisitive"
- "key_topics": array of 3-5 topic strings
- "tone_summary": one sentence describing the overall tone
- "engagement_level": one of "high", "medium", "low"
- "suggestion": one sentence communication improvement tip

Conversation:
{conversation_text}

JSON:"""

    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 300}
        }, timeout=30)
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()

        # Try to extract JSON from the response
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if json_match:
            analysis = json.loads(json_match.group())
            return analysis
        return None
    except Exception:
        return None


EMOTION_MAP = {
    "happy": ("😊", "#22c55e", "Positive and cheerful"),
    "curious": ("🤔", "#0ea5e9", "Inquisitive and exploring"),
    "frustrated": ("😤", "#ef4444", "Showing frustration"),
    "neutral": ("😐", "#94a3b8", "Calm and neutral"),
    "confused": ("😕", "#f59e0b", "Uncertain or seeking clarity"),
    "excited": ("🤩", "#ec4899", "Highly enthusiastic"),
    "thoughtful": ("🧐", "#8b5cf6", "Deep and reflective"),
}

TAG_COLORS = [
    "rgba(14, 165, 233, 0.2)", "rgba(139, 92, 246, 0.2)",
    "rgba(236, 72, 153, 0.2)", "rgba(34, 197, 94, 0.2)",
    "rgba(245, 158, 11, 0.2)", "rgba(99, 102, 241, 0.2)",
    "rgba(244, 63, 94, 0.2)", "rgba(20, 184, 166, 0.2)",
]

TAG_BORDERS = [
    "rgba(14, 165, 233, 0.4)", "rgba(139, 92, 246, 0.4)",
    "rgba(236, 72, 153, 0.4)", "rgba(34, 197, 94, 0.4)",
    "rgba(245, 158, 11, 0.4)", "rgba(99, 102, 241, 0.4)",
    "rgba(244, 63, 94, 0.4)", "rgba(20, 184, 166, 0.4)",
]

TAG_TEXT = [
    "#38bdf8", "#a78bfa", "#f472b6", "#4ade80",
    "#fbbf24", "#818cf8", "#fb7185", "#2dd4bf",
]


# ─── UI Layout ───────────────────────────────────────────────────

# Hero Header
st.markdown('<div class="hero-title">🎙️ Voice Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Speak naturally • Powered by Ollama + Vosk • Real-time Analysis</div>', unsafe_allow_html=True)

# Status Badges
ollama_ok = check_ollama()
model_ok = os.path.exists(MODEL_DIR)

ollama_class = "status-online" if ollama_ok else "status-offline"
ollama_label = "Ollama Online" if ollama_ok else "Ollama Offline"
model_class = "status-online" if model_ok else "status-offline"
model_label = "Vosk Ready" if model_ok else "Vosk Missing"

st.markdown(f"""
<div class="status-container">
    <span class="status-badge {ollama_class}">● {ollama_label}</span>
    <span class="status-badge {model_class}">● {model_label}</span>
    <span class="status-badge status-online">● Model: {OLLAMA_MODEL}</span>
</div>
""", unsafe_allow_html=True)

if not model_ok:
    st.error("⚠️ Vosk model not found. Run `python download_model.py` first!")
    st.stop()
if not ollama_ok:
    st.error("⚠️ Cannot reach Ollama at localhost:11434. Make sure it's running!")
    st.stop()


# ─── Main Tabs ───────────────────────────────────────────────────
tab_chat, tab_analysis = st.tabs(["💬 Chat", "📊 Communication Analysis"])


# ═══════════════════════════════════════════════════════════════
#  TAB 1: CHAT
# ═══════════════════════════════════════════════════════════════
with tab_chat:
    # Chat History
    if st.session_state.messages:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="chat-bubble user-bubble">
                    <div class="bubble-label user-label">🎤 You</div>
                    {msg["content"]}
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-bubble ai-bubble">
                    <div class="bubble-label ai-label">🤖 Assistant</div>
                    {msg["content"]}
                </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Controls
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        record_btn = st.button(
            "🎤 Start Listening", key="record_btn",
            use_container_width=True, type="primary"
        )
        text_input = st.text_input(
            "Or type your message:", key="text_input",
            placeholder="Type here and press Enter...",
            label_visibility="collapsed"
        )


# ═══════════════════════════════════════════════════════════════
#  TAB 2: COMMUNICATION ANALYSIS
# ═══════════════════════════════════════════════════════════════
with tab_analysis:
    if len(st.session_state.messages) < 2:
        st.markdown("""
        <div class="glass-card" style="text-align: center; padding: 60px 30px;">
            <div style="font-size: 3rem; margin-bottom: 16px;">📊</div>
            <div style="font-size: 1.15rem; color: #e2e8f0; font-weight: 600; margin-bottom: 8px;">
                No conversation data yet
            </div>
            <div style="color: #64748b; font-size: 0.9rem;">
                Start chatting in the <b>Chat</b> tab to see real-time communication analysis.<br>
                Analysis includes sentiment, emotion, key topics, vocabulary metrics, and AI insights.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Compute metrics
        metrics = compute_basic_metrics(st.session_state.messages)
        keywords = extract_top_keywords(st.session_state.messages)

        # Run AI analysis button
        analyze_btn = st.button("🔍 Run Deep AI Analysis", type="primary", use_container_width=True)

        if analyze_btn:
            with st.spinner("🧠 Analyzing communication patterns..."):
                ai_analysis = analyze_communication_with_ollama(st.session_state.messages)
                if ai_analysis:
                    st.session_state.analysis_results = ai_analysis

        ai_data = st.session_state.analysis_results if st.session_state.analysis_results else None

        # ── Row 1: Quick Metrics ──
        st.markdown("""
        <div class="analysis-card">
            <div class="analysis-card-title">📈 Conversation Metrics</div>
        </div>
        """, unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['total_messages']}</div>
                <div class="metric-label">Total Messages</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['user_word_count']}</div>
                <div class="metric-label">Your Words</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['vocab_richness']}%</div>
                <div class="metric-label">Vocab Richness</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['questions_asked']}</div>
                <div class="metric-label">Questions Asked</div>
            </div>""", unsafe_allow_html=True)

        # ── Row 2: Two columns — Sentiment & Emotion ──
        col_left, col_right = st.columns(2)

        with col_left:
            # Sentiment Analysis
            if ai_data and "sentiment" in ai_data:
                sent = ai_data["sentiment"]
                pos = sent.get("positive", 33)
                neg = sent.get("negative", 33)
                neu = sent.get("neutral", 34)
            else:
                pos, neg, neu = 33, 33, 34

            st.markdown(f"""
            <div class="analysis-card">
                <div class="analysis-card-title">🎭 Sentiment Analysis</div>
                <div class="sentiment-row">
                    <span class="sentiment-label">Positive</span>
                    <div class="sentiment-bar-bg">
                        <div class="sentiment-bar-fill" style="width: {pos}%; background: linear-gradient(90deg, #22c55e, #4ade80);"></div>
                    </div>
                    <span class="sentiment-pct">{pos}%</span>
                </div>
                <div class="sentiment-row">
                    <span class="sentiment-label">Neutral</span>
                    <div class="sentiment-bar-bg">
                        <div class="sentiment-bar-fill" style="width: {neu}%; background: linear-gradient(90deg, #64748b, #94a3b8);"></div>
                    </div>
                    <span class="sentiment-pct">{neu}%</span>
                </div>
                <div class="sentiment-row">
                    <span class="sentiment-label">Negative</span>
                    <div class="sentiment-bar-bg">
                        <div class="sentiment-bar-fill" style="width: {neg}%; background: linear-gradient(90deg, #ef4444, #f87171);"></div>
                    </div>
                    <span class="sentiment-pct">{neg}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_right:
            # Emotion Detection
            emotion_key = ai_data.get("dominant_emotion", "neutral") if ai_data else "neutral"
            emotion_conf = ai_data.get("emotion_confidence", 0) if ai_data else 0
            emoji, color, desc = EMOTION_MAP.get(emotion_key, EMOTION_MAP["neutral"])

            style_label = ai_data.get("communication_style", "—") if ai_data else "—"
            engagement = ai_data.get("engagement_level", "—") if ai_data else "—"

            engagement_colors = {"high": "#22c55e", "medium": "#f59e0b", "low": "#ef4444"}
            eng_color = engagement_colors.get(engagement, "#94a3b8")

            st.markdown(f"""
            <div class="analysis-card">
                <div class="analysis-card-title">😊 Emotion & Style</div>
                <div class="emotion-display" style="margin-bottom: 12px;">
                    <span class="emotion-emoji">{emoji}</span>
                    <div>
                        <div class="emotion-text">{emotion_key.capitalize()}</div>
                        <div class="emotion-desc">{desc} • {emotion_conf}% confidence</div>
                    </div>
                </div>
                <div style="display: flex; gap: 8px;">
                    <div style="flex:1; background: rgba(255,255,255,0.04); border-radius: 8px; padding: 8px 12px; text-align: center;">
                        <div style="font-size: 0.68rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em;">Style</div>
                        <div style="font-size: 0.9rem; color: #e2e8f0; font-weight: 600; margin-top: 2px;">{style_label.capitalize()}</div>
                    </div>
                    <div style="flex:1; background: rgba(255,255,255,0.04); border-radius: 8px; padding: 8px 12px; text-align: center;">
                        <div style="font-size: 0.68rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em;">Engagement</div>
                        <div style="font-size: 0.9rem; color: {eng_color}; font-weight: 600; margin-top: 2px;">{engagement.capitalize()}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Row 3: Key Topics & Keywords ──
        col_topics, col_words = st.columns(2)

        with col_topics:
            topics = ai_data.get("key_topics", []) if ai_data else []
            tags_html = ""
            for i, topic in enumerate(topics):
                ci = i % len(TAG_COLORS)
                tags_html += f'<span class="topic-tag" style="background: {TAG_COLORS[ci]}; border-color: {TAG_BORDERS[ci]}; color: {TAG_TEXT[ci]};">{topic}</span>'

            if not tags_html:
                tags_html = '<span style="color: #64748b; font-size: 0.85rem;">Click "Run Deep AI Analysis" to reveal topics</span>'

            st.markdown(f"""
            <div class="analysis-card">
                <div class="analysis-card-title">🏷️ Key Topics</div>
                <div class="topic-tags">{tags_html}</div>
            </div>
            """, unsafe_allow_html=True)

        with col_words:
            kw_html = ""
            if keywords:
                for i, (word, count) in enumerate(keywords):
                    ci = i % len(TAG_COLORS)
                    kw_html += f'<span class="topic-tag" style="background: {TAG_COLORS[ci]}; border-color: {TAG_BORDERS[ci]}; color: {TAG_TEXT[ci]};">{word} <span style="opacity:0.6;">({count})</span></span>'
            else:
                kw_html = '<span style="color: #64748b; font-size: 0.85rem;">Not enough data yet</span>'

            st.markdown(f"""
            <div class="analysis-card">
                <div class="analysis-card-title">🔤 Frequent Words</div>
                <div class="topic-tags">{kw_html}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Row 4: AI Insight ──
        tone_summary = ai_data.get("tone_summary", "") if ai_data else ""
        suggestion = ai_data.get("suggestion", "") if ai_data else ""

        if tone_summary or suggestion:
            st.markdown(f"""
            <div class="analysis-card">
                <div class="analysis-card-title">🧠 AI Communication Insight</div>
                <div class="ai-insight">
                    {"<b>Tone:</b> " + tone_summary + "<br><br>" if tone_summary else ""}
                    {"<b>💡 Tip:</b> " + suggestion if suggestion else ""}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Row 5: Detailed stats ──
        with st.expander("📋 Detailed Statistics"):
            det1, det2 = st.columns(2)
            with det1:
                st.markdown(f"""
                | Metric | Value |
                |--------|-------|
                | Your messages | {metrics['user_messages']} |
                | AI messages | {metrics['ai_messages']} |
                | Avg words/message (you) | {metrics['avg_user_words']} |
                | Avg words/message (AI) | {metrics['avg_ai_words']} |
                """)
            with det2:
                st.markdown(f"""
                | Metric | Value |
                |--------|-------|
                | Total words (you) | {metrics['user_word_count']} |
                | Total words (AI) | {metrics['ai_word_count']} |
                | Unique words (you) | {metrics['unique_words']} |
                | Vocabulary richness | {metrics['vocab_richness']}% |
                """)


# ─── Sidebar Settings ───────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("---")

    listen_duration = st.slider(
        "🎤 Listen duration (sec)",
        min_value=3, max_value=15, value=6, step=1
    )

    enable_tts = st.toggle("🔊 Speak responses", value=True)

    st.markdown("---")

    if st.button("🗑️ Clear Chat & Analysis", use_container_width=True):
        st.session_state.messages = []
        st.session_state.analysis_results = []
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="color: #64748b; font-size: 0.78rem; line-height: 1.5;">
        <b>How to use:</b><br>
        1. Click <b>Start Listening</b> or type<br>
        2. Chat with the AI assistant<br>
        3. Switch to <b>Analysis</b> tab<br>
        4. Click <b>Run Deep AI Analysis</b><br><br>
        <b>Analysis features:</b><br>
        • Sentiment (positive/negative/neutral)<br>
        • Emotion detection<br>
        • Communication style<br>
        • Key topics & keywords<br>
        • Vocabulary metrics<br>
        • AI-powered insights
    </div>
    """, unsafe_allow_html=True)


# ─── Process Input ───────────────────────────────────────────────
user_text = None

if record_btn:
    with tab_chat:
        with st.spinner("🎤 Listening... Speak now!"):
            waveform_html = '<div class="waveform-container">'
            for i in range(20):
                waveform_html += f'<div class="wave-bar" style="animation-delay: {i * 0.08}s;"></div>'
            waveform_html += '</div>'

            wave_placeholder = st.empty()
            wave_placeholder.markdown(waveform_html, unsafe_allow_html=True)

            recognized, error = record_audio(duration_sec=listen_duration)
            wave_placeholder.empty()

            if error:
                st.error(f"⚠️ Recording error: {error}")
            elif recognized:
                user_text = recognized
            else:
                st.warning("🤔 Didn't catch that. Try speaking louder.")

if text_input and not record_btn:
    user_text = text_input

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})

    with st.spinner("🤖 Thinking..."):
        response = ask_ollama(user_text)

    st.session_state.messages.append({"role": "assistant", "content": response})

    if enable_tts and response:
        speak_text(response)

    # Clear old analysis so user knows to re-run
    st.session_state.analysis_results = []

    st.rerun()
