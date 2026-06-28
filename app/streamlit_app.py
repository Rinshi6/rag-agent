import base64
import queue
import threading
import sys
import io
import wave
import time
from pathlib import Path
import sounddevice as sd
import streamlit as st
from streamlit.components.v1 import html as components_html
import requests

# --- 1. SETUP PAGE CONFIG FIRST ---
st.set_page_config(page_title="Voice RAG Agent", layout="wide", page_icon="🎤")

API_BASE = "http://127.0.0.1:8000"
SAMPLE_RATE = 16000  # Standard rate for Whisper/STT systems
BLOCK_SIZE = 1600
CHANNELS = 1

# --- 2. INITIALIZE ALL STATE VARIATIONS ---
def init_state() -> None:
    defaults = {
        "recording": False,
        "audio_chunks": [],
        "draft_message": "What is this project about?",
        "reply_audio": None,
        "reply_audio_format": "mp3",
        "auto_play_reply": False,
        "chat_history": [],
        "session_id": "",
        "saved_sessions": [],
        "stop_event": None,
        "thread": None,
        "status": ""
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

# --- 3. CORE PROCESSING HELPER FUNCTIONS ---
def call_backend(path: str, payload: dict | None = None, timeout: int = 60):
    try:
        if payload is None:
            response = requests.get(f"{API_BASE}{path}", timeout=timeout)
        else:
            response = requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"Backend unavailable: {exc}")
        return None

def transcribe_audio(audio_bytes: bytes) -> str:
    # Wrap standard raw mic frames into a structured WAV container
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(2)  # 16-bit PCM (2 bytes)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(audio_bytes)
    
    encoded = base64.b64encode(wav_io.getvalue()).decode("utf-8")
    payload = {"audio_base64": encoded, "format": "wav"}
    data = call_backend("/transcribe", payload=payload)
    return data.get("text", "") if data else ""

def synthesize_audio(text: str, audio_format: str = "mp3"):
    payload = {"text": text, "format": audio_format}
    data = call_backend("/synthesize", payload=payload)
    if not data:
        return None, audio_format
    audio_bytes = base64.b64decode(data.get("audio_base64", ""))
    return audio_bytes, data.get("format", audio_format)

# --- 4. DECOUPLED THREAD WORKER ---
def record_audio(stop_event: threading.Event, chunks_list: list) -> None:
    """Appends incoming microphone frames without looking at st.session_state."""
    def callback(indata, frames, time_info, status) -> None:
        if status:
            print(status, file=sys.stderr)
        chunks_list.append(bytes(indata))

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="int16",
        channels=CHANNELS,
        callback=callback,
    ):
        while not stop_event.is_set():
            time.sleep(0.1)

# --- 5. UI CONTENT HEADER ---
st.title("🎤 Voice RAG Agent")
st.write("A modular voice-enabled RAG starter with a chat UI and speech endpoints.")

if st.button("Check backend health"):
    health = call_backend("/health")
    if health:
        st.success(health)

# --- 6. SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("Controls")
    st.caption("Record a voice question, edit the transcript, and send it.")
    st.checkbox("Auto-play assistant reply audio", key="auto_play_reply")

    st.divider()
    st.subheader("Sessions")

    if st.button("Refresh sessions"):
        st.session_state.saved_sessions = []

    if not st.session_state.saved_sessions:
        data = call_backend("/sessions")
        if data is not None:
            st.session_state.saved_sessions = data

    if st.session_state.saved_sessions:
        session_ids = [s.get("session_id") for s in st.session_state.saved_sessions if s.get("session_id")]
        selected = st.selectbox("Continue a session", options=[""] + session_ids, index=0)
        if selected != st.session_state.session_id:
            st.session_state.session_id = selected
            st.session_state.chat_history = []
            if selected:
                session_data = call_backend(f"/sessions/{selected}")
                if session_data:
                    st.session_state.chat_history = session_data.get("history", [])

# --- 7. AUDIO CAPTURE CONTROLS ---
col1, col2 = st.columns(2)

with col1:
    if st.button("Start recording voice", disabled=st.session_state.recording):
        st.session_state.audio_chunks = []
        st.session_state.status = "Recording..."
        
        # Instantiate pure Python thread objects
        stop_event = threading.Event()
        thread = threading.Thread(
            target=record_audio,
            args=(stop_event, st.session_state.audio_chunks),
            daemon=True,
        )
        thread.start()

        st.session_state.thread = thread
        st.session_state.stop_event = stop_event
        st.session_state.recording = True
        st.rerun()

with col2:
    if st.button("Stop recording voice", disabled=not st.session_state.recording):
        st.session_state.recording = False
        st.session_state.stop_event.set()
        st.session_state.thread.join()
        
        st.session_state.status = "Transcribing your voice question…"
        st.rerun()

# Handle transcription immediately after a stop interaction state change
if st.session_state.status == "Transcribing your voice question…":
    audio_bytes = b"".join(st.session_state.audio_chunks)
    if audio_bytes:
        transcript = transcribe_audio(audio_bytes)
        if transcript:
            st.session_state.draft_message = transcript
            st.session_state.status = "Transcript ready!"
        else:
            st.session_state.status = "No transcript was returned from the backend."
    else:
        st.session_state.status = "No audio was captured yet."
    st.rerun()

# Status notification output
if st.session_state.recording:
    st.error("🔴 Recording... Speak clearly into your microphone.")
elif st.session_state.status:
    st.info(st.session_state.status)

# --- 8. CHAT INTERFACE AND SUBMISSIONS ---
st.text_area("Edit your message", key="draft_message")

if st.button("Send"):
    payload = {
        "message": st.session_state.draft_message,
        "session_id": st.session_state.session_id or None,
        "history": st.session_state.chat_history,
    }

    response = requests.post(f"{API_BASE}/chat", json=payload, timeout=60)

    if response.ok:
        data = response.json()
        st.subheader("Assistant response")
        st.write(data["answer"])
        st.caption(f"Sources: {', '.join(data.get('sources', [])) or 'none'}")

        # Sync persistent chat architecture mirror
        st.session_state.chat_history.append({"role": "user", "content": st.session_state.draft_message})
        st.session_state.chat_history.append({"role": "assistant", "content": data["answer"]})

        # Process text outputs directly to TTS audio payloads
        audio_bytes, audio_format = synthesize_audio(data["answer"], audio_format="mp3")
        st.session_state.reply_audio = audio_bytes
        st.session_state.reply_audio_format = audio_format

        if st.session_state.reply_audio:
            st.audio(st.session_state.reply_audio, format=f"audio/{st.session_state.reply_audio_format}")
            
            if st.session_state.auto_play_reply:
                audio_data_uri = f"data:audio/{st.session_state.reply_audio_format};base64,{base64.b64encode(st.session_state.reply_audio).decode('utf-8')}"
                components_html(
                    f"<audio controls autoplay src='{audio_data_uri}' style='display:none;'></audio>",
                    height=0,
                )
    else:
        st.error(response.text)

# --- 9. DEBUG SAMPLE ENDPOINTS ---
st.subheader("Voice endpoints")
col_t, col_s = st.columns(2)
with col_t:
    if st.button("Transcribe sample audio"):
        sample_audio = b"stub-audio-bytes"
        encoded = base64.b64encode(sample_audio).decode("utf-8")
        payload = {"audio_base64": encoded, "format": "wav"}
        res = requests.post(f"{API_BASE}/transcribe", json=payload, timeout=60)
        st.write(res.json() if res.ok else res.text)
with col_s:
    if st.button("Synthesize sample speech"):
        payload = {"text": "Hello from the modular voice RAG agent", "format": "mp3"}
        res = requests.post(f"{API_BASE}/synthesize", json=payload, timeout=60)
        st.write(res.json() if res.ok else res.text)
