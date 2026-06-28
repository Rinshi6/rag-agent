import base64

import requests
import streamlit as st
from streamlit.components.v1 import html as components_html

st.set_page_config(page_title="Voice RAG Agent", layout="wide")

API_BASE = "http://127.0.0.1:8000"

if "draft_message" not in st.session_state:
    st.session_state.draft_message = "What is this project about?"
if "reply_audio" not in st.session_state:
    st.session_state.reply_audio = None
if "reply_audio_format" not in st.session_state:
    st.session_state.reply_audio_format = "mp3"
if "auto_play_reply" not in st.session_state:
    st.session_state.auto_play_reply = False
if "show_reply_player" not in st.session_state:
    st.session_state.show_reply_player = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "session_id" not in st.session_state:
    st.session_state.session_id = ""
if "saved_sessions" not in st.session_state:
    st.session_state.saved_sessions = []




def call_backend(path: str, payload: dict | None = None, timeout: int = 60):
    try:
        if payload is None:
            response = requests.get(f"{API_BASE}{path}", timeout=timeout)
        else:
            response = requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:  # pragma: no cover - UI error handling
        st.error(f"Backend unavailable: {exc}")
        return None


def transcribe_audio(audio_bytes: bytes) -> str:
    encoded = base64.b64encode(audio_bytes).decode("utf-8")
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


st.title("Voice RAG Agent")
st.write("A modular voice-enabled RAG starter with a chat UI and speech endpoints.")

if st.button("Check backend health"):
    health = call_backend("/health")
    if health:
        st.success(health)

with st.sidebar:
    st.header("Controls")
    st.caption("Record a voice question, edit the transcript, and send it.")
    st.checkbox("Auto-play assistant reply audio", key="auto_play_reply")

    st.divider()
    st.subheader("Sessions")

    if st.button("Refresh sessions"):
        st.session_state.saved_sessions = []

    # Load sessions once per page load (cheap) 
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
                    # server returns history as list of {role, content}
                    st.session_state.chat_history = session_data.get("history", [])


col1, col2 = st.columns(2)
with col1:
    if st.button("Start recording voice"):
        st.session_state.show_reply_player = False
        st.info("Recording is ready. Press stop after you finish speaking.")
with col2:
    if st.button("Stop recording voice"):
        st.info("Recording stopped. Transcribing your voice question…")
        audio_bytes = st.session_state.get("voice_recording")
        if audio_bytes:
            transcript = transcribe_audio(audio_bytes)
            if transcript:
                st.session_state.draft_message = transcript
                st.success("Transcript ready. You can edit it before sending.")
            else:
                st.warning("No transcript was returned from the backend.")
        else:
            st.warning("No audio was captured yet.")

voice_bytes = st.audio_input("Record your question", key="voice_input")
if voice_bytes is not None:
    st.session_state.voice_recording = voice_bytes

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

        # Mirror conversation state for server-side history usage
        st.session_state.chat_history.append({"role": "user", "content": st.session_state.draft_message})
        st.session_state.chat_history.append({"role": "assistant", "content": data["answer"]})


        audio_bytes, audio_format = synthesize_audio(data["answer"], audio_format="mp3")
        st.session_state.reply_audio = audio_bytes
        st.session_state.reply_audio_format = audio_format
        st.session_state.show_reply_player = True

        if st.button("Play reply audio"):
            st.session_state.show_reply_player = True

        if st.session_state.show_reply_player and st.session_state.reply_audio:
            st.audio(st.session_state.reply_audio, format=f"audio/{st.session_state.reply_audio_format}")
            if st.session_state.auto_play_reply:
                audio_data_uri = f"data:audio/{st.session_state.reply_audio_format};base64,{base64.b64encode(st.session_state.reply_audio).decode('utf-8')}"
                components_html(
                    f"<audio controls autoplay src='{audio_data_uri}'></audio>",
                    height=60,
                )
    else:
        st.error(response.text)

st.subheader("Voice endpoints")
if st.button("Transcribe sample audio"):
    sample_audio = b"stub-audio-bytes"
    encoded = base64.b64encode(sample_audio).decode("utf-8")
    payload = {"audio_base64": encoded, "format": "wav"}
    response = requests.post(f"{API_BASE}/transcribe", json=payload, timeout=60)
    if response.ok:
        st.write(response.json())
    else:
        st.error(response.text)

if st.button("Synthesize sample speech"):
    payload = {"text": "Hello from the modular voice RAG agent", "format": "mp3"}
    response = requests.post(f"{API_BASE}/synthesize", json=payload, timeout=60)
    if response.ok:
        st.write(response.json())
    else:
        st.error(response.text)
