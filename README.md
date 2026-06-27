# Voice RAG Agent

A modular voice-enabled RAG starter built with Python, FastAPI, Streamlit, LangGraph, and open-source speech services.

## Structure

- app/config/settings.py: centralized configuration from .env
- app/schemas: Pydantic request/response models
- app/services: modular services for STT, TTS, retrieval, MLflow, and more
- app/main.py: FastAPI app entrypoint
- app/streamlit_app.py: Streamlit demo UI

## Quick start

1. Create a virtual environment and install dependencies.
2. Copy .env.example to .env and update values.
3. Run the API:
   - uvicorn app.main:app --reload
4. Run the UI:
   - streamlit run app/streamlit_app.py
