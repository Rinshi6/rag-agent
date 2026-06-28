from fastapi import FastAPI, HTTPException

from app.config.settings import settings
from app.utils.logging import setup_logging

from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.knowledge import KnowledgeIngestResponse
from app.schemas.vector import VectorStoreSearchRequest, VectorStoreUpsertRequest
from app.schemas.voice import (
    SynthesizeRequest,
    SynthesizeResponse,
    TranscribeRequest,
    TranscribeResponse,
)
from app.services.graph_service import build_graph
from app.services.knowledge_service import KnowledgeService
from app.services.llm_service import LLMService
from app.services.mlflow_service import MLflowService
from app.services.prompt_service import PromptService
from app.services.retrieval_service import RetrievalService
from app.services.stt_service import FasterWhisperSTT
from app.services.tts_service import PiperTTS
from app.services.vector_store_service import VectorStoreService
from app.schemas.session import SessionLoadResponse, SessionListItem
from fastapi import HTTPException

from app.schemas.session import (
    SessionListItem,
    SessionLoadResponse,
)
import base64
import uuid
import logging
import mlflow

mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
mlflow.set_experiment("rag-chatbot")
mlflow.langchain.autolog()


setup_logging()

app = FastAPI(title=settings.app_name)

stt_service = FasterWhisperSTT()
tts_service = PiperTTS()

retrieval_service = RetrievalService()
mlflow_service = MLflowService()
prompt_service = PromptService()
knowledge_service = KnowledgeService()
vector_store_service = VectorStoreService()
llm_service = LLMService()


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    

    logger = logging.getLogger(__name__)

    session_id = request.session_id or str(uuid.uuid4())

    try:
        with mlflow.start_run(
            run_name=f"chat_{session_id}",
            nested=True,
        ):
            mlflow.log_param("session_id", session_id)
            mlflow.log_param(
                "retrieval_mode",
                settings.rag_retrieval_mode,
            )
            graph_app = build_graph()
            result = graph_app.invoke(
                {
                    "session_id": session_id,
                    "message": request.message,
                    "history": [
                        turn.model_dump()
                        for turn in (request.history or [])
                    ],
                },
                config={
                    "configurable": {
                        "thread_id": session_id,
                    }
                },
            )

            return ChatResponse(
                answer=result["answer"],
                session_id=session_id,
                sources=result.get("sources", []),
            )

    except Exception as e:
        logger.exception("Chat failed")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )

@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe(request: TranscribeRequest):
    audio_bytes = base64.b64decode(request.audio_base64)
    text = stt_service.transcribe(audio_bytes)
    return TranscribeResponse(text=text, provider=stt_service.name)


@app.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(request: SynthesizeRequest):
    audio_bytes = tts_service.synthesize(request.text)
    return SynthesizeResponse(
        audio_base64=base64.b64encode(audio_bytes).decode("utf-8"),
        provider=tts_service.name,
        format=request.format,
    )


@app.post("/knowledge/ingest", response_model=KnowledgeIngestResponse)
def ingest_knowledge():
    files = knowledge_service.ingest()
    return KnowledgeIngestResponse(files=files)


@app.post("/vector/init")
def init_vector_store():
    vector_store_service.create_tables()
    return {"status": "ok", "message": "Vector store tables initialized"}


@app.post("/vector/upsert")
def upsert_vectors(request: VectorStoreUpsertRequest):
    vector_store_service.upsert(request.chunks)
    return {"status": "ok"}


@app.post("/vector/search")
def search_vectors(request: VectorStoreSearchRequest):
    try:
        results = vector_store_service.similarity_search(request.query_embedding, top_k=request.top_k or 3)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"results": results}


@app.get("/vector/health")
def vector_health():
    return {"connected": vector_store_service.check_connection()}




@app.get("/sessions", response_model=list[SessionListItem])
def list_sessions():
    try:
        from langgraph.checkpoint.postgres import PostgresSaver

        db_url = (
            f"postgresql://{settings.postgres_user}:"
            f"{settings.postgres_password}@"
            f"{settings.postgres_host}:"
            f"{settings.postgres_port}/"
            f"{settings.postgres_db}"
        )

        with PostgresSaver.from_conn_string(db_url) as saver:
            checkpoints = list(saver.list(None))

            session_ids = sorted(
                {
                    cp.config["configurable"]["thread_id"]
                    for cp in checkpoints
                    if cp.config
                    and cp.config.get("configurable")
                    and cp.config["configurable"].get("thread_id")
                }
            )

        return [
            SessionListItem(session_id=session_id)
            for session_id in session_ids
        ]

    except Exception as e:
        print(f"Error fetching sessions: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load sessions: {str(e)}",
        )


@app.get(
    "/sessions/{session_id}",
    response_model=SessionLoadResponse,
)
def load_session(session_id: str):
    try:
        config = {
            "configurable": {
                "thread_id": session_id
            }
        }
        graph_app = build_graph()

        state = graph_app.get_state(config)

        if state is None:
            return SessionLoadResponse(
                session_id=session_id,
                history=[],
            )

        values = getattr(state, "values", {}) or {}

        history = (
            values.get("history")
            or values.get("messages")
            or []
        )

        return SessionLoadResponse(
            session_id=session_id,
            history=history,
        )

    except Exception as e:
        print(f"Error loading session {session_id}: {e}")

        return SessionLoadResponse(
            session_id=session_id,
            history=[],
        )