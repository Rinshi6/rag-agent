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
from app.services.graph_service import graph_app
from app.services.knowledge_service import KnowledgeService
from app.services.llm_service import LLMService
from app.services.mlflow_service import MLflowService
from app.services.prompt_service import PromptService
from app.services.retrieval_service import RetrievalService
from app.services.stt_service import FasterWhisperSTT
from app.services.tts_service import PiperTTS
from app.services.vector_store_service import VectorStoreService
from app.schemas.session import SessionLoadResponse, SessionListItem

import base64
import uuid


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
    import logging

    logger = logging.getLogger(__name__)

    prompt_template = prompt_service.get_prompt("chat")

    session_id = request.session_id or ""
    if not session_id:
        session_id = str(uuid.uuid4())

    top_k = 3
    mlflow_service.log_run(
        message=request.message,
        session_id=session_id,
        prompt_name="chat",
        rag_retrieval_mode=settings.rag_retrieval_mode,
    )

    # Format history for prompt
    if request.history:
        history_lines: list[str] = []
        for turn in request.history:
            role = (turn.role or "").strip().lower()
            who = "User" if role == "user" else "Assistant"
            history_lines.append(f"{who}: {turn.content}")
        history_text = "\n".join(history_lines)
    else:
        history_text = ""

    # Retrieve context (pgvector by default, fall back to in-memory)
    context_items: list[dict] = []

    if settings.rag_retrieval_mode == "pgvector":
        try:
            query_embedding = retrieval_service.embedding_service.embed([request.message])[0]
            context_items = vector_store_service.similarity_search(query_embedding, top_k=top_k)
        except Exception:
            context_items = retrieval_service.search(request.message, top_k=top_k)
    else:
        context_items = retrieval_service.search(request.message, top_k=top_k)

    retrieved_sources = [item.get("source") for item in context_items if item.get("source")]
    context_text = "\n".join([item.get("content", "") for item in context_items])
    sources_text = "\n".join([f"- {src}" for src in retrieved_sources])

    prompt_messages = prompt_template.format_messages(
        history=history_text,
        context=context_text,
        sources=sources_text,
        question=request.message,
    )

    rendered_prompt = "\n".join([getattr(m, "content", "") for m in prompt_messages])

    logger.info("Generating response (pre-graph) session_id=%s", session_id)
    generated_text, usage_info = llm_service.generate(rendered_prompt, return_metadata=True)

    mlflow_service.log_generation(
        prompt_name="chat",
        prompt=rendered_prompt,
        response=generated_text,
        usage_info=usage_info,
        session_id=session_id,
        sources=retrieved_sources,
    )

    # Drive answer through LangGraph so the agent runs for the whole conversation.
    try:
        graph_result = graph_app.invoke(
            {
                "session_id": session_id,
                "message": request.message,
                "history": [turn.model_dump() for turn in (request.history or [])],
            },
            config={"configurable": {"thread_id": session_id}},
        ) or {}
    except Exception:
        logger.exception("graph_app.invoke failed; falling back to direct llm response")
        graph_result = {}

    graph_answer = graph_result.get("answer", generated_text)
    graph_sources = graph_result.get("sources", retrieved_sources) or retrieved_sources

    return ChatResponse(answer=graph_answer, session_id=session_id, sources=graph_sources)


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
        
        db_url = f"postgresql://{settings.postgres_user}:{settings.postgres_password}@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
        
        # Use a context manager to open and close the database connection properly
        with PostgresSaver.from_conn_string(db_url) as saver:
            # saver.list() yields CheckpointTuple objects
            checkpoints = saver.list(config=None)
            
            # Extract thread_id from the nested config dictionary inside the tuple
            session_ids = sorted({
                c.config["configurable"]["thread_id"] 
                for c in checkpoints 
                if c.config and "configurable" in c.config and "thread_id" in c.config["configurable"]
            })
            
            return [SessionListItem(session_id=sid) for sid in session_ids]
            
    except Exception as e:
        # Log the error here so you can see if something else goes wrong (like connection issues)
        print(f"Error fetching sessions: {e}")
        return []



@app.get("/sessions/{session_id}", response_model=SessionLoadResponse)
def load_session(session_id: str):
    try:
        from langgraph.checkpoint.postgres import PostgresSaver

        db_url = f"postgresql://{settings.postgres_user}:{settings.postgres_password}@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"

        # 1. Open the connection safely using a context manager
        with PostgresSaver.from_conn_string(db_url) as saver:
            
            # 2. Structure the filter config correctly with "configurable"
            config = {"configurable": {"thread_id": session_id}}
            
            # 3. Convert the iterator to a list so you can sort or pick the last item
            checkpoints = list(saver.list(config))
            
            if not checkpoints:
                return SessionLoadResponse(session_id=session_id, history=[])

            # 4. Grab the latest checkpoint tuple (saver.list yields them in chronological order)
            latest = checkpoints[-1]
            
            # 5. Access the data using object attributes (.checkpoint) instead of dictionary keys
            checkpoint_data = latest.checkpoint
            
            # 6. Extract the state values from the channel values inside the checkpoint
            channel_values = checkpoint_data.get("v", {}).get("channel_values", {}) or checkpoint_data.get("channel_values", {})
            history = channel_values.get("history", []) or []
            
            return SessionLoadResponse(session_id=session_id, history=history)

    except Exception as e:
        # Log the error here so you can debug if structural changes occur in the checkpoint payload
        print(f"Error loading session {session_id}: {e}")
        return SessionLoadResponse(session_id=session_id, history=[])
