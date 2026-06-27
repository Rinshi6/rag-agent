from fastapi import FastAPI, HTTPException

from app.config.settings import settings
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.knowledge import KnowledgeIngestResponse
from app.schemas.vector import VectorStoreSearchRequest, VectorStoreUpsertRequest
from app.schemas.voice import SynthesizeRequest, SynthesizeResponse, TranscribeRequest, TranscribeResponse
from app.services.graph_service import graph_app
from app.services.knowledge_service import KnowledgeService
from app.services.llm_service import LLMService
from app.services.mlflow_service import MLflowService
from app.services.vector_store_service import VectorStoreService
from app.services.prompt_service import PromptService
from app.services.retrieval_service import RetrievalService
from app.services.stt_service import FasterWhisperSTT
from app.services.tts_service import PiperTTS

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
    prompt = prompt_service.get_prompt("chat")
    mlflow_service.log_run(message=request.message, session_id=request.session_id or "default", prompt_name="chat")
    results = retrieval_service.search(request.message, top_k=3)
    context_text = "\n".join([item.get("content", "") for item in results])
    state = graph_app.invoke({"user_input": request.message}) or {}
    generated_text, usage_info = llm_service.generate(
        f"{prompt}\n\nRetrieved context:\n{context_text}\n\nUser question: {request.message}",
        return_metadata=True,
    )
    mlflow_service.log_generation(
        prompt_name="chat",
        prompt=prompt,
        response=generated_text,
        usage_info=usage_info,
        session_id=request.session_id or "default",
        sources=[item.get("source") for item in results],
    )
    context_summary = state.get("answer", "No answer")
    answer = f"{generated_text}\n\nContext summary: {context_summary}"
    return ChatResponse(answer=answer, session_id=request.session_id or "default", sources=[item["source"] for item in results])


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe(request: TranscribeRequest):
    import base64

    audio_bytes = base64.b64decode(request.audio_base64)
    text = stt_service.transcribe(audio_bytes)
    return TranscribeResponse(text=text, provider=stt_service.name)


@app.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(request: SynthesizeRequest):
    import base64

    audio_bytes = tts_service.synthesize(request.text)
    return SynthesizeResponse(audio_base64=base64.b64encode(audio_bytes).decode("utf-8"), provider=tts_service.name, format=request.format)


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
