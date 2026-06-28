from __future__ import annotations

from typing import TypedDict

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from psycopg import connect

from app.config.settings import settings
from app.services.llm_service import LLMService
from app.services.prompt_service import PromptService
from app.services.retrieval_service import RetrievalService
from app.services.vector_store_service import VectorStoreService
from prompts.chat_prompts import chat_prompt
import mlflow
import time


class GraphState(TypedDict, total=False):
    session_id: str

    message: str
    history: list[dict]

    context: str
    sources: list[str]
    answer: str



retrieval_service = RetrievalService()
vector_store_service = VectorStoreService()
prompt_service = PromptService()
llm_service = LLMService()

@mlflow.trace(name="generate_node")
def generate_node(state: GraphState) -> GraphState:
    import logging

    logger = logging.getLogger(__name__)

    start = time.time()

    history = list(state.get("history") or [])

    if history:
        history_lines = []

        for turn in history:
            role = (turn.get("role") or "").lower()

            who = (
                "User"
                if role == "user"
                else "Assistant"
            )

            history_lines.append(
                f"{who}: {turn.get('content', '')}"
            )

        history_text = "\n".join(history_lines)

    else:
        history_text = ""

    prompt_messages = chat_prompt.format_messages(
        history=history_text,
        context=state.get("context", ""),
        sources="\n".join(
            f"- {src}"
            for src in (state.get("sources") or [])
        ),
        question=state.get("message", ""),
    )

    rendered_prompt = "\n".join(
        getattr(msg, "content", "")
        for msg in prompt_messages
    )

    mlflow.log_metric(
        "history_turns",
        len(history),
    )

    mlflow.log_metric(
        "prompt_characters",
        len(rendered_prompt),
    )

    generated_text, usage = llm_service.generate(
        rendered_prompt,
        return_metadata=True,
    )

    duration = time.time() - start

    if usage:
        mlflow.log_metric(
            "prompt_tokens",
            usage.get("prompt_tokens", 0),
        )

        mlflow.log_metric(
            "completion_tokens",
            usage.get("completion_tokens", 0),
        )

        mlflow.log_metric(
            "total_tokens",
            usage.get("total_tokens", 0),
        )

    mlflow.log_metric(
        "response_characters",
        len(generated_text),
    )

    mlflow.log_metric(
        "generation_duration_sec",
        duration,
    )

    user_turn = {
        "role": "user",
        "content": state.get("message", ""),
    }

    assistant_turn = {
        "role": "assistant",
        "content": generated_text,
    }

    history.append(user_turn)
    history.append(assistant_turn)

    logger.info(
        "Generation completed (thread_id=%s)",
        state.get("session_id"),
    )

    return {
        "answer": generated_text,
        "history": history,
    }


@mlflow.trace(name="retrieve_node")
def retrieve_node(state: GraphState) -> GraphState:
    import logging

    logger = logging.getLogger(__name__)

    start = time.time()

    message = state.get("message", "")
    top_k = 3

    mlflow.log_param("top_k", top_k)
    mlflow.log_param("query", message)

    try:
        query_embedding = retrieval_service.embedding_service.embed([message])[0]

        context_items = vector_store_service.similarity_search(
            query_embedding,
            top_k=top_k,
        )

        retrieval_mode = "pgvector"

    except Exception:
        logger.exception(
            "PGVector similarity_search failed; falling back to in_memory"
        )

        context_items = retrieval_service.search(
            message,
            top_k=top_k,
        )

        retrieval_mode = "fallback"

    sources = [
        item.get("source")
        for item in context_items
        if item.get("source")
    ]

    context_text = "\n".join(
        item.get("content", "")
        for item in context_items
    )

    duration = time.time() - start

    mlflow.log_metric(
        "retrieved_documents",
        len(context_items),
    )

    mlflow.log_metric(
        "retrieve_duration_sec",
        duration,
    )

    mlflow.log_param(
        "retrieval_mode",
        retrieval_mode,
    )

    mlflow.log_text(
        "\n".join(sources),
        "retrieved_sources.txt",
    )

    return {
        "context": context_text,
        "sources": sources,
    }


def build_graph():
    

    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    postgres_conn_str = (
        f"postgresql://{settings.postgres_user}:{settings.postgres_password}@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    )

    
    conn = connect(
        postgres_conn_str,
        autocommit=True,
        row_factory=dict_row,
    )

    checkpointer = PostgresSaver(conn)
    checkpointer.setup()

    return workflow.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    graph_app = build_graph()

    result = graph_app.invoke({
        "session_id": "test_session",
        "message": "what is nova crm?"},
        config={
            "configurable": {
                "thread_id": "test_session"
            }
        }
    )  
    print(result)