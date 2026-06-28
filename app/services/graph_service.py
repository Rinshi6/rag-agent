from __future__ import annotations

from typing import TypedDict

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config.settings import settings
from app.services.llm_service import LLMService
from app.services.prompt_service import PromptService
from app.services.retrieval_service import RetrievalService
from app.services.vector_store_service import VectorStoreService
from prompts.chat_prompts import chat_prompt


class GraphState(TypedDict, total=False):
    session_id: str

    message: str
    history: list[dict]

    context: str
    sources: list[str]
    answer: str


def build_graph():
    retrieval_service = RetrievalService()
    vector_store_service = VectorStoreService()
    prompt_service = PromptService()
    llm_service = LLMService()

    workflow = StateGraph(GraphState)

    def retrieve_node(state: GraphState) -> GraphState:
        import logging

        logger = logging.getLogger(__name__)
        message = state.get("message", "")
        top_k = 3

        try:
            query_embedding = retrieval_service.embedding_service.embed([message])[0]
            context_items = vector_store_service.similarity_search(query_embedding, top_k=top_k)
        except Exception:
            logger.exception("PGVector similarity_search failed; falling back to in_memory")
            context_items = retrieval_service.search(message, top_k=top_k)

        sources = [item.get("source") for item in context_items if item.get("source")]
        context_text = "\n".join([item.get("content", "") for item in context_items])

        return {"context": context_text, "sources": sources}

    def generate_node(state: GraphState) -> GraphState:
        import logging

        logger = logging.getLogger(__name__)
        _prompt_template = prompt_service.get_prompt("chat")

        # Incoming history is provided by the API.
        # We'll extend it with the current user message + generated assistant response
        # so the LangGraph checkpoint persists the full conversation.
        history = list(state.get("history") or [])

        if history:
            history_lines: list[str] = []
            for turn in history:
                role = (turn.get("role") or "").strip().lower()
                who = "User" if role == "user" else "Assistant"
                history_lines.append(f"{who}: {turn.get('content', '')}")
            history_text = "\n".join(history_lines)
        else:
            history_text = ""

        prompt_messages = chat_prompt.format_messages(
            history=history_text,
            context=state.get("context", ""),
            sources="\n".join([f"- {src}" for src in (state.get("sources") or [])]),
            question=state.get("message", ""),
        )

        # LLMService expects a plain string.
        rendered_prompt = "\n".join([getattr(m, "content", "") for m in prompt_messages])
        logger.info(
            "Generating response in graph (thread_id=%s history_len=%s)",
            state.get("session_id"),
            len(history),
        )

        generated_text, _usage_info = llm_service.generate(rendered_prompt, return_metadata=True)

        # Append turns to persisted history.
        user_turn = {"role": "user", "content": state.get("message", "")}
        assistant_turn = {"role": "assistant", "content": generated_text}
        history.append(user_turn)
        history.append(assistant_turn)

        return {"answer": generated_text, "history": history}

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    postgres_conn_str = (
        f"postgresql://{settings.postgres_user}:{settings.postgres_password}@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    )

    pool = ConnectionPool(
        postgres_conn_str,
        max_size=10,
        kwargs={"autocommit": True, "row_factory": dict_row},
    )

    checkpointer = PostgresSaver(pool)
    checkpointer.setup()

    return workflow.compile(checkpointer=checkpointer)


graph_app = build_graph()

