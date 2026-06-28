from __future__ import annotations

from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate


class PromptService:
    def __init__(self, prompts_dir: str | None = None):
        self.prompts_dir = Path(prompts_dir or "prompts")
        self.prompts_dir.mkdir(parents=True, exist_ok=True)

    def get_prompt(self, name: str) -> ChatPromptTemplate:
        """Return a LangChain ChatPromptTemplate.

        Current repo uses a single text file for the chat prompt.
        We wrap it into a ChatPromptTemplate with one human message.
        """
        path = self.prompts_dir / f"{name}.txt"
        if path.exists():
            template_text = path.read_text(encoding="utf-8")
        else:
            template_text = f"Prompt template for {name}"

        # Wrap the existing template text into LangChain's chat prompt.
        # The text itself should include {history}, {context}, {sources}, {question}.
        return ChatPromptTemplate.from_messages([
            ("human", template_text),
        ])

