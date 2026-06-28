from __future__ import annotations

from pathlib import Path
# Import load_prompt to handle YAML configurations natively
from langchain_core.prompts import ChatPromptTemplate, load_prompt


class PromptService:
    def __init__(self, prompts_dir: str | None = None):
        self.prompts_dir = Path(prompts_dir or "prompts")
        self.prompts_dir.mkdir(parents=True, exist_ok=True)

    def get_prompt(self, name: str = "voice_rag") -> ChatPromptTemplate:
        """Return a LangChain ChatPromptTemplate loaded from a YAML configuration."""
        # 1. Target the specific YAML file
        yaml_path = self.prompts_dir / f"{name}.yaml"
        
        # 2. Load the file using LangChain's built-in utility if it exists
        if yaml_path.exists():
            return load_prompt(yaml_path)
            
        # 3. Fallback message if the configuration file is missing
        raise FileNotFoundError(f"Prompt configuration file not found at {yaml_path}")
