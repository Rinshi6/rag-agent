from pathlib import Path


class PromptService:
    def __init__(self, prompts_dir: str | None = None):
        self.prompts_dir = Path(prompts_dir or "prompts")
        self.prompts_dir.mkdir(parents=True, exist_ok=True)

    def get_prompt(self, name: str) -> str:
        path = self.prompts_dir / f"{name}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        return f"Prompt template for {name}"
