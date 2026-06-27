from typing import Optional

from app.config.settings import settings
from app.utils.retry import retry_with_exponential_backoff


class LLMService:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.openai_model
        self.provider = settings.llm_provider

    def generate(self, prompt: str, *, return_metadata: bool = False):
        if not self.api_key:
            return (f"[stub] OpenAI-style response for: {prompt}", {}) if return_metadata else f"[stub] OpenAI-style response for: {prompt}"

        def _call() -> tuple[str, dict]:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)
            response = client.responses.create(
                model=self.model,
                input=prompt,
            )
            usage = getattr(response, "usage", None)
            metadata = {}
            if usage is not None:
                metadata = {
                    "tokens_input": getattr(usage, "input_tokens", None),
                    "tokens_output": getattr(usage, "output_tokens", None),
                    "tokens_total": getattr(usage, "total_tokens", None),
                }
            return response.output_text, metadata

        try:
            result = retry_with_exponential_backoff(_call)
            return (result[0], result[1]) if return_metadata else result[0]
        except Exception:
            return (f"[stub] OpenAI-style response for: {prompt}", {}) if return_metadata else f"[stub] OpenAI-style response for: {prompt}"
