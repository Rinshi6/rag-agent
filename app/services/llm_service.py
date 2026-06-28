from typing import Any, Optional, Union
from openai import OpenAI
from app.config.settings import settings
from app.utils.retry import retry_with_exponential_backoff


class LLMService:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """Initializes the LLM Service and reuses a single OpenAI client instance."""
        self.api_key: Optional[str] = api_key or settings.openai_api_key
        self.model: str = model or settings.openai_model
        self.provider: str = settings.llm_provider
        
        # Initialize client once to reuse connection pools
        self.client: Optional[OpenAI] = OpenAI(api_key=self.api_key) if self.api_key else None

    def generate(self, prompt: str, *, return_metadata: bool = False) -> Union[str, tuple[str, dict[str, Any]]]:
        """Generates text from a prompt using OpenAI Chat Completions."""
        # Fallback if no API key is provided
        if not self.client:
            stub_text = f"[stub] OpenAI-style response for: {prompt}"
            return (stub_text, {}) if return_metadata else stub_text

        def _call() -> tuple[str, dict[str, Optional[int]]]:
            # Correct SDK method for standard chat models
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            
            # Extract generated content safely
            output_text = response.choices[0].message.content or ""
            
            # Parse token usage metrics with correct SDK fields
            usage = getattr(response, "usage", None)
            metadata = {}
            if usage is not None:
                metadata = {
                    "tokens_input": getattr(usage, "prompt_tokens", None),
                    "tokens_output": getattr(usage, "completion_tokens", None),
                    "tokens_total": getattr(usage, "total_tokens", None),
                }
            return output_text, metadata

        try:
            text, metadata = retry_with_exponential_backoff(_call)
            return (text, metadata) if return_metadata else text
        except Exception as e:
            # Consider logging the actual error 'e' here before returning fallback
            stub_text = f"[stub] OpenAI fallback due to error: {prompt}"
            return (stub_text, {}) if return_metadata else stub_text
