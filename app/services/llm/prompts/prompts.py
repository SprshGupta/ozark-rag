from app.services.llm.prompts.llama import LlamaPrompts
from app.services.llm.prompts.openai import OpenAIPrompts


class Prompts:
    def get_prompts(self, provider: str = "openai", include_summary: bool = True, include_followup: bool = True):
        if provider == "openai":
            return OpenAIPrompts.get_prompts(include_summary=include_summary, include_followup=include_followup)
        elif provider == "llama":
            return LlamaPrompts.get_prompts(include_summary=include_summary, include_followup=include_followup)
        else:
            raise ValueError(f"Unsupported provider: {provider}")