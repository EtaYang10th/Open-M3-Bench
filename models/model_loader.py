import re
from pathlib import Path

from .local_drivers import QwenLocalDriver, InternVLLocalDriver
from .api_clients import (
    OpenAIAPIClient,
    DeepseekAPIClient,
    InternAPIClient,
    GeminiAPIClient,
    AnthropicAPIClient,
    TogetherAPIClient,
    ZhipuAPIClient,
    GrokAPIClient,
    CursorAPIClient,
)


def _is_path_like(model_spec: str) -> bool:
    try:
        # Treat as path-like only if it exists on filesystem.
        # Model names such as "meta-llama/Llama-4-..." include '/', but should NOT be treated as paths.
        p = Path(model_spec)
        return p.exists()
    except Exception:
        return False


def create_model_driver(model_spec: str, max_new_tokens: int = 2048):
    """
    Route to either a local driver (path-like) or an API client (name-like).

    - If `model_spec` is an existing path: load local HF model.
      - If name contains "intern" → InternVLLocalDriver
      - else → QwenLocalDriver
    - Otherwise: choose API by keywords in model name
      - ``hihiamu:<model>`` → project-root OpenAI-compatible credentials
      - contains gpt/openai → OpenAIAPIClient
      - contains deepseek → DeepseekAPIClient
      - contains intern → InternAPIClient
      - contains claude/anthropic → AnthropicAPIClient
    """
    spec_lower = (model_spec or "").lower()

    if _is_path_like(model_spec):
        if ("intern" in spec_lower) or ("internvl" in spec_lower):
            return InternVLLocalDriver(model_path=model_spec, max_new_tokens=max_new_tokens)
        return QwenLocalDriver(model_path=model_spec, max_new_tokens=max_new_tokens)

    else:
        # Cursor / custom OpenAI-compatible endpoint route: "cursor:<model>".
        # Routes to CURSOR_API_BASE_URL / CURSOR_API_KEY (e.g. apicursor.com).
        # Checked before the '/'-based Together route so model names may contain '/'.
        if spec_lower.startswith("cursor:"):
            real_model = model_spec.split(":", 1)[1]
            return CursorAPIClient(model_name=real_model, max_new_tokens=max_new_tokens)
        # Project-root .env route: ``hihiamu:<model>`` selects the matching
        # hihiamu_gpt_* or hihiamu_claude_* OpenAI-compatible credentials.
        if spec_lower.startswith("hihiamu:"):
            real_model = model_spec.split(":", 1)[1]
            real_lower = real_model.lower()
            if "claude" in real_lower or "anthropic" in real_lower:
                provider = "hihiamu_claude"
            elif "deepseek" in real_lower or "qwen" in real_lower:
                provider = "hihiamu_qwen_deepseek"
            elif "gemini" in real_lower or "google" in real_lower:
                provider = "hihiamu_gemini"
            elif "grok" in real_lower:
                provider = "hihiamu_grok"
            else:
                provider = "hihiamu_gpt"
            return CursorAPIClient(
                model_name=real_model,
                max_new_tokens=max_new_tokens,
                base_url_env=f"{provider}_url",
                api_key_env=f"{provider}_key",
            )
        # Generic OpenAI-compatible route: "oai:<model>", reading OAI_API_BASE_URL
        # / OAI_API_KEY. Comes before the provider-name checks below so an
        # OpenAI-compatible reseller can serve gemini/claude/... model ids.
        # A trailing digit selects an alternate endpoint ("oai2:" -> OAI2_*), so
        # several resellers can back different judges in the same run.
        _oai_m = re.match(r"^oai(\d*):", spec_lower)
        if _oai_m:
            suffix = _oai_m.group(1)
            real_model = model_spec.split(":", 1)[1]
            return CursorAPIClient(
                model_name=real_model,
                max_new_tokens=max_new_tokens,
                base_url_env=f"OAI{suffix}_API_BASE_URL",
                api_key_env=f"OAI{suffix}_API_KEY",
            )
        # Together route: any model name containing '/'
        if ("/" in model_spec):
            return TogetherAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
        # ZhipuAI route: any model name containing glm
        if ("glm" in spec_lower):
            return ZhipuAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
        if ("gpt" in spec_lower) or ("openai" in spec_lower):
            return OpenAIAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
        if "deepseek" in spec_lower:
            return DeepseekAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
        if "intern" in spec_lower:
            return InternAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
        if ("gemini" in spec_lower) or ("google" in spec_lower):
            return GeminiAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
        if ("claude" in spec_lower) or ("anthropic" in spec_lower):
            return AnthropicAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
        if ("grok" in spec_lower):
            return GrokAPIClient(model_name=model_spec, max_new_tokens=max_new_tokens)
    
    raise ValueError(f"Invalid model spec: {model_spec}")


