import os
from pathlib import Path

import pandas as pd

from agents import LLMAgent


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def build_llm_agent(config):
    api_config = config.get("api_keys", {})
    provider_name = (
        config.get("model_provider")
        or api_config.get("model_provider")
        or config.get("agent_params", {}).get("model_provider")
    )
    provider_config = config.get("model_providers", {}).get(provider_name, {}) if provider_name else {}

    api_key = (
        api_config.get("openai")
        or provider_config.get("api_key")
        or config.get("openai_api_key")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("CRS_API_KEY")
    )
    base_url = (
        provider_config.get("base_url")
        or api_config.get("base_url")
        or os.environ.get("OPENAI_BASE_URL")
    )
    model_name = config["agent_params"]["model"]
    enable_thinking = config.get("agent_params", {}).get("enable_thinking", False)
    wire_api = provider_config.get("wire_api", api_config.get("wire_api", "chat_completions"))
    reasoning_effort = (
        config.get("model_reasoning_effort")
        or config.get("agent_params", {}).get("model_reasoning_effort")
        or provider_config.get("model_reasoning_effort")
    )
    disable_response_storage = bool(
        config.get("disable_response_storage", api_config.get("disable_response_storage", False))
    )

    return LLMAgent(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        enable_thinking=enable_thinking,
        wire_api=wire_api,
        reasoning_effort=reasoning_effort,
        disable_response_storage=disable_response_storage,
    )


def save_predictions(path, rows):
    frame = pd.DataFrame(rows)
    frame = frame.drop_duplicates(subset=["applicant_id"], keep="last")
    frame = frame.sort_values("order")
    frame.to_csv(path, index=False)
    return frame

