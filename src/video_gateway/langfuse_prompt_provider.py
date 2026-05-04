from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from langfuse import Langfuse

from .config import (
    ManagedPromptRef,
    load_analysis_prompt_ref,
    load_frame_vision_prompt_ref,
    load_image_feature_prompt_ref,
    load_first_frame_prompt_ref,
    load_langfuse_settings,
    load_rewrite_prompt_ref,
    load_video_generate_prompt_ref,
)


class PromptProviderError(RuntimeError):
    pass


logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class ManagedPrompt:
    name: str
    label: str
    prompt_type: str
    text: str
    config: dict[str, Any]
    version: int | None = None


def fetch_analysis_prompt(env_path: Path | None = None) -> ManagedPrompt:
    return fetch_prompt(load_analysis_prompt_ref(env_path), env_path=env_path)


def fetch_frame_vision_prompt(env_path: Path | None = None) -> ManagedPrompt:
    return fetch_prompt(load_frame_vision_prompt_ref(env_path), env_path=env_path)


def fetch_image_feature_prompt(env_path: Path | None = None) -> ManagedPrompt:
    return fetch_prompt(load_image_feature_prompt_ref(env_path), env_path=env_path)


def fetch_rewrite_prompt(env_path: Path | None = None) -> ManagedPrompt:
    return fetch_prompt(load_rewrite_prompt_ref(env_path), env_path=env_path)


def fetch_video_generate_prompt(env_path: Path | None = None) -> ManagedPrompt:
    return fetch_prompt(load_video_generate_prompt_ref(env_path), env_path=env_path)


def fetch_first_frame_prompt(env_path: Path | None = None) -> ManagedPrompt:
    return fetch_prompt(load_first_frame_prompt_ref(env_path), env_path=env_path)


def fetch_prompt(prompt_ref: ManagedPromptRef, *, env_path: Path | None = None) -> ManagedPrompt:
    settings = load_langfuse_settings(env_path)
    client = _get_langfuse_client(settings.public_key, settings.secret_key, settings.base_url)
    try:
        prompt_client = client.get_prompt(
            prompt_ref.name,
            label=prompt_ref.label,
            type=prompt_ref.prompt_type,
            cache_ttl_seconds=settings.prompt_cache_ttl_seconds,
            fetch_timeout_seconds=settings.prompt_fetch_timeout_seconds,
            max_retries=settings.prompt_max_retries,
        )
        compiled = prompt_client.compile()
    except Exception as exc:  # noqa: BLE001
        raise PromptProviderError(
            f"Failed to fetch Langfuse prompt '{prompt_ref.name}' with label '{prompt_ref.label}': {exc}"
        ) from exc

    text = str(compiled).strip()
    if not text:
        raise PromptProviderError(
            f"Langfuse prompt '{prompt_ref.name}' with label '{prompt_ref.label}' returned empty text."
        )

    config = getattr(prompt_client, "config", None) or {}
    if not isinstance(config, dict):
        raise PromptProviderError(
            f"Langfuse prompt '{prompt_ref.name}' with label '{prompt_ref.label}' returned a non-object config."
        )

    version = getattr(prompt_client, "version", None)
    model_name = config.get("model")
    logger.info(
        "Fetched Langfuse prompt name=%s label=%s version=%s model=%s cache_ttl_seconds=%s",
        prompt_ref.name,
        prompt_ref.label,
        version if isinstance(version, int) else "unknown",
        model_name if isinstance(model_name, str) and model_name.strip() else "unknown",
        settings.prompt_cache_ttl_seconds,
    )
    return ManagedPrompt(
        name=prompt_ref.name,
        label=prompt_ref.label,
        prompt_type=prompt_ref.prompt_type,
        text=text,
        config=dict(config),
        version=version if isinstance(version, int) else None,
    )


@lru_cache(maxsize=2)
def _get_langfuse_client(public_key: str, secret_key: str, base_url: str) -> Langfuse:
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=base_url,
    )
