from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GatewayServerSettings:
    host: str
    port: int
    database_path: Path
    request_timeout_seconds: int = 600


@dataclass(frozen=True)
class LangfuseSettings:
    public_key: str
    secret_key: str
    base_url: str
    prompt_cache_ttl_seconds: int = 0
    prompt_fetch_timeout_seconds: int = 10
    prompt_max_retries: int = 2


@dataclass(frozen=True)
class ManagedPromptRef:
    name: str
    label: str = "production"
    prompt_type: str = "text"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_gateway_server_settings(env_path: Path | None = None) -> GatewayServerSettings:
    merged = _merged_env(env_path)
    database_raw = merged.get("GATEWAY_DATABASE_PATH", "./data/gateway.db").strip() or "./data/gateway.db"
    database_path = Path(database_raw)
    if not database_path.is_absolute():
        database_path = (project_root() / database_path).resolve()

    return GatewayServerSettings(
        host=merged.get("GATEWAY_HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=_parse_int(merged.get("GATEWAY_PORT"), default=8787),
        database_path=database_path,
        request_timeout_seconds=_parse_int(merged.get("GATEWAY_REQUEST_TIMEOUT_SECONDS"), default=600),
    )


def load_langfuse_settings(env_path: Path | None = None) -> LangfuseSettings:
    merged = _merged_env(env_path)
    return LangfuseSettings(
        public_key=_require_value(merged, "LANGFUSE_PUBLIC_KEY"),
        secret_key=_require_value(merged, "LANGFUSE_SECRET_KEY"),
        base_url=_require_value(merged, "LANGFUSE_BASE_URL").rstrip("/"),
        prompt_cache_ttl_seconds=_parse_non_negative_int(
            merged.get("LANGFUSE_PROMPT_CACHE_TTL_SECONDS"),
            default=0,
            setting_name="LANGFUSE_PROMPT_CACHE_TTL_SECONDS",
        ),
        prompt_fetch_timeout_seconds=_parse_int(merged.get("LANGFUSE_PROMPT_FETCH_TIMEOUT_SECONDS"), default=10),
        prompt_max_retries=_parse_int(merged.get("LANGFUSE_PROMPT_MAX_RETRIES"), default=2),
    )


def load_analysis_prompt_ref(env_path: Path | None = None) -> ManagedPromptRef:
    merged = _merged_env(env_path)
    return ManagedPromptRef(
        name=_require_value(merged, "ANALYSIS_PROMPT_NAME").strip(),
        label=(merged.get("ANALYSIS_PROMPT_LABEL", "production").strip() or "production"),
        prompt_type="text",
    )


def load_frame_vision_prompt_ref(env_path: Path | None = None) -> ManagedPromptRef:
    merged = _merged_env(env_path)
    return ManagedPromptRef(
        name=_require_value(merged, "FRAME_VISION_PROMPT_NAME").strip(),
        label=(merged.get("FRAME_VISION_PROMPT_LABEL", "production").strip() or "production"),
        prompt_type="text",
    )


def load_image_feature_prompt_ref(env_path: Path | None = None) -> ManagedPromptRef:
    merged = _merged_env(env_path)
    return ManagedPromptRef(
        name=_require_value(merged, "IMAGE_FEATURE_PROMPT_NAME").strip(),
        label=(merged.get("IMAGE_FEATURE_PROMPT_LABEL", "production").strip() or "production"),
        prompt_type=(merged.get("IMAGE_FEATURE_PROMPT_TYPE", "text").strip() or "text"),
    )


def load_rewrite_prompt_ref(env_path: Path | None = None) -> ManagedPromptRef:
    merged = _merged_env(env_path)
    return ManagedPromptRef(
        name=_require_value(merged, "REWRITE_PROMPT_NAME").strip(),
        label=(merged.get("REWRITE_PROMPT_LABEL", "production").strip() or "production"),
        prompt_type=(merged.get("REWRITE_PROMPT_TYPE", "text").strip() or "text"),
    )


def load_video_generate_prompt_ref(env_path: Path | None = None) -> ManagedPromptRef:
    merged = _merged_env(env_path)
    return ManagedPromptRef(
        name=_require_value(merged, "VIDEO_GENERATE_PROMPT_NAME").strip(),
        label=(merged.get("VIDEO_GENERATE_PROMPT_LABEL", "production").strip() or "production"),
        prompt_type=(merged.get("VIDEO_GENERATE_PROMPT_TYPE", "text").strip() or "text"),
    )


def load_first_frame_prompt_ref(env_path: Path | None = None) -> ManagedPromptRef:
    merged = _merged_env(env_path)
    return ManagedPromptRef(
        name=_require_value(merged, "FIRST_FRAME_PROMPT_NAME").strip(),
        label=(merged.get("FIRST_FRAME_PROMPT_LABEL", "production").strip() or "production"),
        prompt_type=(merged.get("FIRST_FRAME_PROMPT_TYPE", "text").strip() or "text"),
    )


def load_analysis_api_key(env_path: Path | None = None) -> str:
    merged = _merged_env(env_path)
    return _require_value(merged, "ANALYSIS_API_KEY")


def load_frame_vision_api_key(env_path: Path | None = None) -> str:
    merged = _merged_env(env_path)
    return _require_value(merged, "FRAME_VISION_API_KEY", "ANALYSIS_API_KEY")


def load_image_feature_api_key(env_path: Path | None = None) -> str:
    merged = _merged_env(env_path)
    return _require_value(merged, "IMAGE_FEATURE_API_KEY", "REWRITE_API_KEY", "ANALYSIS_API_KEY")


def load_rewrite_api_key(env_path: Path | None = None) -> str:
    merged = _merged_env(env_path)
    return _require_value(merged, "REWRITE_API_KEY", "ANALYSIS_API_KEY")


def load_video_generate_api_key(env_path: Path | None = None) -> str:
    merged = _merged_env(env_path)
    return _require_value(merged, "VIDEO_GENERATE_API_KEY", "REWRITE_API_KEY", "ANALYSIS_API_KEY")


def load_first_frame_api_key(env_path: Path | None = None) -> str:
    merged = _merged_env(env_path)
    return _require_value(merged, "FIRST_FRAME_API_KEY", "VIDEO_GENERATE_API_KEY", "REWRITE_API_KEY", "ANALYSIS_API_KEY")


def merged_env(env_path: Path | None = None) -> dict[str, str]:
    return _merged_env(env_path)


def _merged_env(env_path: Path | None) -> dict[str, str]:
    values: dict[str, str] = {}
    target = env_path or (project_root() / ".env")
    if target.exists():
        values.update(_read_env_file(target))
    values.update({key: value for key, value in os.environ.items() if isinstance(value, str)})
    return values


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'").strip('"')
    return values


def _require_value(values: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = values.get(key, "").strip()
        if value:
            return value
    raise ValueError(f"Missing required setting. Provide one of: {', '.join(keys)}")


def _parse_int(raw_value: str | None, *, default: int) -> int:
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Invalid integer value: {raw_value}") from exc


def _parse_non_negative_int(raw_value: str | None, *, default: int, setting_name: str) -> int:
    value = _parse_int(raw_value, default=default)
    if value < 0:
        raise ValueError(f"{setting_name} must be greater than or equal to 0.")
    return value
