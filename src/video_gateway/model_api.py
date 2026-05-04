from __future__ import annotations

import base64
import http.client
import json
import logging
import mimetypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib import error, parse, request

import requests


logger = logging.getLogger("uvicorn.error")


class ModelAPIError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class AnalysisSettings:
    base_url: str
    api_key: str
    model: str
    api_mode: str = "responses"
    reasoning_effort: str = "high"
    disable_response_storage: bool = True
    timeout_seconds: int = 600
    max_retries: int = 2
    retry_delay_seconds: int = 3


@dataclass(frozen=True)
class FrameVisionSettings:
    base_url: str
    api_key: str
    model: str
    api_mode: str = "chat_completions"
    timeout_seconds: int = 600
    max_retries: int = 2
    retry_delay_seconds: int = 3


@dataclass(frozen=True)
class ImageFeatureSettings:
    base_url: str
    api_key: str
    model: str
    api_mode: str = "responses"
    reasoning_effort: str = "high"
    disable_response_storage: bool = True
    timeout_seconds: int = 600
    max_retries: int = 2
    retry_delay_seconds: int = 3


@dataclass(frozen=True)
class RewriteSettings:
    base_url: str
    api_key: str
    model: str
    api_mode: str = "responses"
    reasoning_effort: str = "high"
    disable_response_storage: bool = True
    timeout_seconds: int = 600
    max_retries: int = 2
    retry_delay_seconds: int = 3


@dataclass(frozen=True)
class VideoGenerateSettings:
    base_url: str
    api_key: str
    model: str
    size: str = "720x1280"
    seconds: int = 8
    timeout_seconds: int = 600
    max_retries: int = 2
    retry_delay_seconds: int = 3
    status_path_mode: str = "default"


@dataclass(frozen=True)
class FirstFrameImageSettings:
    base_url: str
    api_key: str
    model: str
    size: str = "768x1365"
    quality: str = "high"
    endpoint_mode: str = "auto"
    reference_image_field_name: str = "image[]"
    timeout_seconds: int = 600
    max_retries: int = 2
    retry_delay_seconds: int = 3


@dataclass(frozen=True)
class ModelResponse:
    text: str
    raw: dict
    raw_text: str


def build_analysis_settings(prompt_config: Mapping[str, object], *, api_key: str) -> AnalysisSettings:
    base_url = _require_config_str(prompt_config, "base_url").rstrip("/")
    model = _require_config_str(prompt_config, "model")
    api_mode = _get_config_str(prompt_config, "api_mode", default="responses").lower()
    if api_mode not in {"responses", "chat_completions"}:
        raise ValueError("Analysis prompt config field 'api_mode' must be one of: responses, chat_completions")

    reasoning_effort = _get_config_str(prompt_config, "reasoning_effort", default="high").lower()
    if reasoning_effort not in {"minimal", "low", "medium", "high"}:
        raise ValueError("Analysis prompt config field 'reasoning_effort' must be one of: minimal, low, medium, high")

    return AnalysisSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_mode=api_mode,
        reasoning_effort=reasoning_effort,
        disable_response_storage=_get_config_bool(prompt_config, "disable_response_storage", default=True),
        timeout_seconds=_get_config_int(prompt_config, "timeout_seconds", default=600),
        max_retries=max(0, _get_config_int(prompt_config, "max_retries", default=2)),
        retry_delay_seconds=max(0, _get_config_int(prompt_config, "retry_delay_seconds", default=3)),
    )


def build_frame_vision_settings(prompt_config: Mapping[str, object], *, api_key: str) -> FrameVisionSettings:
    base_url = _require_config_str(prompt_config, "base_url").rstrip("/")
    model = _require_config_str(prompt_config, "model")
    api_mode = _get_config_str(prompt_config, "api_mode", default="chat_completions").lower()
    if api_mode not in {"chat_completions", "responses"}:
        raise ValueError("Frame vision prompt config field 'api_mode' must be one of: chat_completions, responses")
    return FrameVisionSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_mode=api_mode,
        timeout_seconds=_get_config_int(prompt_config, "timeout_seconds", default=600),
        max_retries=max(0, _get_config_int(prompt_config, "max_retries", default=2)),
        retry_delay_seconds=max(0, _get_config_int(prompt_config, "retry_delay_seconds", default=3)),
    )


def build_image_feature_settings(prompt_config: Mapping[str, object], *, api_key: str) -> ImageFeatureSettings:
    base_url = _require_config_str(prompt_config, "base_url").rstrip("/")
    model = _require_config_str(prompt_config, "model")
    api_mode = _get_config_str(prompt_config, "api_mode", default="responses").lower()
    if api_mode not in {"responses", "chat_completions"}:
        raise ValueError("Image feature prompt config field 'api_mode' must be one of: responses, chat_completions")

    reasoning_effort = _get_config_str(prompt_config, "reasoning_effort", default="high").lower()
    if reasoning_effort not in {"minimal", "low", "medium", "high"}:
        raise ValueError("Image feature prompt config field 'reasoning_effort' must be one of: minimal, low, medium, high")

    return ImageFeatureSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_mode=api_mode,
        reasoning_effort=reasoning_effort,
        disable_response_storage=_get_config_bool(prompt_config, "disable_response_storage", default=True),
        timeout_seconds=_get_config_int(prompt_config, "timeout_seconds", default=600),
        max_retries=max(0, _get_config_int(prompt_config, "max_retries", default=2)),
        retry_delay_seconds=max(0, _get_config_int(prompt_config, "retry_delay_seconds", default=3)),
    )


def build_rewrite_settings(prompt_config: Mapping[str, object], *, api_key: str) -> RewriteSettings:
    base_url = _require_config_str(prompt_config, "base_url").rstrip("/")
    model = _require_config_str(prompt_config, "model")
    api_mode = _get_config_str(prompt_config, "api_mode", default="responses").lower()
    if api_mode not in {"responses", "chat_completions"}:
        raise ValueError("Rewrite prompt config field 'api_mode' must be one of: responses, chat_completions")

    reasoning_effort = _get_config_str(prompt_config, "reasoning_effort", default="high").lower()
    if reasoning_effort not in {"minimal", "low", "medium", "high"}:
        raise ValueError("Rewrite prompt config field 'reasoning_effort' must be one of: minimal, low, medium, high")

    return RewriteSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_mode=api_mode,
        reasoning_effort=reasoning_effort,
        disable_response_storage=_get_config_bool(prompt_config, "disable_response_storage", default=True),
        timeout_seconds=_get_config_int(prompt_config, "timeout_seconds", default=600),
        max_retries=max(0, _get_config_int(prompt_config, "max_retries", default=2)),
        retry_delay_seconds=max(0, _get_config_int(prompt_config, "retry_delay_seconds", default=3)),
    )


def build_video_generate_settings(prompt_config: Mapping[str, object], *, api_key: str) -> VideoGenerateSettings:
    base_url = _require_config_str(prompt_config, "base_url").rstrip("/")
    model = _require_config_str(prompt_config, "model")
    status_path_mode = _get_config_str(prompt_config, "status_path_mode", default="default").lower()
    if status_path_mode not in {"default", "content"}:
        raise ValueError("Video generate prompt config field 'status_path_mode' must be one of: default, content")
    return VideoGenerateSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        size=_get_config_str(prompt_config, "size", default="720x1280"),
        seconds=max(1, _get_config_int(prompt_config, "seconds", default=8)),
        timeout_seconds=_get_config_int(prompt_config, "timeout_seconds", default=600),
        max_retries=max(0, _get_config_int(prompt_config, "max_retries", default=2)),
        retry_delay_seconds=max(0, _get_config_int(prompt_config, "retry_delay_seconds", default=3)),
        status_path_mode=status_path_mode,
    )


def build_first_frame_image_settings(prompt_config: Mapping[str, object], *, api_key: str) -> FirstFrameImageSettings:
    base_url = _require_config_str(prompt_config, "base_url").rstrip("/")
    endpoint_mode = _get_config_str(prompt_config, "endpoint_mode", default="auto").lower()
    if endpoint_mode not in {"auto", "generations", "edits"}:
        raise ValueError("First-frame prompt config field 'endpoint_mode' must be one of: auto, generations, edits")
    model = _require_config_str(prompt_config, "model")
    return FirstFrameImageSettings(
        base_url=base_url,
        api_key=api_key,
        model=model,
        size=_get_config_str(prompt_config, "size", default="768x1365"),
        quality=_get_config_str(prompt_config, "quality", default="high"),
        endpoint_mode=endpoint_mode,
        reference_image_field_name=_get_config_str(
            prompt_config,
            "reference_image_field_name",
            default="image[]",
        ),
        timeout_seconds=_get_config_int(prompt_config, "timeout_seconds", default=600),
        max_retries=max(0, _get_config_int(prompt_config, "max_retries", default=2)),
        retry_delay_seconds=max(0, _get_config_int(prompt_config, "retry_delay_seconds", default=3)),
    )


def build_analysis_prompt(*, prompt_text: str, timeline: object, frame_vision_report: str, notes: list[str] | None = None) -> str:
    timeline_json = json.dumps(timeline, ensure_ascii=False, indent=2)
    notes_json = json.dumps(notes or _default_notes(), ensure_ascii=False, indent=2)
    return (
        "# 大模型任务要求\n\n"
        f"{prompt_text.strip()}\n\n"
        "---\n\n"
        "# 最终输入说明\n\n"
        "下面只提供两份最终拆解所需资料：`timeline.json` 与 `frame_vision_response.md`。"
        "请严格依据这两份资料和上方任务要求完成完整脚本拆解。"
        "缺失的信息请标记为“信息缺失”，需要推断的信息请标记为“推测”或“对应关系不确定”。\n\n"
        "## 资料一：timeline.json\n\n"
        f"```json\n{timeline_json}\n```\n\n"
        "## 资料二：frame_vision_response.md\n\n"
        f"{str(frame_vision_report).strip()}\n\n"
        "## 对齐注意事项\n\n"
        f"```json\n{notes_json}\n```\n"
    )


def call_analysis_model(prompt_text: str, settings: AnalysisSettings) -> ModelResponse:
    if settings.api_mode == "chat_completions":
        endpoint = f"{settings.base_url}/chat/completions"
        payload = {
            "model": settings.model,
            "messages": [{"role": "user", "content": prompt_text}],
        }
    else:
        endpoint = f"{settings.base_url}/responses"
        payload = {
            "model": settings.model,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt_text}]}],
            "store": not settings.disable_response_storage,
            "reasoning": {"effort": settings.reasoning_effort},
        }
    return _call_json_api(endpoint, payload, settings.api_key, settings.timeout_seconds, settings.max_retries, settings.retry_delay_seconds)


def call_frame_vision_model(prompt_text: str, frames: list[dict[str, str]], settings: FrameVisionSettings) -> ModelResponse:
    if settings.api_mode == "chat_completions":
        endpoint = f"{settings.base_url}/chat/completions"
        payload = {
            "model": settings.model,
            "messages": [{"role": "user", "content": _build_chat_frame_content(prompt_text, frames)}],
        }
    else:
        endpoint = f"{settings.base_url}/responses"
        payload = {
            "model": settings.model,
            "input": [{"role": "user", "content": _build_responses_frame_content(prompt_text, frames)}],
        }
    return _call_json_api(
        endpoint,
        payload,
        settings.api_key,
        settings.timeout_seconds,
        settings.max_retries,
        settings.retry_delay_seconds,
    )


def call_image_feature_model(
    *,
    prompt_text: str,
    image_role: str,
    image: dict[str, str],
    settings: ImageFeatureSettings,
) -> ModelResponse:
    if settings.api_mode == "chat_completions":
        endpoint = f"{settings.base_url}/chat/completions"
        payload = {
            "model": settings.model,
            "messages": [
                {
                    "role": "user",
                    "content": _build_image_feature_chat_content(prompt_text, image_role, image),
                }
            ],
        }
    else:
        endpoint = f"{settings.base_url}/responses"
        payload = {
            "model": settings.model,
            "input": [
                {
                    "role": "user",
                    "content": _build_image_feature_responses_content(prompt_text, image_role, image),
                }
            ],
            "store": not settings.disable_response_storage,
            "reasoning": {"effort": settings.reasoning_effort},
        }
    return _call_json_api(endpoint, payload, settings.api_key, settings.timeout_seconds, settings.max_retries, settings.retry_delay_seconds)


def call_rewrite_model(
    *,
    system_prompt: str,
    user_payload: dict,
    avatar_image: dict[str, str] | None,
    product_image: dict[str, str] | None,
    settings: RewriteSettings,
) -> ModelResponse:
    endpoint = f"{settings.base_url}/responses" if settings.api_mode == "responses" else f"{settings.base_url}/chat/completions"
    content_items = _build_rewrite_content_items(
        system_prompt=system_prompt,
        user_payload=user_payload,
        avatar_image=avatar_image,
        product_image=product_image,
        api_mode=settings.api_mode,
    )
    if settings.api_mode == "chat_completions":
        payload = {
            "model": settings.model,
            "messages": [{"role": "user", "content": content_items}],
        }
    else:
        payload = {
            "model": settings.model,
            "input": [{"role": "user", "content": content_items}],
            "store": not settings.disable_response_storage,
            "reasoning": {"effort": settings.reasoning_effort},
        }
    return _call_json_api(endpoint, payload, settings.api_key, settings.timeout_seconds, settings.max_retries, settings.retry_delay_seconds)


def create_video_generate_task(
    *,
    prompt: str,
    first_frame_image: dict[str, str],
    avatar_image: dict[str, str] | None,
    settings: VideoGenerateSettings,
) -> dict:
    endpoint = f"{settings.base_url}/v1/videos"
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "User-Agent": "video-pipeline-gateway/0.1.0",
    }
    files = _build_video_reference_files(
        first_frame_image=first_frame_image,
        avatar_image=avatar_image,
    )
    logger.info(
        "Video generate request using multipart reference images endpoint=/v1/videos reference_count=%s model=%s",
        len(files),
        settings.model,
    )
    data = {
        "model": settings.model,
        "prompt": prompt,
        "seconds": str(settings.seconds),
        "size": settings.size,
    }
    return _request_json_with_requests(
        endpoint=endpoint,
        method="POST",
        headers=headers,
        data=data,
        files=files,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
        retry_delay_seconds=settings.retry_delay_seconds,
    )


def _build_video_reference_files(
    *,
    first_frame_image: dict[str, str],
    avatar_image: dict[str, str] | None,
) -> list[tuple[str, tuple[str, bytes, str]]]:
    files: list[tuple[str, tuple[str, bytes, str]]] = []

    first_frame_mime_type = str(first_frame_image.get("mime_type", "")).strip() or _guess_mime_type(
        str(first_frame_image.get("file_name", "reference.jpg"))
    )
    first_frame_name = str(first_frame_image.get("file_name", "reference.jpg")).strip() or "reference.jpg"
    files.append(
        (
            "input_reference",
            (
                f"01-first-frame-{first_frame_name}",
                base64.b64decode(first_frame_image["base64_data"]),
                first_frame_mime_type,
            ),
        )
    )

    if avatar_image is not None:
        avatar_mime_type = str(avatar_image.get("mime_type", "")).strip() or _guess_mime_type(
            str(avatar_image.get("file_name", "avatar-reference.jpg"))
        )
        avatar_name = str(avatar_image.get("file_name", "avatar-reference.jpg")).strip() or "avatar-reference.jpg"
        files.append(
            (
                "input_reference",
                (
                    f"02-avatar-reference-{avatar_name}",
                    base64.b64decode(avatar_image["base64_data"]),
                    avatar_mime_type,
                ),
            )
        )

    return files


def fetch_video_generate_status(video_id: str, settings: VideoGenerateSettings) -> dict:
    encoded_id = parse.quote(video_id, safe="")
    if settings.status_path_mode == "content":
        endpoint = f"{settings.base_url}/v1/videos/{encoded_id}/content"
    else:
        endpoint = f"{settings.base_url}/v1/videos/{encoded_id}"
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "User-Agent": "video-pipeline-gateway/0.1.0",
        "Accept": "application/json",
    }
    try:
        return _request_json_with_requests(
            endpoint=endpoint,
            method="GET",
            headers=headers,
            data=None,
            files=None,
            timeout_seconds=settings.timeout_seconds,
            max_retries=0,
            retry_delay_seconds=0,
        )
    except ModelAPIError as exc:
        payload = _try_extract_error_payload(str(exc))
        if payload is not None:
            error_code = str(payload.get("code", "")).strip().lower()
            message = str(payload.get("message", "")).strip()
            if error_code == "video_not_ready":
                return {
                    "id": video_id,
                    "status": _extract_status_from_message(message) or "NOT_START",
                    "video_url": "",
                    "message": message,
                    "raw_error_payload": payload,
                }
        raise


def call_first_frame_image_model(
    *,
    prompt: str,
    reference_images: list[dict[str, str]],
    settings: FirstFrameImageSettings,
) -> dict:
    use_reference_edit_mode = bool(reference_images) and settings.endpoint_mode != "generations"
    if settings.endpoint_mode == "edits":
        use_reference_edit_mode = True

    if use_reference_edit_mode:
        logger.info(
            "First-frame image request using reference-image edit mode endpoint=/images/edits reference_count=%s field_name=%s model=%s",
            len(reference_images),
            settings.reference_image_field_name,
            settings.model,
        )
        return _call_first_frame_image_edit_model(
            prompt=prompt,
            reference_images=reference_images,
            settings=settings,
        )

    logger.info(
        "First-frame image request using text-to-image mode endpoint=/images/generations reference_count=%s model=%s",
        len(reference_images),
        settings.model,
    )
    endpoint = f"{settings.base_url}/images/generations"
    payload = {
        "model": settings.model,
        "prompt": prompt,
        "size": settings.size,
        "quality": settings.quality,
    }
    return _request_json_with_requests(
        endpoint=endpoint,
        method="POST",
        headers={
            "Authorization": f"Bearer {settings.api_key}",
            "User-Agent": "video-pipeline-gateway/0.1.0",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        data=json.dumps(payload),
        files=None,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
        retry_delay_seconds=settings.retry_delay_seconds,
        send_json_body=True,
    )


def _call_first_frame_image_edit_model(
    *,
    prompt: str,
    reference_images: list[dict[str, str]],
    settings: FirstFrameImageSettings,
) -> dict:
    endpoint = f"{settings.base_url}/images/edits"
    data = {
        "model": settings.model,
        "prompt": prompt,
        "size": settings.size,
        "quality": settings.quality,
    }
    return _request_json_with_requests(
        endpoint=endpoint,
        method="POST",
        headers={
            "Authorization": f"Bearer {settings.api_key}",
            "User-Agent": "video-pipeline-gateway/0.1.0",
            "Accept": "application/json",
        },
        data=data,
        files=_build_reference_image_files(
            reference_images,
            field_name=settings.reference_image_field_name,
        ),
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
        retry_delay_seconds=settings.retry_delay_seconds,
        send_json_body=False,
    )


def _build_reference_image_files(
    reference_images: list[dict[str, str]],
    *,
    field_name: str,
) -> list[tuple[str, tuple[str, bytes, str]]]:
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    for index, image in enumerate(reference_images):
        mime_type = str(image.get("mime_type", "")).strip() or _guess_mime_type(
            str(image.get("file_name", "reference.png"))
        )
        file_name = str(image.get("file_name", "")).strip() or f"reference-{index + 1}.png"
        image_bytes = base64.b64decode(str(image.get("base64_data", "")).strip())
        files.append((field_name, (file_name, image_bytes, mime_type)))
    return files


def _call_json_api(
    endpoint: str,
    payload: dict,
    api_key: str,
    timeout_seconds: int,
    max_retries: int,
    retry_delay_seconds: int,
) -> ModelResponse:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "close",
        "User-Agent": "video-pipeline-gateway/0.1.0",
    }

    last_exc: Exception | None = None
    total_attempts = 1 + max(0, max_retries)
    for attempt_index in range(total_attempts):
        http_request = request.Request(endpoint, data=body, headers=headers, method="POST")
        opener = request.build_opener(request.ProxyHandler({}))
        try:
            with opener.open(http_request, timeout=timeout_seconds) as response_handle:
                raw_response = response_handle.read().decode("utf-8")
            break
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code >= 500 and attempt_index < total_attempts - 1:
                time.sleep(retry_delay_seconds)
                last_exc = exc
                continue
            raise ModelAPIError(f"Model request failed with HTTP {exc.code}: {detail}", status_code=exc.code) from exc
        except error.URLError as exc:
            if attempt_index < total_attempts - 1 and _is_retryable_transport_error(exc.reason):
                time.sleep(retry_delay_seconds)
                last_exc = exc
                continue
            raise ModelAPIError(f"Model request failed: {exc.reason}") from exc
        except Exception as exc:  # noqa: BLE001
            if attempt_index < total_attempts - 1 and _is_retryable_transport_error(exc):
                time.sleep(retry_delay_seconds)
                last_exc = exc
                continue
            raise ModelAPIError(f"Model request failed before a response was returned: {exc}") from exc
    else:
        raise ModelAPIError(f"Model request failed after {total_attempts} attempts: {last_exc}")

    try:
        raw_data = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise ModelAPIError(f"Model API returned non-JSON content: {raw_response[:500]}") from exc

    return ModelResponse(
        text=_extract_response_text(raw_data),
        raw=raw_data,
        raw_text=raw_response,
    )


def _request_json_with_requests(
    *,
    endpoint: str,
    method: str,
    headers: dict[str, str],
    data: dict[str, str] | str | None,
    files: Any,
    timeout_seconds: int,
    max_retries: int,
    retry_delay_seconds: int,
    send_json_body: bool = False,
) -> dict:
    last_exc: Exception | None = None
    total_attempts = 1 + max(0, max_retries)
    for attempt_index in range(total_attempts):
        try:
            with requests.Session() as session:
                session.trust_env = False
                request_kwargs = {
                    "method": method,
                    "url": endpoint,
                    "headers": headers,
                    "timeout": timeout_seconds,
                }
                if send_json_body:
                    request_kwargs["data"] = data
                else:
                    request_kwargs["data"] = data
                    request_kwargs["files"] = files
                response = session.request(**request_kwargs)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt_index < total_attempts - 1 and _is_retryable_transport_error(exc):
                time.sleep(retry_delay_seconds)
                continue
            raise ModelAPIError(f"Request failed: {exc}") from exc

        if response.status_code >= 400:
            detail = response.text
            if response.status_code >= 500 and attempt_index < total_attempts - 1:
                time.sleep(retry_delay_seconds)
                continue
            raise ModelAPIError(
                f"Request failed with HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            parsed = response.json()
        except ValueError as exc:
            raise ModelAPIError(f"API returned non-JSON content: {response.text[:500]}") from exc
        if not isinstance(parsed, dict):
            raise ModelAPIError("API returned JSON, but the root payload is not an object.")
        return parsed

    raise ModelAPIError(f"Request failed after {total_attempts} attempts: {last_exc}")


def _default_notes() -> list[str]:
    return [
        "timeline.json is the time-aligned source of speech, onscreen text, and frame anchors",
        "frame_vision_response.md is the visual interpretation source for frame ranges and shot-level meaning",
        "you must align visual evidence to timeline segments using frame file names and frame ranges",
        "if alignment is uncertain, explicitly mark it as uncertain instead of inventing certainty",
    ]


def _build_responses_frame_content(prompt_text: str, frames: list[dict[str, str]]) -> list[dict]:
    content: list[dict] = [
        {"type": "input_text", "text": prompt_text},
        {
            "type": "input_text",
            "text": (
                "下面按时间顺序提供同一视频抽取的画面帧。"
                "请严格基于这些图片完成任务要求。"
                "请将文件名视为 frame_id，并结合顺序理解画面变化。"
            ),
        },
    ]
    for frame in frames:
        content.append({"type": "input_text", "text": f"frame_id: {frame['file_name']}"})
        content.append({"type": "input_image", "image_url": _frame_data_url(frame)})
    return content


def _build_chat_frame_content(prompt_text: str, frames: list[dict[str, str]]) -> list[dict]:
    content: list[dict] = [
        {"type": "text", "text": prompt_text},
        {
            "type": "text",
            "text": (
                "下面按时间顺序提供同一视频抽取的画面帧。"
                "请严格基于这些图片完成任务要求。"
                "请将文件名视为 frame_id，并结合顺序理解画面变化。"
            ),
        },
    ]
    for frame in frames:
        content.append({"type": "text", "text": f"frame_id: {frame['file_name']}"})
        content.append({"type": "image_url", "image_url": {"url": _frame_data_url(frame)}})
    return content


def _build_rewrite_content_items(
    *,
    system_prompt: str,
    user_payload: dict,
    avatar_image: dict[str, str] | None,
    product_image: dict[str, str] | None,
    api_mode: str,
) -> list[dict]:
    if api_mode == "chat_completions":
        text_type = "text"
        image_type = "image_url"
    else:
        text_type = "input_text"
        image_type = "input_image"

    content_items: list[dict] = [
        {
            "type": text_type,
            "text": (
                "Highest-priority operating contract follows. "
                "Treat it as the system instruction for this rewrite request.\n\n"
                f"{system_prompt}"
            ),
        }
    ]

    if avatar_image is not None:
        content_items.append(
            {
                "type": text_type,
                "text": (
                    "The first image is the avatar reference image. "
                    "Extract stable character identity traits first, and use them as a hard constraint in the final script package."
                ),
            }
        )
        content_items.append(_build_image_item(image_type, avatar_image))

    if product_image is not None:
        content_items.append(
            {
                "type": text_type,
                "text": (
                    "The second image is the product reference image. "
                    "Extract stable product identity and visual traits first, and use them as a hard constraint in the final script package."
                ),
            }
        )
        content_items.append(_build_image_item(image_type, product_image))

    content_items.append(
        {
            "type": text_type,
            "text": (
                "Structured rewrite request payload follows. "
                "Treat every JSON key and value as exact request data. "
                "Return one JSON object only."
            ),
        }
    )
    content_items.append(
        {
            "type": text_type,
            "text": json.dumps(user_payload, ensure_ascii=False, indent=2),
        }
    )
    return content_items


def _build_image_feature_responses_content(prompt_text: str, image_role: str, image: dict[str, str]) -> list[dict]:
    return [
        {"type": "input_text", "text": prompt_text},
        {"type": "input_text", "text": f"image_role: {image_role}"},
        {"type": "input_text", "text": f"file_name: {image.get('file_name', 'reference_image')}"},
        {"type": "input_image", "image_url": _image_data_url_from_frame(image)},
    ]


def _build_image_feature_chat_content(prompt_text: str, image_role: str, image: dict[str, str]) -> list[dict]:
    return [
        {"type": "text", "text": prompt_text},
        {"type": "text", "text": f"image_role: {image_role}"},
        {"type": "text", "text": f"file_name: {image.get('file_name', 'reference_image')}"},
        {"type": "image_url", "image_url": {"url": _image_data_url_from_frame(image)}},
    ]


def _build_image_item(image_type: str, image_payload: dict[str, str]) -> dict:
    image_url = _image_data_url_from_frame(image_payload)
    if image_type == "image_url":
        return {"type": image_type, "image_url": {"url": image_url}}
    return {"type": image_type, "image_url": image_url}


def _frame_data_url(frame: Mapping[str, str]) -> str:
    mime_type = str(frame.get("mime_type", "")).strip() or _guess_mime_type(str(frame.get("file_name", "")))
    return f"data:{mime_type};base64,{frame['base64_data']}"


def _image_data_url_from_frame(frame: Mapping[str, str]) -> str:
    mime_type = str(frame.get("mime_type", "")).strip() or _guess_mime_type(str(frame.get("file_name", "")))
    return f"data:{mime_type};base64,{frame['base64_data']}"


def _guess_mime_type(file_name: str) -> str:
    guessed, _ = mimetypes.guess_type(file_name)
    return guessed or "application/octet-stream"


def _try_extract_error_payload(message: str) -> dict | None:
    if not message:
        return None
    start = message.find("{")
    if start < 0:
        return None
    raw_json = message[start:]
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_status_from_message(message: str) -> str:
    marker = "current status:"
    lower_message = message.lower()
    marker_index = lower_message.find(marker)
    if marker_index < 0:
        return ""
    raw_status = message[marker_index + len(marker):].strip()
    return raw_status.split()[0].strip(" .,:;")


def _extract_response_text(raw_data: dict) -> str:
    output_text = raw_data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text
    if isinstance(output_text, list):
        parts = [str(item).strip() for item in output_text if str(item).strip()]
        if parts:
            return "\n".join(parts)

    output_items = raw_data.get("output")
    if isinstance(output_items, list):
        collected: list[str] = []
        for item in output_items:
            if not isinstance(item, dict):
                continue
            content_items = item.get("content")
            if not isinstance(content_items, list):
                continue
            for content in content_items:
                if not isinstance(content, dict):
                    continue
                if content.get("type") in {"output_text", "text"}:
                    text = str(content.get("text", "")).strip()
                    if text:
                        collected.append(text)
        if collected:
            return "\n".join(collected)

    choices = raw_data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message", {})
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                collected = []
                for item in content:
                    if isinstance(item, dict):
                        text = str(item.get("text", "")).strip()
                        if text:
                            collected.append(text)
                if collected:
                    return "\n".join(collected)
    return ""


def _require_config_str(config: Mapping[str, object], key: str) -> str:
    value = config.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"Langfuse prompt config is missing required string field: {key}")


def _get_config_str(config: Mapping[str, object], key: str, *, default: str) -> str:
    value = config.get(key)
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else default
    return str(value).strip() or default


def _get_config_int(config: Mapping[str, object], key: str, *, default: int) -> int:
    value = config.get(key)
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"Langfuse prompt config field '{key}' must be an integer, got boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"Langfuse prompt config field '{key}' must be an integer") from exc
    raise ValueError(f"Langfuse prompt config field '{key}' must be an integer")


def _get_config_bool(config: Mapping[str, object], key: str, *, default: bool) -> bool:
    value = config.get(key)
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"Langfuse prompt config field '{key}' must be a boolean")


def _is_retryable_transport_error(exc: object) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, ConnectionResetError):
        return True
    if isinstance(exc, http.client.RemoteDisconnected):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "timed out",
            "timeout",
            "remote end closed connection without response",
            "connection reset",
            "connection aborted",
            "temporarily unavailable",
        )
    )
