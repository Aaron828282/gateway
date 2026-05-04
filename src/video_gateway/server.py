from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .config import (
    load_analysis_api_key,
    load_image_feature_api_key,
    load_first_frame_api_key,
    load_frame_vision_api_key,
    load_gateway_server_settings,
    load_rewrite_api_key,
    load_video_generate_api_key,
)
from .database import (
    TeamRecord,
    count_requests_since,
    current_day_window,
    current_minute_window,
    get_team_by_credentials,
    init_db,
    is_team_expired,
    log_request,
)
from .langfuse_prompt_provider import (
    PromptProviderError,
    fetch_analysis_prompt,
    fetch_image_feature_prompt,
    fetch_first_frame_prompt,
    fetch_frame_vision_prompt,
    fetch_rewrite_prompt,
    fetch_video_generate_prompt,
)
from .model_api import (
    ModelAPIError,
    build_analysis_prompt,
    build_analysis_settings,
    build_image_feature_settings,
    build_first_frame_image_settings,
    build_frame_vision_settings,
    build_rewrite_settings,
    build_video_generate_settings,
    call_analysis_model,
    call_image_feature_model,
    call_first_frame_image_model,
    call_frame_vision_model,
    call_rewrite_model,
    create_video_generate_task,
    fetch_video_generate_status,
)
from .security import verify_secret


logger = logging.getLogger("uvicorn.error")


class FrameItem(BaseModel):
    file_name: str
    mime_type: str = ""
    base64_data: str


class FrameVisionPayload(BaseModel):
    frames: list[FrameItem] = Field(default_factory=list)
    debug: bool = False


class ScriptAnalysisPayload(BaseModel):
    timeline: Any
    frame_vision_report: str
    notes: list[str] = Field(default_factory=list)
    debug: bool = False


class ReferenceImageItem(BaseModel):
    file_name: str
    mime_type: str = ""
    base64_data: str


class RewriteScriptPayload(BaseModel):
    user_payload: dict
    avatar_feature_report: dict | None = None
    product_feature_report: dict | None = None
    debug: bool = False


class ImageFeaturePayload(BaseModel):
    image_role: str
    image: ReferenceImageItem
    debug: bool = False


class FirstFrameImagePayload(BaseModel):
    shot_id: str
    prompt: str
    avatar_image: ReferenceImageItem | None = None
    product_image: ReferenceImageItem | None = None
    debug: bool = False


class VideoGeneratePayload(BaseModel):
    shot_id: str
    prompt: str
    first_frame_image: ReferenceImageItem
    avatar_image: ReferenceImageItem | None = None
    debug: bool = False


def create_app(env_path: Path | None = None) -> FastAPI:
    settings = load_gateway_server_settings(env_path)
    init_db(settings.database_path)

    app = FastAPI(title="Video Pipeline Gateway", version="0.1.0")
    app.state.env_path = env_path
    app.state.database_path = settings.database_path

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/v1/frame-vision")
    def frame_vision(
        payload: FrameVisionPayload,
        x_team_id: str = Header(default=""),
        x_client_id: str = Header(default=""),
        x_client_secret: str = Header(default=""),
    ) -> dict:
        endpoint_name = "frame-vision"
        request_started = time.perf_counter()
        team = _authenticate(app, x_team_id, x_client_id, x_client_secret)
        request_units = len(payload.frames)

        try:
            managed_prompt = fetch_frame_vision_prompt(app.state.env_path)
            settings_obj = build_frame_vision_settings(
                managed_prompt.config,
                api_key=load_frame_vision_api_key(app.state.env_path),
            )
            _authorize_request(
                app,
                team,
                endpoint_name=endpoint_name,
                prompt_label=managed_prompt.label,
                model_name=settings_obj.model,
                request_units=request_units,
                debug=payload.debug,
                max_duration_seconds=None,
            )
            if not payload.frames:
                raise HTTPException(status_code=400, detail="No frames were provided.")
            if team.max_frame_count <= 0 or request_units > team.max_frame_count:
                raise HTTPException(status_code=400, detail=f"Frame count exceeds allowed limit: {team.max_frame_count}")

            frame_entries: list[tuple[str, Any]] = [("frames", [frame.model_dump() for frame in payload.frames])]
            frame_entries.extend((f"frames[{index}]", frame.model_dump()) for index, frame in enumerate(payload.frames))
            _log_request_materials(endpoint_name, team.team_id, frame_entries)

            response = call_frame_vision_model(
                managed_prompt.text,
                [frame.model_dump() for frame in payload.frames],
                settings_obj,
            )
            duration_seconds = time.perf_counter() - request_started
            log_request(
                app.state.database_path,
                team_id=team.team_id,
                endpoint=endpoint_name,
                status_code=200,
                success=True,
                model_name=settings_obj.model,
                prompt_name=managed_prompt.name,
                request_units=request_units,
                duration_seconds=duration_seconds,
                metadata={"prompt_label": managed_prompt.label},
            )
            return _build_text_result_payload(
                response,
                meta={
                    "team_id": team.team_id,
                    "prompt_name": managed_prompt.name,
                    "prompt_label": managed_prompt.label,
                    "prompt_version": managed_prompt.version,
                    "prompt_config": managed_prompt.config,
                    "model": settings_obj.model,
                    "api_mode": settings_obj.api_mode,
                    "image_count": request_units,
                },
                include_debug=payload.debug,
            )
        except HTTPException as exc:
            _log_gateway_failure(app, team, endpoint_name, exc.status_code, str(exc.detail), request_units)
            raise
        except (PromptProviderError, ModelAPIError, ValueError) as exc:
            http_status = _gateway_http_status_for_error(exc)
            _log_gateway_failure(app, team, endpoint_name, http_status, str(exc), request_units)
            raise HTTPException(status_code=http_status, detail=str(exc)) from exc

    @app.post("/v1/script-analysis")
    def script_analysis(
        payload: ScriptAnalysisPayload,
        x_team_id: str = Header(default=""),
        x_client_id: str = Header(default=""),
        x_client_secret: str = Header(default=""),
    ) -> dict:
        endpoint_name = "script-analysis"
        request_started = time.perf_counter()
        team = _authenticate(app, x_team_id, x_client_id, x_client_secret)
        request_units = 1
        derived_duration = _estimate_timeline_duration(payload.timeline)

        try:
            managed_prompt = fetch_analysis_prompt(app.state.env_path)
            settings_obj = build_analysis_settings(
                managed_prompt.config,
                api_key=load_analysis_api_key(app.state.env_path),
            )
            _authorize_request(
                app,
                team,
                endpoint_name=endpoint_name,
                prompt_label=managed_prompt.label,
                model_name=settings_obj.model,
                request_units=request_units,
                debug=payload.debug,
                max_duration_seconds=derived_duration,
            )
            prompt_text = build_analysis_prompt(
                prompt_text=managed_prompt.text,
                timeline=payload.timeline,
                frame_vision_report=payload.frame_vision_report,
                notes=payload.notes,
            )
            analysis_entries: list[tuple[str, Any]] = [
                ("timeline", payload.timeline),
                ("frame_vision_report", payload.frame_vision_report),
                ("notes", payload.notes),
            ]
            analysis_entries.extend((f"notes[{index}]", note) for index, note in enumerate(payload.notes))
            _log_request_materials(endpoint_name, team.team_id, analysis_entries)
            response = call_analysis_model(prompt_text, settings_obj)
            duration_seconds = time.perf_counter() - request_started
            log_request(
                app.state.database_path,
                team_id=team.team_id,
                endpoint=endpoint_name,
                status_code=200,
                success=True,
                model_name=settings_obj.model,
                prompt_name=managed_prompt.name,
                request_units=request_units,
                duration_seconds=duration_seconds,
                metadata={"prompt_label": managed_prompt.label, "derived_duration": derived_duration},
            )
            return _build_text_result_payload(
                response,
                meta={
                    "team_id": team.team_id,
                    "prompt_name": managed_prompt.name,
                    "prompt_label": managed_prompt.label,
                    "prompt_version": managed_prompt.version,
                    "prompt_config": managed_prompt.config,
                    "model": settings_obj.model,
                    "api_mode": settings_obj.api_mode,
                    "reasoning_effort": settings_obj.reasoning_effort,
                    "derived_duration_seconds": derived_duration,
                },
                include_debug=payload.debug,
            )
        except HTTPException as exc:
            _log_gateway_failure(app, team, endpoint_name, exc.status_code, str(exc.detail), request_units)
            raise
        except (PromptProviderError, ModelAPIError, ValueError) as exc:
            http_status = _gateway_http_status_for_error(exc)
            _log_gateway_failure(app, team, endpoint_name, http_status, str(exc), request_units)
            raise HTTPException(status_code=http_status, detail=str(exc)) from exc

    @app.post("/v1/rewrite-script")
    def rewrite_script(
        payload: RewriteScriptPayload,
        x_team_id: str = Header(default=""),
        x_client_id: str = Header(default=""),
        x_client_secret: str = Header(default=""),
    ) -> dict:
        endpoint_name = "rewrite-script"
        request_started = time.perf_counter()
        team = _authenticate(app, x_team_id, x_client_id, x_client_secret)
        request_units = 1

        try:
            managed_prompt = fetch_rewrite_prompt(app.state.env_path)
            settings_obj = build_rewrite_settings(
                managed_prompt.config,
                api_key=load_rewrite_api_key(app.state.env_path),
            )
            _authorize_request(
                app,
                team,
                endpoint_name=endpoint_name,
                prompt_label=managed_prompt.label,
                model_name=settings_obj.model,
                request_units=request_units,
                debug=payload.debug,
                max_duration_seconds=_extract_rewrite_duration(payload.user_payload),
            )
            rewrite_entries = [("user_payload", payload.user_payload)]
            rewrite_entries.extend(_build_rewrite_material_entries(payload))
            _log_request_materials(endpoint_name, team.team_id, rewrite_entries)
            response = call_rewrite_model(
                system_prompt=managed_prompt.text,
                user_payload=payload.user_payload,
                avatar_image=None,
                product_image=None,
                settings=settings_obj,
            )
            duration_seconds = time.perf_counter() - request_started
            log_request(
                app.state.database_path,
                team_id=team.team_id,
                endpoint=endpoint_name,
                status_code=200,
                success=True,
                model_name=settings_obj.model,
                prompt_name=managed_prompt.name,
                request_units=request_units,
                duration_seconds=duration_seconds,
                metadata={"prompt_label": managed_prompt.label},
            )
            return _build_text_result_payload(
                response,
                meta={
                    "team_id": team.team_id,
                    "prompt_name": managed_prompt.name,
                    "prompt_label": managed_prompt.label,
                    "prompt_version": managed_prompt.version,
                    "prompt_config": managed_prompt.config,
                    "model": settings_obj.model,
                    "api_mode": settings_obj.api_mode,
                    "reasoning_effort": settings_obj.reasoning_effort,
                },
                include_debug=payload.debug,
            )
        except HTTPException as exc:
            _log_gateway_failure(app, team, endpoint_name, exc.status_code, str(exc.detail), request_units)
            raise
        except (PromptProviderError, ModelAPIError, ValueError) as exc:
            http_status = _gateway_http_status_for_error(exc)
            _log_gateway_failure(app, team, endpoint_name, http_status, str(exc), request_units)
            raise HTTPException(status_code=http_status, detail=str(exc)) from exc

    @app.post("/v1/image-feature-extract")
    def image_feature_extract(
        payload: ImageFeaturePayload,
        x_team_id: str = Header(default=""),
        x_client_id: str = Header(default=""),
        x_client_secret: str = Header(default=""),
    ) -> dict:
        endpoint_name = "image-feature-extract"
        request_started = time.perf_counter()
        team = _authenticate(app, x_team_id, x_client_id, x_client_secret)
        request_units = 1

        try:
            managed_prompt = fetch_image_feature_prompt(app.state.env_path)
            settings_obj = build_image_feature_settings(
                managed_prompt.config,
                api_key=load_image_feature_api_key(app.state.env_path),
            )
            _authorize_request(
                app,
                team,
                endpoint_name=endpoint_name,
                prompt_label=managed_prompt.label,
                model_name=settings_obj.model,
                request_units=request_units,
                debug=payload.debug,
                max_duration_seconds=None,
            )
            _log_request_materials(
                endpoint_name,
                team.team_id,
                [
                    ("image_role", payload.image_role),
                    ("image", payload.image.model_dump()),
                ],
            )
            response = call_image_feature_model(
                prompt_text=managed_prompt.text,
                image_role=payload.image_role,
                image=payload.image.model_dump(),
                settings=settings_obj,
            )
            duration_seconds = time.perf_counter() - request_started
            log_request(
                app.state.database_path,
                team_id=team.team_id,
                endpoint=endpoint_name,
                status_code=200,
                success=True,
                model_name=settings_obj.model,
                prompt_name=managed_prompt.name,
                request_units=request_units,
                duration_seconds=duration_seconds,
                metadata={"prompt_label": managed_prompt.label, "image_role": payload.image_role},
            )
            return _build_text_result_payload(
                response,
                meta={
                    "team_id": team.team_id,
                    "prompt_name": managed_prompt.name,
                    "prompt_label": managed_prompt.label,
                    "prompt_version": managed_prompt.version,
                    "prompt_config": managed_prompt.config,
                    "model": settings_obj.model,
                    "api_mode": settings_obj.api_mode,
                    "image_role": payload.image_role,
                },
                include_debug=payload.debug,
            )
        except HTTPException as exc:
            _log_gateway_failure(app, team, endpoint_name, exc.status_code, str(exc.detail), request_units)
            raise
        except (PromptProviderError, ModelAPIError, ValueError) as exc:
            http_status = _gateway_http_status_for_error(exc)
            _log_gateway_failure(app, team, endpoint_name, http_status, str(exc), request_units)
            raise HTTPException(status_code=http_status, detail=str(exc)) from exc

    @app.post("/v1/first-frame-image")
    def first_frame_image(
        payload: FirstFrameImagePayload,
        x_team_id: str = Header(default=""),
        x_client_id: str = Header(default=""),
        x_client_secret: str = Header(default=""),
    ) -> dict:
        endpoint_name = "first-frame-image"
        request_started = time.perf_counter()
        team = _authenticate(app, x_team_id, x_client_id, x_client_secret)
        request_units = 1

        try:
            managed_prompt = fetch_first_frame_prompt(app.state.env_path)
            settings_obj = build_first_frame_image_settings(
                managed_prompt.config,
                api_key=load_first_frame_api_key(app.state.env_path),
            )
            _authorize_request(
                app,
                team,
                endpoint_name=endpoint_name,
                prompt_label=managed_prompt.label,
                model_name=settings_obj.model,
                request_units=request_units,
                debug=payload.debug,
                max_duration_seconds=None,
            )
            reference_images = []
            if payload.avatar_image is not None:
                reference_images.append(payload.avatar_image.model_dump())
            if payload.product_image is not None:
                reference_images.append(payload.product_image.model_dump())
            first_frame_entries: list[tuple[str, Any]] = [
                ("shot_id", payload.shot_id),
                ("prompt", payload.prompt),
            ]
            if payload.avatar_image is not None:
                first_frame_entries.append(("avatar_image", payload.avatar_image.model_dump()))
            if payload.product_image is not None:
                first_frame_entries.append(("product_image", payload.product_image.model_dump()))
            _log_request_materials(endpoint_name, team.team_id, first_frame_entries)
            provider_response = call_first_frame_image_model(
                prompt=_build_first_frame_generation_prompt(
                    system_prompt=managed_prompt.text,
                    shot_prompt=payload.prompt,
                    has_avatar_image=payload.avatar_image is not None,
                    has_product_image=payload.product_image is not None,
                ),
                reference_images=reference_images,
                settings=settings_obj,
            )
            duration_seconds = time.perf_counter() - request_started
            log_request(
                app.state.database_path,
                team_id=team.team_id,
                endpoint=endpoint_name,
                status_code=200,
                success=True,
                model_name=settings_obj.model,
                prompt_name=managed_prompt.name,
                request_units=request_units,
                duration_seconds=duration_seconds,
                metadata={"prompt_label": managed_prompt.label, "shot_id": payload.shot_id},
            )
            return {
                "shot_id": payload.shot_id,
                "provider_response": provider_response,
                "meta": {
                    "team_id": team.team_id,
                    "prompt_name": managed_prompt.name,
                    "prompt_label": managed_prompt.label,
                    "prompt_version": managed_prompt.version,
                    "prompt_config": managed_prompt.config,
                    "model": settings_obj.model,
                    "size": settings_obj.size,
                    "quality": settings_obj.quality,
                },
            }
        except HTTPException as exc:
            _log_gateway_failure(app, team, endpoint_name, exc.status_code, str(exc.detail), request_units)
            raise
        except (PromptProviderError, ModelAPIError, ValueError) as exc:
            http_status = _gateway_http_status_for_error(exc)
            _log_gateway_failure(app, team, endpoint_name, http_status, str(exc), request_units)
            raise HTTPException(status_code=http_status, detail=str(exc)) from exc

    @app.post("/v1/video-generate")
    def video_generate(
        payload: VideoGeneratePayload,
        x_team_id: str = Header(default=""),
        x_client_id: str = Header(default=""),
        x_client_secret: str = Header(default=""),
    ) -> dict:
        endpoint_name = "video-generate"
        request_started = time.perf_counter()
        team = _authenticate(app, x_team_id, x_client_id, x_client_secret)
        request_units = 1

        try:
            managed_prompt = fetch_video_generate_prompt(app.state.env_path)
            settings_obj = build_video_generate_settings(
                managed_prompt.config,
                api_key=load_video_generate_api_key(app.state.env_path),
            )
            _authorize_request(
                app,
                team,
                endpoint_name=endpoint_name,
                prompt_label=managed_prompt.label,
                model_name=settings_obj.model,
                request_units=request_units,
                debug=payload.debug,
                max_duration_seconds=float(settings_obj.seconds),
            )
            _log_request_materials(
                endpoint_name,
                team.team_id,
                [
                    ("shot_id", payload.shot_id),
                    ("prompt", payload.prompt),
                    ("first_frame_image", payload.first_frame_image.model_dump()),
                    *(
                        [("avatar_image", payload.avatar_image.model_dump())]
                        if payload.avatar_image is not None
                        else []
                    ),
                ],
            )
            provider_response = create_video_generate_task(
                prompt=_build_video_generation_prompt(
                    system_prompt=managed_prompt.text,
                    shot_prompt=payload.prompt,
                    has_avatar_image=payload.avatar_image is not None,
                ),
                first_frame_image=payload.first_frame_image.model_dump(),
                avatar_image=(
                    payload.avatar_image.model_dump()
                    if payload.avatar_image is not None
                    else None
                ),
                settings=settings_obj,
            )
            duration_seconds = time.perf_counter() - request_started
            log_request(
                app.state.database_path,
                team_id=team.team_id,
                endpoint=endpoint_name,
                status_code=200,
                success=True,
                model_name=settings_obj.model,
                prompt_name=managed_prompt.name,
                request_units=request_units,
                duration_seconds=duration_seconds,
                metadata={"prompt_label": managed_prompt.label, "shot_id": payload.shot_id},
            )
            return {
                "shot_id": payload.shot_id,
                "provider_response": provider_response,
                "meta": {
                    "team_id": team.team_id,
                    "prompt_name": managed_prompt.name,
                    "prompt_label": managed_prompt.label,
                    "prompt_version": managed_prompt.version,
                    "prompt_config": managed_prompt.config,
                    "model": settings_obj.model,
                    "seconds": settings_obj.seconds,
                    "size": settings_obj.size,
                    "status_path_mode": settings_obj.status_path_mode,
                },
            }
        except HTTPException as exc:
            _log_gateway_failure(app, team, endpoint_name, exc.status_code, str(exc.detail), request_units)
            raise
        except (PromptProviderError, ModelAPIError, ValueError) as exc:
            http_status = _gateway_http_status_for_error(exc)
            _log_gateway_failure(app, team, endpoint_name, http_status, str(exc), request_units)
            raise HTTPException(status_code=http_status, detail=str(exc)) from exc

    @app.get("/v1/video-generate/{video_id}")
    def video_generate_status(
        video_id: str,
        x_team_id: str = Header(default=""),
        x_client_id: str = Header(default=""),
        x_client_secret: str = Header(default=""),
    ) -> dict:
        endpoint_name = "video-generate"
        team = _authenticate(app, x_team_id, x_client_id, x_client_secret)

        try:
            managed_prompt = fetch_video_generate_prompt(app.state.env_path)
            settings_obj = build_video_generate_settings(
                managed_prompt.config,
                api_key=load_video_generate_api_key(app.state.env_path),
            )
            _authorize_request(
                app,
                team,
                endpoint_name=endpoint_name,
                prompt_label=managed_prompt.label,
                model_name=settings_obj.model,
                request_units=0,
                debug=False,
                max_duration_seconds=float(settings_obj.seconds),
            )
            provider_response = fetch_video_generate_status(video_id, settings_obj)
            return {
                "video_id": video_id,
                "provider_response": provider_response,
                "meta": {
                    "team_id": team.team_id,
                    "prompt_name": managed_prompt.name,
                    "prompt_label": managed_prompt.label,
                    "prompt_version": managed_prompt.version,
                    "prompt_config": managed_prompt.config,
                    "model": settings_obj.model,
                    "status_path_mode": settings_obj.status_path_mode,
                },
            }
        except HTTPException:
            raise
        except (PromptProviderError, ModelAPIError, ValueError) as exc:
            raise HTTPException(status_code=_gateway_http_status_for_error(exc), detail=str(exc)) from exc

    return app


def _build_first_frame_generation_prompt(
    *,
    system_prompt: str,
    shot_prompt: str,
    has_avatar_image: bool,
    has_product_image: bool,
) -> str:
    reference_notes: list[str] = []
    if has_avatar_image and has_product_image:
        reference_notes.append(
            "Reference image order is fixed: image 1 is the avatar reference, image 2 is the product reference."
        )
    elif has_avatar_image:
        reference_notes.append("Reference image order is fixed: image 1 is the avatar reference.")
    elif has_product_image:
        reference_notes.append("Reference image order is fixed: image 1 is the product reference.")

    if has_avatar_image:
        reference_notes.append(
            "Never change the avatar's facial identity, age impression, skin tone, hairstyle, visible styling, or presenter look."
        )
    if has_product_image:
        reference_notes.append(
            "Never change the product's packaging silhouette, proportions, colors, label layout, or visible front-pack text."
        )

    reference_section = ""
    if reference_notes:
        reference_section = "# Reference Image Contract\n" + "\n".join(
            f"- {note}" for note in reference_notes
        )

    parts = [system_prompt.strip()]
    if reference_section:
        parts.append(reference_section)
    parts.append(f"# First Frame Prompt\n{shot_prompt.strip()}")
    return "\n\n".join(part for part in parts if part)


def _build_video_generation_prompt(
    *,
    system_prompt: str,
    shot_prompt: str,
    has_avatar_image: bool,
) -> str:
    reference_notes = [
        "Reference image order is fixed: image 1 is the first-frame reference image."
    ]
    reference_notes.append(
        "Image 1 is the hard opening frame and the hard scene, composition, wardrobe, and lighting anchor."
    )
    if has_avatar_image:
        reference_notes.append(
            "Reference image order is fixed: image 2 is the avatar identity reference image."
        )
        reference_notes.append(
            "If a person appears later in the shot but is absent, cropped, obscured, or visually unclear in image 1, image 2 is the only authority for facial identity, age impression, skin tone, hairstyle, and visible presenter styling."
        )
        reference_notes.append(
            "Never invent a different person when image 2 is provided."
        )

    parts = [system_prompt.strip()]
    if reference_notes:
        parts.append(
            "# Reference Image Contract\n"
            + "\n".join(f"- {note}" for note in reference_notes)
        )
    parts.append(f"# Shot Video Prompt\n{shot_prompt.strip()}")
    return "\n\n".join(part for part in parts if part)


def _authenticate(app: FastAPI, team_id: str, client_id: str, client_secret: str) -> TeamRecord:
    if not team_id.strip() or not client_id.strip() or not client_secret.strip():
        raise HTTPException(status_code=401, detail="Missing gateway credentials.")
    team = get_team_by_credentials(app.state.database_path, team_id.strip(), client_id.strip())
    if team is None:
        raise HTTPException(status_code=401, detail="Unknown team credentials.")
    if not verify_secret(client_secret.strip(), team.client_secret_hash):
        raise HTTPException(status_code=401, detail="Invalid team credentials.")
    if team.status != "active":
        raise HTTPException(status_code=403, detail=f"Team status does not allow access: {team.status}")
    if is_team_expired(team):
        raise HTTPException(status_code=403, detail="Team access has expired.")
    return team


def _authorize_request(
    app: FastAPI,
    team: TeamRecord,
    *,
    endpoint_name: str,
    prompt_label: str,
    model_name: str,
    request_units: int,
    debug: bool,
    max_duration_seconds: float | None,
) -> None:
    if endpoint_name == "frame-vision" and not team.allow_frame_vision:
        raise HTTPException(status_code=403, detail="Team is not allowed to use frame vision.")
    if endpoint_name == "script-analysis" and not team.allow_script_analysis:
        raise HTTPException(status_code=403, detail="Team is not allowed to use script analysis.")
    if endpoint_name == "image-feature-extract" and not team.allow_first_frame_image:
        raise HTTPException(status_code=403, detail="Team is not allowed to use image feature extraction.")
    if endpoint_name == "rewrite-script" and not team.allow_rewrite_script:
        raise HTTPException(status_code=403, detail="Team is not allowed to use rewrite script generation.")
    if endpoint_name == "first-frame-image" and not team.allow_first_frame_image:
        raise HTTPException(status_code=403, detail="Team is not allowed to use first-frame image generation.")
    if endpoint_name == "video-generate" and not team.allow_video_generate:
        raise HTTPException(status_code=403, detail="Team is not allowed to use video generation.")
    if debug and not team.allow_debug:
        raise HTTPException(status_code=403, detail="Team is not allowed to request debug output.")

    # Endpoint-level permission flags are the only authorization boundary.
    # Model and prompt-label filtering remain stored in the database for
    # backward compatibility, but they are no longer enforced at request time.
    _ = prompt_label
    _ = model_name

    if team.max_requests_per_day <= 0:
        raise HTTPException(status_code=403, detail="Team daily quota is not configured.")
    if team.max_requests_per_minute <= 0:
        raise HTTPException(status_code=403, detail="Team minute quota is not configured.")

    day_count = count_requests_since(
        app.state.database_path,
        team_id=team.team_id,
        endpoint=endpoint_name,
        since_dt=current_day_window(),
    )
    if day_count >= team.max_requests_per_day:
        raise HTTPException(status_code=429, detail="Daily request quota exceeded.")

    minute_count = count_requests_since(
        app.state.database_path,
        team_id=team.team_id,
        endpoint=endpoint_name,
        since_dt=current_minute_window(),
    )
    if minute_count >= team.max_requests_per_minute:
        raise HTTPException(status_code=429, detail="Minute-level request quota exceeded.")

    if max_duration_seconds is not None and team.max_video_duration_seconds > 0 and max_duration_seconds > team.max_video_duration_seconds:
        raise HTTPException(
            status_code=400,
            detail=f"Timeline duration exceeds allowed limit: {team.max_video_duration_seconds} seconds",
        )
    if endpoint_name == "frame-vision" and team.max_frame_count > 0 and request_units > team.max_frame_count:
        raise HTTPException(
            status_code=400,
            detail=f"Frame count exceeds allowed limit: {team.max_frame_count}",
        )


def _estimate_timeline_duration(timeline: Any) -> float:
    max_end = 0.0

    def walk(node: Any) -> None:
        nonlocal max_end
        if isinstance(node, dict):
            if "end" in node:
                try:
                    max_end = max(max_end, float(node["end"]))
                except (TypeError, ValueError):
                    pass
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(timeline)
    return max_end


def _extract_rewrite_duration(user_payload: dict) -> float | None:
    if not isinstance(user_payload, dict):
        return None
    runtime_parameters = user_payload.get("runtime_parameters")
    if not isinstance(runtime_parameters, dict):
        return None
    try:
        return float(runtime_parameters.get("total_duration_sec"))
    except (TypeError, ValueError):
        return None


def _build_rewrite_material_entries(payload: RewriteScriptPayload) -> list[tuple[str, Any]]:
    user_payload = payload.user_payload if isinstance(payload.user_payload, dict) else {}
    source_materials = user_payload.get("source_materials")
    feature_reports = user_payload.get("feature_reports")
    runtime_parameters = user_payload.get("runtime_parameters")

    entries: list[tuple[str, Any]] = []
    if source_materials is not None:
        entries.append(("user_payload.source_materials", source_materials))
        if isinstance(source_materials, dict):
            for key in ("llm_response.md", "timeline.json", "frame_vision_response.md"):
                if key in source_materials:
                    entries.append((f"user_payload.source_materials.{key}", source_materials.get(key)))
    if feature_reports is not None:
        entries.append(("user_payload.feature_reports", feature_reports))
        if isinstance(feature_reports, dict):
            for key in ("avatar_feature_report", "product_feature_report"):
                if key in feature_reports:
                    entries.append((f"user_payload.feature_reports.{key}", feature_reports.get(key)))
    if runtime_parameters is not None:
        entries.append(("user_payload.runtime_parameters", runtime_parameters))
    if payload.avatar_feature_report is not None:
        entries.append(("avatar_feature_report", payload.avatar_feature_report))
    if payload.product_feature_report is not None:
        entries.append(("product_feature_report", payload.product_feature_report))
    return entries


def _log_request_materials(endpoint_name: str, team_id: str, entries: list[tuple[str, Any]]) -> None:
    logger.info(
        "Gateway request materials endpoint=%s team_id=%s material_count=%s",
        endpoint_name,
        team_id,
        len(entries),
    )
    for name, value in entries:
        summary = _summarize_material(name, value)
        logger.info(
            "Gateway material endpoint=%s team_id=%s path=%s kind=%s size=%s preview=%s",
            endpoint_name,
            team_id,
            summary["path"],
            summary["kind"],
            _format_material_size(summary),
            summary["preview"],
        )


def _summarize_material(path: str, value: Any) -> dict[str, str]:
    if _is_image_payload(value):
        image_value = value if isinstance(value, dict) else {}
        base64_data = str(image_value.get("base64_data", ""))
        return {
            "path": path,
            "kind": "image_base64",
            "size": (
                f"file_name={_quote_log_value(str(image_value.get('file_name', '')))} "
                f"mime_type={_quote_log_value(str(image_value.get('mime_type', '')))} "
                f"base64_chars={len(base64_data)} "
                f"estimated_bytes={_estimate_base64_decoded_size(base64_data)}"
            ),
            "preview": _quote_log_value(_truncate_preview(base64_data, 72)),
        }

    if isinstance(value, str):
        return {
            "path": path,
            "kind": "text",
            "size": f"chars={len(value)} utf8_bytes={_utf8_size_bytes(value)}",
            "preview": _quote_log_value(_truncate_preview(value, 160)),
        }

    if isinstance(value, dict):
        return {
            "path": path,
            "kind": "json_object",
            "size": f"keys={len(value)} json_bytes={_json_size_bytes(value)}",
            "preview": _quote_log_value(_dict_preview(value)),
        }

    if isinstance(value, list):
        return {
            "path": path,
            "kind": "json_array",
            "size": f"items={len(value)} json_bytes={_json_size_bytes(value)}",
            "preview": _quote_log_value(_list_preview(value)),
        }

    scalar_text = json.dumps(value, ensure_ascii=False)
    return {
        "path": path,
        "kind": type(value).__name__,
        "size": f"utf8_bytes={_utf8_size_bytes(scalar_text)}",
        "preview": _quote_log_value(_truncate_preview(scalar_text, 160)),
    }


def _format_material_size(summary: dict[str, str]) -> str:
    return summary.get("size", "unknown")


def _is_image_payload(value: Any) -> bool:
    return isinstance(value, dict) and "base64_data" in value and "file_name" in value


def _json_size_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _utf8_size_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _estimate_base64_decoded_size(base64_data: str) -> int:
    normalized = str(base64_data).strip()
    if normalized.startswith("data:") and "," in normalized:
        normalized = normalized.split(",", 1)[1]
    normalized = "".join(normalized.split())
    if not normalized:
        return 0
    padding = len(normalized) - len(normalized.rstrip("="))
    return max(0, (len(normalized) * 3) // 4 - padding)


def _dict_preview(value: dict[str, Any]) -> str:
    keys = list(value.keys())
    preview_keys = ", ".join(str(key) for key in keys[:8])
    if len(keys) > 8:
        preview_keys = f"{preview_keys}, ...(+{len(keys) - 8})"
    return f"keys=[{preview_keys}]"


def _list_preview(value: list[Any]) -> str:
    preview_items = ", ".join(type(item).__name__ for item in value[:5])
    if len(value) > 5:
        preview_items = f"{preview_items}, ...(+{len(value) - 5})"
    return f"types=[{preview_items}]"


def _truncate_preview(text: str, limit: int = 160) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= limit:
        return normalized
    head = max(1, (limit - 3) // 2)
    tail = max(1, limit - 3 - head)
    return f"{normalized[:head]}...{normalized[-tail:]}"


def _quote_log_value(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _build_text_result_payload(response: ModelResponse, *, meta: dict[str, Any], include_debug: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "text": response.text,
        "content": response.text,
        "output_text": response.text,
        "meta": {
            **meta,
            "text_extracted": bool(response.text.strip()),
            "text_length": len(response.text),
        },
    }

    for key in ("id", "object", "created", "model", "usage"):
        value = response.raw.get(key)
        if value is not None:
            result[key] = value

    choices = response.raw.get("choices")
    if isinstance(choices, list) and choices:
        result["choices"] = choices
    else:
        result["choices"] = [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response.text},
                "finish_reason": "stop" if response.text.strip() else "unknown",
            }
        ]

    if include_debug:
        result["raw"] = response.raw
        result["raw_text"] = response.raw_text

    return result


def _gateway_http_status_for_error(exc: Exception) -> int:
    if isinstance(exc, ModelAPIError):
        if exc.status_code in {429, 500, 502, 503, 504}:
            return exc.status_code
        if exc.status_code is not None:
            return 502
    return 500


def _log_gateway_failure(
    app: FastAPI,
    team: TeamRecord | None,
    endpoint_name: str,
    status_code: int,
    error_message: str,
    request_units: int,
) -> None:
    logger.error(
        "Gateway request failed endpoint=%s team_id=%s status_code=%s request_units=%s error=%s",
        endpoint_name,
        team.team_id if team else "unknown",
        status_code,
        request_units,
        error_message,
    )
    log_request(
        app.state.database_path,
        team_id=team.team_id if team else None,
        endpoint=endpoint_name,
        status_code=status_code,
        success=False,
        error_message=error_message,
        request_units=request_units,
        duration_seconds=0.0,
        metadata={},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="video-gateway", description="Run the lightweight video model gateway.")
    parser.add_argument("--env-file", default="", help="Optional .env file path.")
    args = parser.parse_args(argv)

    env_path = Path(args.env_file).resolve() if args.env_file else None
    settings = load_gateway_server_settings(env_path)
    app = create_app(env_path)
    uvicorn.run(app, host=settings.host, port=settings.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
