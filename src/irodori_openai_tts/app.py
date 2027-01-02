from __future__ import annotations

# フォーク追加分: モデルの保存先は huggingface_hub の import 前に環境変数で固定する
# 必要があるため、他の import より先に適用する（--reload と TestClient の経路のため、
# __main__ と同じ処理をここでも行う）。
from .config import get_settings  # noqa: E402
from .model_store import apply_models_dir  # noqa: E402

apply_models_dir(get_settings())

import asyncio  # noqa: E402
import base64  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from collections.abc import AsyncIterator, Callable, Mapping  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from dataclasses import replace  # noqa: E402
from functools import partial  # noqa: E402
from io import BytesIO  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Literal  # noqa: E402
from urllib.parse import quote  # noqa: E402

import torch  # noqa: E402
from fastapi import (  # noqa: E402
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, Response, StreamingResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from irodori_tts.inference_runtime import SamplingRequest as SamplingRequestV5  # noqa: E402
from irodori_tts.text_normalization import SCOPED_ANNOTATION_TAGS  # noqa: E402
from irodori_tts_v4.inference_runtime import SamplingRequest as SamplingRequestV4  # noqa: E402

from . import model_store, runtime_api  # noqa: E402
from .audio import (  # noqa: E402
    CONTENT_TYPES,
    decode_audio_bytes,
    encode_audio,
    normalize_response_format,
)
from .inline_reference import InlineReferenceStore, ReferenceTooLargeError  # noqa: E402
from .model_catalog import CATALOG, GENERATION_V5, catalog_entry  # noqa: E402
from .runtime import (  # noqa: E402
    RuntimeGenerationChangedError,
    RuntimeInUseError,
    RuntimeLoadTimeoutError,
    RuntimeManager,
)
from .voices import VOICE_EXTENSIONS, VoiceRegistry, VoiceSpec, managed_file_kind  # noqa: E402

logger = logging.getLogger(__name__)
CHUNK_BOUNDARIES = frozenset("。、，,．.!！?？\n\r")
# An opening or closing scoped tag of Irodori-TTS v5, such as <whisper> or </whisper>.
SCOPED_TAG_PATTERN = re.compile("<(/?)(" + "|".join(SCOPED_ANNOTATION_TAGS) + ")>")
# A free-form tag such as [soft breathy giggle].
FREE_FORM_TAG_PATTERN = re.compile(r"\[[^\[\]]*\]")
EMPTY_SCOPE_PATTERN = re.compile("<(" + "|".join(SCOPED_ANNOTATION_TAGS) + r")>\s*</\1>")
# Options of earlier versions and what replaces them. A request that still sends one to a
# v5 model is rejected rather than silently ignored.
REMOVED_OPTIONS = {
    "caption": "voice_caption (who speaks) and style_caption (how it is spoken)",
    "cfg_scale_caption": "cfg_scale_voice and cfg_scale_style",
    "max_caption_len": "max_voice_len and max_style_len",
    "cfg_scale": "the per-condition cfg_scale_* options",
}
# フォーク追加分: v5 にしか無い項目と、v4 のモデルへ送られたときの案内。
V4_UNSUPPORTED_OPTIONS = {
    "voice_caption": "Use caption.",
    "style_caption": "Use caption.",
    "cfg_scale_voice": "Use cfg_scale_caption.",
    "cfg_scale_style": "Use cfg_scale_caption.",
    "cfg_scale_tag": "Remove it.",
    "cfg_min_t_voice": "Use cfg_min_t.",
    "cfg_min_t_style": "Use cfg_min_t.",
    "cfg_min_t_tag": "Remove it.",
    "max_voice_len": "Use max_caption_len.",
    "max_style_len": "Use max_caption_len.",
    "speaker_uncond_mode": "Remove it.",
    "rf_cuda_graph": "Remove it.",
    "mf_cuda_graph": "Remove it.",
}
# v4 のモデルで、設定にも要求にも指定が無いときの値（v5 はモデルの既定に任せる）。
V4_DEFAULT_NUM_STEPS = 40
V4_DEFAULT_MAX_SECONDS = 30.0
_synthesis_semaphore: asyncio.Semaphore | None = None
_synthesis_semaphore_limit: int | None = None
_empty_cache_lock = threading.Lock()
_synthesis_since_empty_cache = 0


class IrodoriOptions(BaseModel):
    # v4 と v5 の項目を両方持つ。選んでいるモデルの世代に無い項目が送られたら、
    # 受け付けの初めに断る（_validate_speech_payload）。
    model_config = ConfigDict(extra="allow")

    caption: str | None = None
    voice_caption: str | None = None
    style_caption: str | None = None
    ref_wav: str | None = None
    ref_wavs: list[str] | None = None
    ref_latent: str | None = None
    ref_latents: list[str] | None = None
    ref_embed: str | None = None
    # フォーク追加分: 参照音声そのもの。{"filename": 名前, "data": base64}。
    # 中身の確かめは InlineReferenceStore で行う（型の検証に任せると、断るときの
    # 応答に送られた中身が丸ごと入ることがある）。
    ref_file: Any = None
    no_ref: bool | None = None
    seconds: float | None = None
    duration_scale: float | None = None
    min_seconds: float | None = None
    max_seconds: float | None = None
    max_ref_seconds: float | None = None
    ref_normalize_db: float | None = None
    ref_ensure_max: bool | None = None
    num_steps: int | None = None
    t_schedule_mode: Literal["linear", "sway"] | None = None
    sway_coeff: float | None = None
    num_candidates: int | None = None
    decode_mode: Literal["sequential", "batch"] | None = None
    cfg_scale_text: float | None = None
    cfg_scale_caption: float | None = None
    cfg_scale_speaker: float | None = None
    cfg_scale_voice: float | None = None
    cfg_scale_style: float | None = None
    cfg_scale_tag: float | None = None
    cfg_guidance_mode: Literal["independent", "joint", "alternating"] | None = None
    cfg_scale: float | None = None
    cfg_min_t: float | None = None
    cfg_max_t: float | None = None
    cfg_min_t_voice: float | None = None
    cfg_min_t_style: float | None = None
    cfg_min_t_tag: float | None = None
    truncation_factor: float | None = None
    rescale_k: float | None = None
    rescale_sigma: float | None = None
    context_kv_cache: bool | None = None
    # v5 のみ。GPU のグラフ再生を切って、ふつうの実行経路で生成させるための項目。
    rf_cuda_graph: bool | None = None
    mf_cuda_graph: bool | None = None
    speaker_kv_scale: float | None = None
    speaker_kv_min_t: float | None = None
    speaker_kv_max_layers: int | None = None
    speaker_uncond_mode: Literal["mask", "noise"] | None = None
    seed: int | None = None
    trim_tail: bool | None = None
    tail_window_size: int | None = None
    tail_std_threshold: float | None = None
    tail_mean_threshold: float | None = None
    max_text_len: int | None = None
    max_caption_len: int | None = None
    max_voice_len: int | None = None
    max_style_len: int | None = None
    lora_adapter: str | None = None
    chunking_enabled: bool | None = None
    chunk_min_chars: int | None = None
    first_sentence_chunk_min_chars: int | None = None


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    input: str = Field(min_length=1, max_length=4096)
    voice: str | dict[str, Any] | None = None
    response_format: str | None = None
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    stream_format: str | None = None
    irodori: IrodoriOptions = Field(default_factory=IrodoriOptions)


settings = get_settings()
# フォーク追加分: 保存済みランタイムプロファイル（通常／省メモリ）を起動時に適用する。
runtime_api.apply_saved_profile(settings)
runtime_manager = RuntimeManager(settings)
voice_registry = VoiceRegistry(settings)
inline_references = InlineReferenceStore(settings.port)
model_downloader = model_store.ModelDownloader(settings)


def startup() -> None:
    voices_dir = voice_registry.ensure_dir()
    logger.info("voices directory: %s", voices_dir)
    inline_references.clear()
    if settings.preload:
        logger.info("preload enabled; loading runtime during startup")
        runtime_manager.get()
    else:
        logger.info("preload disabled; runtime will load on first speech request")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    startup()
    yield


app = FastAPI(
    title="Irodori-TTS OpenAI-compatible API",
    version="0.1.0",
    lifespan=lifespan,
)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def require_auth(authorization: str | None = Header(default=None)) -> None:
    if settings.api_key is None:
        return
    expected = f"Bearer {settings.api_key}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Invalid API key.")


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    return openai_error_response(
        str(exc.detail),
        status_code=int(exc.status_code),
        error_type="invalid_request_error" if exc.status_code < 500 else "server_error",
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    return openai_error_response(str(exc), status_code=422, error_type="invalid_request_error")


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    return openai_error_response(str(exc), status_code=500, error_type="server_error")


@app.get("/health")
def health() -> dict[str, Any]:
    voices_dir = settings.voices_dir.expanduser()
    generation = runtime_manager.selected_generation
    return {
        "status": "ok",
        # Fork marker: the voice file API also accepts latent (.pt/.pth) and
        # speaker-inversion (.speaker.safetensors) uploads, and non-ASCII
        # (e.g. Japanese) voice ids. audio_to_latent marks the server-side
        # reference-audio -> latent endpoint (/v1/audio/voices/from-audio).
        # Clients can probe this block to decide whether those features are
        # available on the connected server.
        "voice_api_capabilities": {
            "latent_upload": True,
            "unicode_voice_id": True,
            "runtime_api": True,
            "audio_to_latent": True,
            # model.generation などで、選んでいるモデルの世代（v4 / v5）を返す。
            "model_generation": True,
            # 読み上げの要求に参照音声そのもの（irodori.ref_file）を載せられる。
            "inline_reference": True,
        },
        "model": {
            "id": settings.model_name,
            "hf_checkpoint": settings.hf_checkpoint,
            "generation": generation,
            "voice_caption_supported": runtime_manager.selected_voice_caption_supported,
            "meanflow": runtime_manager.selected_meanflow,
            "runtime_profile": runtime_api.active_profile_id(),
            "model_device": settings.model_device,
            "codec_device": settings.codec_device,
            "model_precision": settings.model_precision,
            "codec_precision": settings.codec_precision,
            "compile_model": settings.compile_model,
            "compile_dynamic": settings.compile_dynamic,
        },
        "runtime": {
            "preload": settings.preload,
            "loaded": runtime_manager.is_loaded,
            "loading": runtime_manager.is_loading,
            "checkpoint": runtime_manager.checkpoint_path,
            "load_timeout": settings.model_load_timeout,
            "max_concurrent_synthesis": settings.max_concurrent_synthesis,
            "synthesis_wait_timeout": settings.synthesis_wait_timeout,
        },
        "voices": {
            "dir": str(voices_dir),
            "dir_exists": voices_dir.is_dir(),
            "files": len(voice_registry.list_files()) if voices_dir.is_dir() else 0,
        },
        "defaults": {
            "response_format": settings.default_response_format,
            "chunking_enabled": settings.default_chunking_enabled,
            "chunk_min_chars": _default_chunk_min_chars(generation),
            "first_sentence_chunk_min_chars": settings.default_first_sentence_chunk_min_chars,
        },
    }


@app.get("/v1/models", dependencies=[Depends(require_auth)])
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": settings.model_name,
                "object": "model",
                "created": 0,
                "owned_by": "irodori-tts",
            }
        ],
    }


@app.get("/v1/audio/voices", dependencies=[Depends(require_auth)])
def list_voices() -> dict[str, Any]:
    data = []
    for voice in voice_registry.list():
        data.append(
            {
                "id": voice.voice_id,
                "object": "voice",
                "ref_wav": voice.ref_wav,
                "ref_wavs": voice.ref_wavs,
                "ref_latent": voice.ref_latent,
                "ref_latents": voice.ref_latents,
                "ref_embed": voice.ref_embed,
                "no_ref": voice.no_ref,
            }
        )
    return {"object": "list", "data": data}


@app.post("/v1/audio/voices", status_code=201, dependencies=[Depends(require_auth)])
async def upload_voice(
    file: UploadFile = File(...),
    voice_id: str | None = Form(default=None),
) -> JSONResponse:
    filename = file.filename or ""
    try:
        voice_file = voice_registry.write_file(
            filename=filename,
            data=await file.read(),
            voice_id=voice_id,
            replace=False,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info("voice uploaded: %s", voice_file.path)
    return JSONResponse(status_code=201, content=voice_file.metadata())


@app.get("/v1/audio/voices/{voice_id}", dependencies=[Depends(require_auth)])
def get_voice_file(voice_id: str) -> dict[str, Any]:
    try:
        voice_registry.validate_voice_id(voice_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    voice_file = voice_registry.get_file(voice_id)
    if voice_file is None:
        raise HTTPException(status_code=404, detail=f"Voice {voice_id!r} was not found.")
    return voice_file.metadata()


@app.put("/v1/audio/voices/{voice_id}", dependencies=[Depends(require_auth)])
async def replace_voice(
    voice_id: str,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    try:
        voice_registry.validate_voice_id(voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if voice_registry.get_file(voice_id) is None:
        raise HTTPException(status_code=404, detail=f"Voice {voice_id!r} was not found.")

    try:
        voice_file = voice_registry.write_file(
            filename=file.filename or "",
            data=await file.read(),
            voice_id=voice_id,
            replace=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info("voice replaced: %s", voice_file.path)
    return voice_file.metadata()


@app.delete("/v1/audio/voices/{voice_id}", dependencies=[Depends(require_auth)])
def delete_voice(voice_id: str) -> dict[str, Any]:
    try:
        voice_registry.validate_voice_id(voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    deleted = voice_registry.delete_file(voice_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Voice {voice_id!r} was not found.")

    logger.info("voice deleted: %s", voice_id)
    return {"id": voice_id, "object": "voice_file", "deleted": True}


# ---- フォーク追加分: 参照音声のサーバー側Latent化（AlSlime の Voice 作成用） ----


def _encode_reference_waveform(
    runtime: Any,
    wav: torch.Tensor,
    sample_rate: int,
    normalize_db: float | None,
) -> torch.Tensor:
    """Encode a reference waveform into a (steps, dim) float32 latent tensor.

    normalize_db=None disables loudness normalization; peak scaling
    (ensure_max) still protects the encoder from clipping in that case,
    matching the behavior of the local AlSlime converter.
    """
    latent = runtime.codec.encode_waveform(
        wav.unsqueeze(0),
        sample_rate=int(sample_rate),
        normalize_db=None if normalize_db is None else float(normalize_db),
        ensure_max=True,
    )
    return latent.squeeze(0).to(dtype=torch.float32).cpu().contiguous()


@app.post("/v1/audio/voices/from-audio", dependencies=[Depends(require_auth)])
async def create_voice_from_audio(
    file: UploadFile = File(...),
    mode: str = Form(...),
    voice_id: str | None = Form(default=None),
    start_seconds: float | None = Form(default=None),
    end_seconds: float | None = Form(default=None),
    normalize_db: float | None = Form(default=None),
    replace_existing: bool = Form(default=False, alias="replace"),
) -> Response:
    """Convert an uploaded reference audio into a latent on the server side.

    mode='register' stores the latent as a .pt voice file (same registry as
    POST /v1/audio/voices), mode='download' returns the .pt bytes. Offloads
    the heavy encode from small-memory AlSlime hosts to this GPU server.
    """
    mode_value = str(mode).strip().lower()
    if mode_value not in {"register", "download"}:
        raise HTTPException(status_code=400, detail="mode must be 'register' or 'download'.")

    filename = file.filename or ""
    if managed_file_kind(filename) != "voice":
        allowed = ", ".join(sorted(VOICE_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=(
                f"from-audio expects a reference audio file ({allowed}). "
                "Upload existing latent files via POST /v1/audio/voices instead."
            ),
        )

    resolved_voice_id = "" if voice_id is None else str(voice_id).strip()
    if mode_value == "register":
        if resolved_voice_id == "":
            raise HTTPException(status_code=400, detail="voice_id is required when mode='register'.")
        try:
            voice_registry.validate_voice_id(resolved_voice_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Audio file must not be empty.")
    try:
        wav, sample_rate = await _run_blocking(decode_audio_bytes, data, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Clip the requested range on the raw waveform (before any resampling).
    total_samples = int(wav.shape[-1])
    start_index = 0
    if start_seconds is not None and float(start_seconds) > 0:
        start_index = int(round(float(start_seconds) * sample_rate))
    end_index = total_samples
    if end_seconds is not None and float(end_seconds) > 0:
        end_index = min(total_samples, int(round(float(end_seconds) * sample_rate)))
    if start_index >= total_samples or start_index >= end_index:
        raise HTTPException(
            status_code=400,
            detail="start_seconds/end_seconds selects an empty audio range.",
        )
    wav = wav[..., start_index:end_index]

    try:
        runtime = await _run_blocking(runtime_manager.get)
    except RuntimeLoadTimeoutError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    latent = await _run_blocking(
        _encode_reference_waveform,
        runtime,
        wav,
        sample_rate,
        normalize_db,
    )

    buffer = BytesIO()
    torch.save(latent, buffer)
    pt_bytes = buffer.getvalue()
    latent_steps = int(latent.shape[0])
    latent_dim = int(latent.shape[1])

    if mode_value == "download":
        download_name = resolved_voice_id or Path(filename).stem.strip() or "latent"
        logger.info(
            "reference audio encoded for download: steps=%d dim=%d bytes=%d",
            latent_steps,
            latent_dim,
            len(pt_bytes),
        )
        return Response(
            content=pt_bytes,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(download_name)}.pt",
                "X-Irodori-Latent-Steps": str(latent_steps),
                "X-Irodori-Latent-Dim": str(latent_dim),
            },
        )

    try:
        voice_file = voice_registry.write_file(
            filename=f"{resolved_voice_id}.pt",
            data=pt_bytes,
            voice_id=resolved_voice_id,
            replace=replace_existing,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info(
        "voice registered from reference audio: %s (steps=%d dim=%d)",
        voice_file.path,
        latent_steps,
        latent_dim,
    )
    return JSONResponse(
        status_code=201,
        content={
            **voice_file.metadata(),
            "latent_steps": latent_steps,
            "latent_dim": latent_dim,
        },
    )


# ---- フォーク追加分: ランタイム管理 API（AlSlime のエンジン管理用） ----


def _runtime_state() -> dict[str, Any]:
    return {
        "selected_checkpoint": runtime_manager.selected_checkpoint,
        "loaded": runtime_manager.is_loaded,
        "loading": runtime_manager.is_loading,
        "checkpoint_path": runtime_manager.checkpoint_path,
        "generation": runtime_manager.selected_generation,
        "voice_caption_supported": runtime_manager.selected_voice_caption_supported,
        "meanflow": runtime_manager.selected_meanflow,
    }


def _is_checkpoint_in_use(checkpoint: str) -> bool:
    return runtime_manager.selected_checkpoint == checkpoint and (
        runtime_manager.is_loaded or runtime_manager.is_loading
    )


def _runtime_models_response() -> dict[str, Any]:
    """カタログ全件に、ダウンロード済み・ロード中の状態を添えて返す。

    選択中がカタログ外（ローカルパスや手で指定したリポジトリ）なら、
    従来どおりの1件を custom として先頭に足す。
    """
    selected = runtime_manager.selected_checkpoint
    data: list[dict[str, Any]] = []
    if catalog_entry(selected) is None:
        local_path = Path(selected).expanduser()
        data.append(
            {
                "checkpoint": selected,
                "name": local_path.name if local_path.is_file() else selected,
                "approx_size_gb": None,
                "downloaded": True,
                "loaded": runtime_manager.is_loaded,
                "custom": True,
                "generation": runtime_manager.selected_generation,
                "voice_caption_supported": runtime_manager.selected_voice_caption_supported,
                "meanflow": runtime_manager.selected_meanflow,
            }
        )
    downloaded_count = 0
    for entry in CATALOG:
        downloaded = model_store.is_checkpoint_downloaded(entry.checkpoint)
        downloaded_count += int(downloaded)
        data.append(
            {
                "checkpoint": entry.checkpoint,
                "name": entry.name,
                "approx_size_gb": entry.approx_size_gb,
                "downloaded": downloaded,
                "loaded": selected == entry.checkpoint and runtime_manager.is_loaded,
                "custom": False,
                "generation": entry.generation,
                "voice_caption_supported": entry.voice_caption_supported,
                "meanflow": entry.meanflow,
            }
        )
    return {
        "object": "list",
        "data": data,
        "codec": model_store.codec_summary(settings),
        "downloaded_count": downloaded_count,
        "download": model_downloader.state(),
        "runtime": _runtime_state(),
    }


@app.get("/v1/runtime/models", dependencies=[Depends(require_auth)])
async def list_runtime_models() -> dict[str, Any]:
    return await _run_blocking(_runtime_models_response)


class RuntimeModelRequest(BaseModel):
    checkpoint: str
    load: bool = True


@app.post("/v1/runtime/model", dependencies=[Depends(require_auth)])
async def set_runtime_model(payload: RuntimeModelRequest) -> dict[str, Any]:
    if model_downloader.is_downloading(payload.checkpoint):
        raise HTTPException(status_code=409, detail="Checkpoint is still downloading.")
    try:
        await _run_blocking(runtime_manager.switch, payload.checkpoint, payload.load)
    except RuntimeLoadTimeoutError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if payload.load:
        # 最後にロードしたモデルを次回起動時の選択として記憶する。
        try:
            runtime_api.save_last_checkpoint(settings)
        except OSError as exc:
            logger.warning("failed to remember the loaded checkpoint: %s", exc)
    return _runtime_state()


class RuntimeCheckpointRequest(BaseModel):
    checkpoint: str


@app.post("/v1/runtime/models/download", dependencies=[Depends(require_auth)])
async def download_runtime_model(payload: RuntimeCheckpointRequest) -> JSONResponse:
    try:
        result = await _run_blocking(model_downloader.start, payload.checkpoint)
    except model_store.DownloadBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    status_code = 202 if result == "started" else 200
    return JSONResponse(
        status_code=status_code, content={"status": result, "download": model_downloader.state()}
    )


@app.get("/v1/runtime/models/download/status", dependencies=[Depends(require_auth)])
def runtime_model_download_status() -> dict[str, Any]:
    return model_downloader.state()


@app.post("/v1/runtime/models/delete", dependencies=[Depends(require_auth)])
async def delete_runtime_model(payload: RuntimeCheckpointRequest) -> dict[str, Any]:
    checkpoint = payload.checkpoint.strip()
    if catalog_entry(checkpoint) is None:
        raise HTTPException(status_code=400, detail=f"Unknown checkpoint: {checkpoint}")
    try:
        await _run_blocking(
            runtime_manager.delete_if_unused, checkpoint,
            lambda: model_downloader.delete(checkpoint),
        )
    except (RuntimeInUseError, model_store.DownloadBusyError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        runtime_api.forget_checkpoint(checkpoint)
    except OSError as exc:
        logger.warning("failed to forget the deleted checkpoint: %s", exc)
    return await _run_blocking(_runtime_models_response)


@app.post("/v1/runtime/unload", dependencies=[Depends(require_auth)])
async def unload_runtime() -> dict[str, Any]:
    await _run_blocking(runtime_manager.unload)
    return _runtime_state()


@app.get("/v1/runtime/profiles", dependencies=[Depends(require_auth)])
def list_runtime_profiles() -> dict[str, Any]:
    return runtime_api.profiles_response()


class RuntimeProfileRequest(BaseModel):
    # どちらも省略可。送られた項目だけを保存する（次回起動から有効）。
    profile: str | None = None
    model_precision: str | None = None


@app.post("/v1/runtime/profile", dependencies=[Depends(require_auth)])
def set_runtime_profile(payload: RuntimeProfileRequest) -> dict[str, Any]:
    try:
        if payload.profile is not None:
            runtime_api.save_selected_profile_id(payload.profile)
        if payload.model_precision is not None:
            runtime_api.save_selected_precision(payload.model_precision)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return runtime_api.profiles_response()


@app.post("/v1/runtime/restart", dependencies=[Depends(require_auth)])
def restart_runtime() -> dict[str, Any]:
    runtime_api.restart_server()
    return {"status": "restarting"}


@app.post("/v1/audio/speech", dependencies=[Depends(require_auth)])
async def create_speech(payload: SpeechRequest) -> Response:
    # フォーク追加分: 要求に載せて送られた参照音声は、この要求の間だけ一時ファイルに置く。
    ref_file = _sent_option(payload, "ref_file")
    if ref_file is None:
        return await _create_speech(payload)
    try:
        path, voice = await _run_blocking(inline_references.write, ref_file)
    except ReferenceTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    remove = partial(inline_references.remove, path)
    response = None
    try:
        response = await _create_speech(payload, voice, remove)
        return response
    finally:
        # 少しずつ返す応答は、この後に合成するため、返し終えてから自分で消す。
        if not isinstance(response, StreamingResponse):
            remove()


async def _create_speech(
    payload: SpeechRequest,
    inline_voice: VoiceSpec | None = None,
    on_stream_end: Callable[[], None] | None = None,
) -> Response:
    # 要求はモデルの読み込みより先に組み立てるため、世代は選んでいるモデルから決める。
    # 途中でモデルが切り替わっても食い違わないよう、ここで一度だけ読む。
    generation = runtime_manager.selected_generation
    _validate_speech_payload(payload, generation)
    stream_as_sse = _stream_format_is_sse(payload.stream_format)

    try:
        response_format = normalize_response_format(
            payload.response_format,
            default=settings.default_response_format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request_started_at = time.perf_counter()
    voice = _resolve_voice(payload, generation, inline_voice)
    logger.info(
        "speech synthesis started: model=%s generation=%s voice=%s format=%s chars=%d",
        payload.model,
        generation,
        voice.voice_id,
        response_format,
        len(payload.input),
    )
    try:
        sampling_request = _build_sampling_request(payload, voice, generation)
        _validate_sampling_request(sampling_request)
        chunks = _speech_chunks(payload, sampling_request, generation)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if stream_as_sse:
        return _stream_speech_response(
            sampling_request,
            chunks,
            response_format,
            request_started_at,
            generation,
            on_stream_end,
        )

    try:
        runtime = await _run_blocking(runtime_manager.get, generation)
    except RuntimeLoadTimeoutError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeGenerationChangedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    synthesis_semaphore = await _acquire_synthesis_slot()
    try:
        result = await _synthesize_chunks(runtime, sampling_request, chunks)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        if "Dynamic LoRA loading is not compatible" in str(exc):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raise
    finally:
        _release_synthesis_slot(synthesis_semaphore)
    audio_bytes = await _run_blocking(
        encode_audio,
        result.audio,
        result.sample_rate,
        response_format,
    )
    logger.info(
        "speech synthesis completed: elapsed=%.2fs audio_seconds=%.2f bytes=%d seed=%s",
        time.perf_counter() - request_started_at,
        _audio_duration_seconds(result.audio, result.sample_rate),
        len(audio_bytes),
        result.used_seed,
    )

    headers = {
        "Content-Disposition": f'attachment; filename="speech.{response_format}"',
        "X-Irodori-Seed": str(result.used_seed),
        "X-Irodori-Total-To-Decode": f"{result.total_to_decode:.6f}",
    }
    if result.messages:
        headers["X-Irodori-Messages"] = " | ".join(result.messages)[0:4096]

    return Response(
        content=audio_bytes,
        media_type=CONTENT_TYPES[response_format],
        headers=headers,
    )


def _stream_format_is_sse(stream_format: str | None) -> bool:
    if stream_format is None:
        return False
    value = str(stream_format).strip().lower()
    if value == "sse":
        return True
    raise HTTPException(
        status_code=400,
        detail="stream_format must be 'sse' when specified.",
    )


def _validate_speech_payload(payload: SpeechRequest, generation: str) -> None:
    if payload.model != settings.model_name:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model {payload.model!r}. Use {settings.model_name!r}.",
        )
    if not payload.input.strip():
        raise HTTPException(status_code=400, detail="input must contain non-whitespace text.")
    # 選んでいるモデルの世代に無い項目は、黙って無視せずに断る。null は送られていない扱い。
    if generation == GENERATION_V5:
        for name, replacement in REMOVED_OPTIONS.items():
            if _sent_option(payload, name) is not None:
                raise HTTPException(
                    status_code=400,
                    detail=f"{name} is not supported by Irodori-TTS v5. Use {replacement}.",
                )
        if _sent_option(payload, "cfg_guidance_mode") == "joint":
            raise HTTPException(
                status_code=400,
                detail=(
                    "cfg_guidance_mode 'joint' is not supported by Irodori-TTS v5. "
                    "Use independent or alternating."
                ),
            )
    else:
        for name, guidance in V4_UNSUPPORTED_OPTIONS.items():
            if _sent_option(payload, name) is not None:
                raise HTTPException(
                    status_code=400,
                    detail=f"{name} is not supported by Irodori-TTS v4. {guidance}",
                )


def _sent_option(payload: SpeechRequest, name: str) -> Any:
    """irodori の中か一番上に送られた項目の値。どちらにも無ければ None。"""
    return _coalesce(getattr(payload.irodori, name, None), _extra(payload, name))


def _default_chunk_min_chars(generation: str) -> int:
    if generation == GENERATION_V5:
        return int(settings.default_chunk_min_chars)
    return int(settings.default_chunk_min_chars_v4)


def _voice_has_reference(voice: VoiceSpec) -> bool:
    return any(
        (voice.ref_wav, voice.ref_wavs, voice.ref_latent, voice.ref_latents, voice.ref_embed)
    )


def _resolve_voice(
    payload: SpeechRequest,
    generation: str,
    inline_voice: VoiceSpec | None = None,
) -> VoiceSpec:
    options = payload.irodori
    explicit_ref_wav = options.ref_wav
    explicit_ref_wavs = options.ref_wavs
    explicit_ref_latent = options.ref_latent
    explicit_ref_latents = options.ref_latents
    explicit_ref_embed = options.ref_embed
    explicit_no_ref = options.no_ref
    if explicit_ref_wav is None:
        explicit_ref_wav = _extra(payload, "ref_wav")
    if explicit_ref_wavs is None:
        explicit_ref_wavs = _extra(payload, "ref_wavs")
    if explicit_ref_latent is None:
        explicit_ref_latent = _extra(payload, "ref_latent")
    if explicit_ref_latents is None:
        explicit_ref_latents = _extra(payload, "ref_latents")
    if explicit_ref_embed is None:
        explicit_ref_embed = _extra(payload, "ref_embed")
    if explicit_no_ref is None:
        explicit_no_ref = _extra(payload, "no_ref")

    has_explicit_reference = (
        explicit_ref_wav is not None
        or explicit_ref_wavs is not None
        or explicit_ref_latent is not None
        or explicit_ref_latents is not None
        or explicit_ref_embed is not None
    )
    if inline_voice is not None:
        if explicit_no_ref or has_explicit_reference:
            raise HTTPException(
                status_code=400,
                detail="ref_file cannot be combined with no_ref or another reference input.",
            )
        return inline_voice
    if explicit_no_ref and has_explicit_reference:
        raise HTTPException(
            status_code=400,
            detail="no_ref cannot be combined with a reference input.",
        )
    if has_explicit_reference or explicit_no_ref:
        return VoiceSpec(
            voice_id="request",
            ref_wav=None if explicit_ref_wav is None else str(explicit_ref_wav),
            ref_wavs=_as_reference_paths(explicit_ref_wavs, "ref_wavs"),
            ref_latent=None if explicit_ref_latent is None else str(explicit_ref_latent),
            ref_latents=_as_reference_paths(explicit_ref_latents, "ref_latents"),
            ref_embed=None if explicit_ref_embed is None else str(explicit_ref_embed),
            no_ref=bool(explicit_no_ref),
        )
    if generation == GENERATION_V5 and runtime_manager.selected_voice_caption_supported:
        voice_caption = _sent_option(payload, "voice_caption")
        if payload.voice is None and voice_caption is not None and str(voice_caption).strip():
            # A voice caption is a speaker source of its own: without a requested voice it
            # replaces the default voice instead of conflicting with it.
            return VoiceSpec(voice_id="request", no_ref=True)
    try:
        voice = voice_registry.resolve(payload.voice)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if voice.no_ref and _voice_has_reference(voice):
        raise HTTPException(
            status_code=400,
            detail=f"Voice {voice.voice_id!r} combines no_ref with a reference input.",
        )
    return voice


def _audio_duration_seconds(audio: Any, sample_rate: int) -> float:
    shape = getattr(audio, "shape", None)
    if shape is None or len(shape) == 0 or sample_rate <= 0:
        return 0.0
    return float(shape[-1]) / float(sample_rate)


async def _run_blocking(func: Any, *args: Any, **kwargs: Any) -> Any:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(func, *args, **kwargs))


def _synthesize_once(runtime: Any, request: Any) -> Any:
    """Run one synthesis and hand the device allocator cache back periodically.

    InferenceRuntime only releases its accelerator cache in unload(), which never
    runs while the server keeps a runtime resident. Long-lived serving therefore
    accumulates allocator blocks across requests.
    """
    try:
        return runtime.synthesize(request, log_fn=_log_runtime_message)
    finally:
        if _empty_cache_due():
            _release_device_cache(runtime)


def _empty_cache_due() -> bool:
    """Count this synthesis and report whether a cache release is due."""
    global _synthesis_since_empty_cache

    interval = int(settings.empty_cache_interval)
    if interval <= 0:
        return False

    with _empty_cache_lock:
        _synthesis_since_empty_cache += 1
        if _synthesis_since_empty_cache < interval:
            return False
        _synthesis_since_empty_cache = 0
    return True


def _release_device_cache(runtime: Any) -> None:
    devices = {
        getattr(runtime, "model_device", None),
        getattr(runtime, "codec_device", None),
    }
    for device in devices:
        device_type = getattr(device, "type", None)
        if device_type == "cuda":
            torch.cuda.empty_cache()
        elif device_type == "mps":
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                mps.empty_cache()
        elif device_type == "xpu":
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and hasattr(xpu, "empty_cache"):
                xpu.empty_cache()


def _get_synthesis_semaphore() -> asyncio.Semaphore:
    global _synthesis_semaphore, _synthesis_semaphore_limit

    limit = max(1, int(settings.max_concurrent_synthesis))
    if _synthesis_semaphore is None or _synthesis_semaphore_limit != limit:
        _synthesis_semaphore = asyncio.Semaphore(limit)
        _synthesis_semaphore_limit = limit
    return _synthesis_semaphore


async def _acquire_synthesis_slot() -> asyncio.Semaphore:
    timeout = max(0.0, float(settings.synthesis_wait_timeout))
    try:
        semaphore = _get_synthesis_semaphore()
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout)
        return semaphore
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Synthesis queue is full. Retry after a moment. timeout={timeout:.1f}s",
        ) from exc


def _release_synthesis_slot(semaphore: asyncio.Semaphore) -> None:
    semaphore.release()


def _speech_chunks(payload: SpeechRequest, sampling_request: Any, generation: str) -> list[str]:
    enabled = bool(
        _coalesce(
            payload.irodori.chunking_enabled,
            _extra(payload, "chunking_enabled"),
            _extra(payload, "chunking"),
            settings.default_chunking_enabled,
        )
    )
    if not enabled:
        return [payload.input]

    if sampling_request.seconds is not None:
        logger.info("speech chunking skipped: explicit seconds is set")
        return [payload.input]

    min_chars = _as_int(
        _coalesce(
            payload.irodori.chunk_min_chars,
            _extra(payload, "chunk_min_chars"),
            _default_chunk_min_chars(generation),
        ),
        "chunk_min_chars",
    )
    if min_chars <= 0:
        raise HTTPException(status_code=400, detail="chunk_min_chars must be greater than 0.")

    first_sentence_min_chars = _as_optional_int(
        _explicit_option(
            payload,
            "first_sentence_chunk_min_chars",
            settings.default_first_sentence_chunk_min_chars,
        ),
        "first_sentence_chunk_min_chars",
    )
    if first_sentence_min_chars is not None and first_sentence_min_chars <= 0:
        raise HTTPException(
            status_code=400,
            detail="first_sentence_chunk_min_chars must be greater than 0.",
        )

    chunks = _split_text_for_speech(
        payload.input,
        min_chars=min_chars,
        first_sentence_min_chars=first_sentence_min_chars,
    )
    if len(chunks) > 1:
        logger.info(
            "speech chunking enabled: chunks=%d min_chars=%d first_sentence_min_chars=%s",
            len(chunks),
            min_chars,
            first_sentence_min_chars,
        )
    return chunks


def _split_text_for_speech(
    text: str,
    *,
    min_chars: int,
    first_sentence_min_chars: int | None = None,
) -> list[str]:
    """Split ``text`` at punctuation into chunks of at least ``min_chars`` characters.

    Tags do not count as characters. A free-form ``[...]`` tag is never split (its
    description may contain commas). A scoped tag that is open where the text is split is
    closed at the end of the chunk and opened again at the start of the next one, so each
    chunk is well formed on its own.
    """
    # Characters of the tags themselves, which are not spoken.
    is_tag = [False] * len(text)
    in_free_form_tag = [False] * len(text)
    for match in FREE_FORM_TAG_PATTERN.finditer(text):
        for position in range(match.start(), match.end()):
            is_tag[position] = in_free_form_tag[position] = True
    # Scoped tag starting at a position: (is closing, name).
    scoped_tags: dict[int, tuple[bool, str]] = {}
    for match in SCOPED_TAG_PATTERN.finditer(text):
        if in_free_form_tag[match.start()]:
            continue
        scoped_tags[match.start()] = (bool(match.group(1)), match.group(2))
        for position in range(match.start(), match.end()):
            is_tag[position] = True

    chunks: list[str] = []
    current: list[str] = []
    current_chars = 0
    use_first_sentence_min = first_sentence_min_chars is not None
    # Scoped tags that are open at the current position, outermost first.
    open_scopes: list[str] = []

    def close_chunk() -> None:
        nonlocal current, current_chars
        chunk = "".join(current).strip()
        chunk += "".join(f"</{name}>" for name in reversed(open_scopes))
        # A scope that was closed right after a split leaves an empty pair behind.
        while (stripped := EMPTY_SCOPE_PATTERN.sub("", chunk)) != chunk:
            chunk = stripped
        if chunk and current_chars == 0 and chunks:
            # Tags without any text after them (such as a final non-verbal sound) belong
            # to the text before them.
            chunks[-1] += chunk
        elif chunk:
            chunks.append(chunk)
        current = [f"<{name}>" for name in open_scopes]
        current_chars = 0

    for index, char in enumerate(text):
        if index in scoped_tags:
            closing, name = scoped_tags[index]
            if not closing:
                open_scopes.append(name)
            elif name in open_scopes:
                # Closes the innermost scope of that name and any scope left open inside.
                del open_scopes[len(open_scopes) - 1 - open_scopes[::-1].index(name) :]
        current.append(char)
        if not char.isspace() and not is_tag[index]:
            current_chars += 1
        if char not in CHUNK_BOUNDARIES or is_tag[index]:
            continue

        current_min_chars = min_chars
        if use_first_sentence_min:
            use_first_sentence_min = False
            current_min_chars = first_sentence_min_chars

        if current_chars >= current_min_chars:
            close_chunk()

    close_chunk()
    return chunks or [text]


async def _synthesize_chunks(
    runtime: Any,
    sampling_request: Any,
    chunks: list[str],
) -> Any:
    if len(chunks) == 1:
        return await _run_blocking(
            _synthesize_once,
            runtime,
            sampling_request,
        )

    results: list[Any] = []
    for index, chunk in enumerate(chunks, start=1):
        logger.info("speech chunk %d/%d started: chars=%d", index, len(chunks), len(chunk))
        chunk_request = replace(sampling_request, text=chunk)
        chunk_result = await _run_blocking(
            _synthesize_once,
            runtime,
            chunk_request,
        )
        logger.info(
            "speech chunk %d/%d completed: audio_seconds=%.2f",
            index,
            len(chunks),
            _audio_duration_seconds(chunk_result.audio, chunk_result.sample_rate),
        )
        results.append(chunk_result)

    sample_rate = results[0].sample_rate
    if any(result.sample_rate != sample_rate for result in results):
        raise RuntimeError("Chunk sample rates did not match.")

    audio = torch.cat([_audio_as_channels_first(result.audio) for result in results], dim=-1)
    messages = [message for result in results for message in result.messages]
    stage_timings = [
        (f"chunk_{index}:{name}", seconds)
        for index, result in enumerate(results, start=1)
        for name, seconds in result.stage_timings
    ]
    # 結果の型は世代ごとに別（項目は同じ）。受け取った結果と同じ型で返す。
    return type(results[0])(
        audio=audio,
        audios=[audio],
        sample_rate=sample_rate,
        stage_timings=stage_timings,
        total_to_decode=sum(result.total_to_decode for result in results),
        used_seed=results[0].used_seed,
        messages=messages,
    )


class _ClosingStreamingResponse(StreamingResponse):
    """フォーク追加分: 返し終えたとき、途中で切られたとき、返し始める前に切られたときの
    どれでも、最後に on_close を一度だけ呼ぶ応答。
    """

    def __init__(self, *args: Any, on_close: Callable[[], None], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


def _stream_speech_response(
    sampling_request: Any,
    chunks: list[str],
    response_format: str,
    request_started_at: float,
    generation: str | None = None,
    on_close: Callable[[], None] | None = None,
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        completed = 0
        try:
            runtime = await _run_blocking(runtime_manager.get, generation)
            for index, chunk in enumerate(chunks):
                logger.info(
                    "speech stream chunk %d/%d started: chars=%d",
                    index + 1,
                    len(chunks),
                    len(chunk),
                )
                chunk_request = replace(sampling_request, text=chunk)
                synthesis_semaphore = await _acquire_synthesis_slot()
                try:
                    result = await _run_stream_blocking(
                        _synthesize_once,
                        runtime,
                        chunk_request,
                    )
                finally:
                    _release_synthesis_slot(synthesis_semaphore)
                audio_bytes = await _run_stream_blocking(
                    encode_audio,
                    result.audio,
                    result.sample_rate,
                    response_format,
                )
                completed += 1
                logger.info(
                    "speech stream chunk %d/%d completed: audio_seconds=%.2f bytes=%d",
                    index + 1,
                    len(chunks),
                    _audio_duration_seconds(result.audio, result.sample_rate),
                    len(audio_bytes),
                )
                yield _sse_event(
                    "audio_chunk",
                    {
                        "index": index,
                        "text": chunk,
                        "format": response_format,
                        "media_type": CONTENT_TYPES[response_format],
                        "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
                        "seed": result.used_seed,
                        "total_to_decode": result.total_to_decode,
                    },
                )
        except RuntimeLoadTimeoutError as exc:
            yield _sse_error_event(str(exc), error_type="server_error", code="runtime_unavailable")
            return
        except HTTPException as exc:
            yield _sse_openai_error_event(exc)
            return
        except (FileNotFoundError, ValueError) as exc:
            yield _sse_error_event(str(exc), code="invalid_request")
            return
        except RuntimeError as exc:
            error_type = (
                "invalid_request_error"
                if "Dynamic LoRA loading is not compatible" in str(exc)
                else "server_error"
            )
            yield _sse_error_event(str(exc), error_type=error_type, code="stream_error")
            return
        else:
            logger.info(
                "speech stream completed: elapsed=%.2fs chunks=%d",
                time.perf_counter() - request_started_at,
                completed,
            )
            yield _sse_event("done", {"chunks": completed})

    response_type = StreamingResponse
    if on_close is not None:
        response_type = partial(_ClosingStreamingResponse, on_close=on_close)
    return response_type(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _run_stream_blocking(func: Any, *args: Any, **kwargs: Any) -> Any:
    task = asyncio.create_task(_run_blocking(func, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def _sse_event(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def _sse_error_event(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str,
    param: str | None = None,
) -> str:
    return _sse_event(
        "error",
        {
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )


def _sse_openai_error_event(exc: HTTPException) -> str:
    error_type = "invalid_request_error" if exc.status_code < 500 else "server_error"
    code = "synthesis_queue_timeout" if exc.status_code == 503 else "stream_error"
    return _sse_error_event(str(exc.detail), error_type=error_type, code=code)


def _log_runtime_message(message: str) -> None:
    logger.info("irodori runtime: %s", message)


def _audio_as_channels_first(audio: torch.Tensor) -> torch.Tensor:
    if audio.ndim == 1:
        return audio.unsqueeze(0)
    if audio.ndim == 2:
        return audio
    raise ValueError(
        f"Expected audio shape (samples,) or (channels, samples), got {tuple(audio.shape)}"
    )


def _build_sampling_request(payload: SpeechRequest, voice: VoiceSpec, generation: str) -> Any:
    if generation == GENERATION_V5:
        return _build_sampling_request_v5(payload, voice)
    return _build_sampling_request_v4(payload, voice)


def _build_sampling_request_v4(payload: SpeechRequest, voice: VoiceSpec) -> SamplingRequestV4:
    opts = payload.irodori

    duration_scale = _as_float(
        _coalesce(
            opts.duration_scale,
            _extra(payload, "duration_scale"),
            settings.default_duration_scale,
        ),
        "duration_scale",
    )
    if payload.speed != 1.0:
        duration_scale = duration_scale / float(payload.speed)

    seconds = _coalesce(opts.seconds, _extra(payload, "seconds"), None)
    if seconds is not None and payload.speed != 1.0:
        seconds = _as_float(seconds, "seconds") / float(payload.speed)

    return SamplingRequestV4(
        text=payload.input,
        caption=_as_optional_str(
            _coalesce(opts.caption, _extra(payload, "caption"), None),
            "caption",
        ),
        ref_wav=voice.ref_wav,
        ref_wavs=None if voice.ref_wavs is None else list(voice.ref_wavs),
        ref_latent=voice.ref_latent,
        ref_latents=None if voice.ref_latents is None else list(voice.ref_latents),
        ref_embed=voice.ref_embed,
        no_ref=bool(voice.no_ref),
        ref_normalize_db=_as_optional_float(
            _explicit_option(
                payload,
                "ref_normalize_db",
                settings.default_ref_normalize_db,
            ),
            "ref_normalize_db",
        ),
        ref_ensure_max=bool(
            _coalesce(
                opts.ref_ensure_max,
                _extra(payload, "ref_ensure_max"),
                settings.default_ref_ensure_max,
            )
        ),
        num_candidates=_as_int(
            _coalesce(
                opts.num_candidates,
                _extra(payload, "num_candidates"),
                settings.default_num_candidates,
            ),
            "num_candidates",
        ),
        decode_mode=str(
            _coalesce(
                opts.decode_mode, _extra(payload, "decode_mode"), settings.default_decode_mode
            )
        ),
        seconds=_as_optional_float(seconds, "seconds"),
        duration_scale=duration_scale,
        min_seconds=_as_float(
            _coalesce(
                opts.min_seconds, _extra(payload, "min_seconds"), settings.default_min_seconds
            ),
            "min_seconds",
        ),
        max_seconds=_as_float(
            _coalesce(
                opts.max_seconds,
                _extra(payload, "max_seconds"),
                settings.default_max_seconds,
                V4_DEFAULT_MAX_SECONDS,
            ),
            "max_seconds",
        ),
        max_ref_seconds=_as_optional_float(
            _explicit_option(
                payload,
                "max_ref_seconds",
                settings.default_max_ref_seconds,
            ),
            "max_ref_seconds",
        ),
        max_text_len=_as_optional_int(
            _coalesce(opts.max_text_len, _extra(payload, "max_text_len"), None),
            "max_text_len",
        ),
        max_caption_len=_as_optional_int(
            _coalesce(opts.max_caption_len, _extra(payload, "max_caption_len"), None),
            "max_caption_len",
        ),
        num_steps=_as_int(
            _coalesce(
                opts.num_steps,
                _extra(payload, "num_steps"),
                settings.default_num_steps,
                V4_DEFAULT_NUM_STEPS,
            ),
            "num_steps",
        ),
        cfg_scale_text=_as_float(
            _coalesce(
                opts.cfg_scale_text,
                _extra(payload, "cfg_scale_text"),
                settings.default_cfg_scale_text,
            ),
            "cfg_scale_text",
        ),
        cfg_scale_caption=_as_float(
            _coalesce(
                opts.cfg_scale_caption,
                _extra(payload, "cfg_scale_caption"),
                settings.default_cfg_scale_text,
            ),
            "cfg_scale_caption",
        ),
        cfg_scale_speaker=_as_float(
            _coalesce(
                opts.cfg_scale_speaker,
                _extra(payload, "cfg_scale_speaker"),
                settings.default_cfg_scale_speaker,
            ),
            "cfg_scale_speaker",
        ),
        cfg_guidance_mode=str(
            _coalesce(
                opts.cfg_guidance_mode,
                _extra(payload, "cfg_guidance_mode"),
                settings.default_cfg_guidance_mode,
            )
        ),
        cfg_scale=_as_optional_float(
            _coalesce(opts.cfg_scale, _extra(payload, "cfg_scale"), None),
            "cfg_scale",
        ),
        cfg_min_t=_as_float(
            _coalesce(opts.cfg_min_t, _extra(payload, "cfg_min_t"), settings.default_cfg_min_t),
            "cfg_min_t",
        ),
        cfg_max_t=_as_float(
            _coalesce(opts.cfg_max_t, _extra(payload, "cfg_max_t"), settings.default_cfg_max_t),
            "cfg_max_t",
        ),
        truncation_factor=_as_optional_float(
            _coalesce(opts.truncation_factor, _extra(payload, "truncation_factor"), None),
            "truncation_factor",
        ),
        rescale_k=_as_optional_float(
            _coalesce(opts.rescale_k, _extra(payload, "rescale_k"), None),
            "rescale_k",
        ),
        rescale_sigma=_as_optional_float(
            _coalesce(opts.rescale_sigma, _extra(payload, "rescale_sigma"), None),
            "rescale_sigma",
        ),
        context_kv_cache=bool(
            _coalesce(
                opts.context_kv_cache,
                _extra(payload, "context_kv_cache"),
                settings.default_context_kv_cache,
            )
        ),
        speaker_kv_scale=_as_optional_float(
            _coalesce(opts.speaker_kv_scale, _extra(payload, "speaker_kv_scale"), None),
            "speaker_kv_scale",
        ),
        speaker_kv_min_t=_as_optional_float(
            _coalesce(opts.speaker_kv_min_t, _extra(payload, "speaker_kv_min_t"), None),
            "speaker_kv_min_t",
        ),
        speaker_kv_max_layers=_as_optional_int(
            _coalesce(
                opts.speaker_kv_max_layers,
                _extra(payload, "speaker_kv_max_layers"),
                None,
            ),
            "speaker_kv_max_layers",
        ),
        seed=_as_optional_int(_coalesce(opts.seed, _extra(payload, "seed"), None), "seed"),
        t_schedule_mode=str(
            _coalesce(
                opts.t_schedule_mode,
                _extra(payload, "t_schedule_mode"),
                settings.default_t_schedule_mode,
            )
        ),
        sway_coeff=_as_float(
            _coalesce(opts.sway_coeff, _extra(payload, "sway_coeff"), settings.default_sway_coeff),
            "sway_coeff",
        ),
        trim_tail=bool(
            _coalesce(opts.trim_tail, _extra(payload, "trim_tail"), settings.default_trim_tail)
        ),
        tail_window_size=_as_int(
            _coalesce(
                opts.tail_window_size,
                _extra(payload, "tail_window_size"),
                settings.default_tail_window_size,
            ),
            "tail_window_size",
        ),
        tail_std_threshold=_as_float(
            _coalesce(
                opts.tail_std_threshold,
                _extra(payload, "tail_std_threshold"),
                settings.default_tail_std_threshold,
            ),
            "tail_std_threshold",
        ),
        tail_mean_threshold=_as_float(
            _coalesce(
                opts.tail_mean_threshold,
                _extra(payload, "tail_mean_threshold"),
                settings.default_tail_mean_threshold,
            ),
            "tail_mean_threshold",
        ),
        lora_adapter=_as_optional_str(
            _coalesce(opts.lora_adapter, _extra(payload, "lora_adapter"), None),
            "lora_adapter",
        ),
    )


def _build_sampling_request_v5(payload: SpeechRequest, voice: VoiceSpec) -> SamplingRequestV5:
    opts = payload.irodori

    duration_scale = _as_float(
        _coalesce(
            opts.duration_scale,
            _extra(payload, "duration_scale"),
            settings.default_duration_scale,
        ),
        "duration_scale",
    )
    if payload.speed != 1.0:
        duration_scale = duration_scale / float(payload.speed)

    seconds = _coalesce(opts.seconds, _extra(payload, "seconds"), None)
    if seconds is not None and payload.speed != 1.0:
        seconds = _as_float(seconds, "seconds") / float(payload.speed)

    voice_caption = _as_optional_str(
        _coalesce(opts.voice_caption, _extra(payload, "voice_caption"), None),
        "voice_caption",
    )
    # フォーク追加分: 声質の説明を使えない組み合わせでは、読み上げを失敗させずに
    # 声質の説明だけを外して続ける。
    if voice_caption is not None:
        if not runtime_manager.selected_voice_caption_supported:
            logger.warning(
                "voice_caption dropped: the selected model does not support voice captions"
            )
            voice_caption = None
        elif _voice_has_reference(voice):
            logger.warning(
                "voice_caption dropped: voice %r has a reference, which cannot be combined "
                "with a voice caption",
                voice.voice_id,
            )
            voice_caption = None

    return SamplingRequestV5(
        text=payload.input,
        voice_caption=voice_caption,
        style_caption=_as_optional_str(
            _coalesce(opts.style_caption, _extra(payload, "style_caption"), None),
            "style_caption",
        ),
        ref_wav=voice.ref_wav,
        ref_wavs=None if voice.ref_wavs is None else list(voice.ref_wavs),
        ref_latent=voice.ref_latent,
        ref_latents=None if voice.ref_latents is None else list(voice.ref_latents),
        ref_embed=voice.ref_embed,
        ref_normalize_db=_as_optional_float(
            _explicit_option(
                payload,
                "ref_normalize_db",
                settings.default_ref_normalize_db,
            ),
            "ref_normalize_db",
        ),
        ref_ensure_max=bool(
            _coalesce(
                opts.ref_ensure_max,
                _extra(payload, "ref_ensure_max"),
                settings.default_ref_ensure_max,
            )
        ),
        num_candidates=_as_int(
            _coalesce(
                opts.num_candidates,
                _extra(payload, "num_candidates"),
                settings.default_num_candidates,
            ),
            "num_candidates",
        ),
        decode_mode=str(
            _coalesce(
                opts.decode_mode, _extra(payload, "decode_mode"), settings.default_decode_mode
            )
        ),
        seconds=_as_optional_float(seconds, "seconds"),
        duration_scale=duration_scale,
        min_seconds=_as_float(
            _coalesce(
                opts.min_seconds, _extra(payload, "min_seconds"), settings.default_min_seconds
            ),
            "min_seconds",
        ),
        max_seconds=_as_optional_float(
            _explicit_option(payload, "max_seconds", settings.default_max_seconds),
            "max_seconds",
        ),
        max_ref_seconds=_as_optional_float(
            _explicit_option(
                payload,
                "max_ref_seconds",
                settings.default_max_ref_seconds,
            ),
            "max_ref_seconds",
        ),
        max_text_len=_as_optional_int(
            _coalesce(opts.max_text_len, _extra(payload, "max_text_len"), None),
            "max_text_len",
        ),
        max_voice_len=_as_optional_int(
            _coalesce(opts.max_voice_len, _extra(payload, "max_voice_len"), None),
            "max_voice_len",
        ),
        max_style_len=_as_optional_int(
            _coalesce(opts.max_style_len, _extra(payload, "max_style_len"), None),
            "max_style_len",
        ),
        num_steps=_as_optional_int(
            _coalesce(opts.num_steps, _extra(payload, "num_steps"), settings.default_num_steps),
            "num_steps",
        ),
        cfg_scale_text=_as_float(
            _coalesce(
                opts.cfg_scale_text,
                _extra(payload, "cfg_scale_text"),
                settings.default_cfg_scale_text,
            ),
            "cfg_scale_text",
        ),
        cfg_scale_speaker=_as_float(
            _coalesce(
                opts.cfg_scale_speaker,
                _extra(payload, "cfg_scale_speaker"),
                settings.default_cfg_scale_speaker,
            ),
            "cfg_scale_speaker",
        ),
        cfg_scale_voice=_as_float(
            _coalesce(
                opts.cfg_scale_voice,
                _extra(payload, "cfg_scale_voice"),
                settings.default_cfg_scale_voice,
            ),
            "cfg_scale_voice",
        ),
        cfg_scale_style=_as_float(
            _coalesce(
                opts.cfg_scale_style,
                _extra(payload, "cfg_scale_style"),
                settings.default_cfg_scale_style,
            ),
            "cfg_scale_style",
        ),
        cfg_scale_tag=_as_float(
            _coalesce(
                opts.cfg_scale_tag,
                _extra(payload, "cfg_scale_tag"),
                settings.default_cfg_scale_tag,
            ),
            "cfg_scale_tag",
        ),
        cfg_guidance_mode=str(
            _coalesce(
                opts.cfg_guidance_mode,
                _extra(payload, "cfg_guidance_mode"),
                settings.default_cfg_guidance_mode,
            )
        ),
        cfg_min_t=_as_float(
            _coalesce(opts.cfg_min_t, _extra(payload, "cfg_min_t"), settings.default_cfg_min_t),
            "cfg_min_t",
        ),
        cfg_max_t=_as_float(
            _coalesce(opts.cfg_max_t, _extra(payload, "cfg_max_t"), settings.default_cfg_max_t),
            "cfg_max_t",
        ),
        **{
            name: _as_float(value, name)
            for name in ("cfg_min_t_voice", "cfg_min_t_style", "cfg_min_t_tag")
            if (value := _coalesce(getattr(opts, name), _extra(payload, name))) is not None
        },
        **(
            {}
            if (mode := _coalesce(opts.speaker_uncond_mode, _extra(payload, "speaker_uncond_mode")))
            is None
            else {"speaker_uncond_mode": str(mode)}
        ),
        truncation_factor=_as_optional_float(
            _coalesce(opts.truncation_factor, _extra(payload, "truncation_factor"), None),
            "truncation_factor",
        ),
        rescale_k=_as_optional_float(
            _coalesce(opts.rescale_k, _extra(payload, "rescale_k"), None),
            "rescale_k",
        ),
        rescale_sigma=_as_optional_float(
            _coalesce(opts.rescale_sigma, _extra(payload, "rescale_sigma"), None),
            "rescale_sigma",
        ),
        context_kv_cache=bool(
            _coalesce(
                opts.context_kv_cache,
                _extra(payload, "context_kv_cache"),
                settings.default_context_kv_cache,
            )
        ),
        # 指定されたときだけ渡し、無ければモデル側の既定（有効）に任せる。
        **{
            name: bool(value)
            for name in ("rf_cuda_graph", "mf_cuda_graph")
            if (value := _coalesce(getattr(opts, name), _extra(payload, name))) is not None
        },
        speaker_kv_scale=_as_optional_float(
            _coalesce(opts.speaker_kv_scale, _extra(payload, "speaker_kv_scale"), None),
            "speaker_kv_scale",
        ),
        speaker_kv_min_t=_as_optional_float(
            _coalesce(opts.speaker_kv_min_t, _extra(payload, "speaker_kv_min_t"), None),
            "speaker_kv_min_t",
        ),
        speaker_kv_max_layers=_as_optional_int(
            _coalesce(
                opts.speaker_kv_max_layers,
                _extra(payload, "speaker_kv_max_layers"),
                None,
            ),
            "speaker_kv_max_layers",
        ),
        seed=_as_optional_int(_coalesce(opts.seed, _extra(payload, "seed"), None), "seed"),
        t_schedule_mode=str(
            _coalesce(
                opts.t_schedule_mode,
                _extra(payload, "t_schedule_mode"),
                settings.default_t_schedule_mode,
            )
        ),
        sway_coeff=_as_float(
            _coalesce(opts.sway_coeff, _extra(payload, "sway_coeff"), settings.default_sway_coeff),
            "sway_coeff",
        ),
        trim_tail=bool(
            _coalesce(opts.trim_tail, _extra(payload, "trim_tail"), settings.default_trim_tail)
        ),
        tail_window_size=_as_int(
            _coalesce(
                opts.tail_window_size,
                _extra(payload, "tail_window_size"),
                settings.default_tail_window_size,
            ),
            "tail_window_size",
        ),
        tail_std_threshold=_as_float(
            _coalesce(
                opts.tail_std_threshold,
                _extra(payload, "tail_std_threshold"),
                settings.default_tail_std_threshold,
            ),
            "tail_std_threshold",
        ),
        tail_mean_threshold=_as_float(
            _coalesce(
                opts.tail_mean_threshold,
                _extra(payload, "tail_mean_threshold"),
                settings.default_tail_mean_threshold,
            ),
            "tail_mean_threshold",
        ),
        lora_adapter=_as_optional_str(
            _coalesce(opts.lora_adapter, _extra(payload, "lora_adapter"), None),
            "lora_adapter",
        ),
    )


def _validate_sampling_request(request: Any) -> None:
    if request.duration_scale <= 0:
        raise HTTPException(status_code=400, detail="duration_scale must be greater than 0.")
    if request.max_seconds is not None and request.max_seconds < request.min_seconds:
        raise HTTPException(
            status_code=400, detail="max_seconds must be greater than or equal to min_seconds."
        )
    if request.ref_wav is not None and request.ref_wavs:
        raise HTTPException(status_code=400, detail="ref_wav and ref_wavs cannot be combined.")
    if request.ref_latent is not None and request.ref_latents:
        raise HTTPException(
            status_code=400,
            detail="ref_latent and ref_latents cannot be combined.",
        )
    has_wav = request.ref_wav is not None or bool(request.ref_wavs)
    has_latent = request.ref_latent is not None or bool(request.ref_latents)
    if has_wav and has_latent:
        raise HTTPException(
            status_code=400,
            detail="Waveform and latent references cannot be combined.",
        )
    if request.ref_embed is not None and (has_wav or has_latent):
        raise HTTPException(
            status_code=400,
            detail="ref_embed cannot be combined with waveform or latent references.",
        )


def _extra(payload: SpeechRequest, key: str) -> Any:
    extra = payload.model_extra or {}
    if not isinstance(extra, Mapping):
        return None
    return extra.get(key)


def _explicit_option(payload: SpeechRequest, key: str, default: Any) -> Any:
    if key in payload.irodori.model_fields_set:
        return getattr(payload.irodori, key)
    extra = payload.model_extra or {}
    if isinstance(extra, Mapping) and key in extra:
        return extra[key]
    return default


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc


def _as_optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _as_float(value, name)


def _as_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _as_optional_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _as_int(value, name)


def _as_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        raise ValueError(f"{name} must be non-empty when specified.")
    return text


def _as_reference_paths(value: Any, name: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value:
        raise HTTPException(status_code=400, detail=f"{name} must be a non-empty array.")
    paths: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise HTTPException(
                status_code=400,
                detail=f"{name} entries must be non-empty strings.",
            )
        paths.append(item.strip())
    return tuple(paths)


def _coalesce(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def openai_error_response(message: str, *, status_code: int, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": None,
            }
        },
    )
