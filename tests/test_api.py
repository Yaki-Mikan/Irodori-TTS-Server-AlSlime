from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
from io import BytesIO
from pathlib import Path

import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from irodori_openai_tts import app as main
from irodori_openai_tts import inline_reference
from irodori_openai_tts.inline_reference import InlineReferenceStore
from irodori_openai_tts.runtime import (
    RuntimeGenerationChangedError,
    RuntimeInUseError,
    RuntimeLoadTimeoutError,
)
from irodori_openai_tts.voices import VoiceRegistry
from irodori_tts.inference_runtime import SamplingResult as SamplingResultV5
from irodori_tts_v4.inference_runtime import SamplingResult as SamplingResultV4

V4_SMALL = "Aratako/Irodori-TTS-v4-Small"
V5_SMALL = "Aratako/Irodori-TTS-v5-Small"
V5_SMALL_MF = "Aratako/Irodori-TTS-v5-Small-MF"


class FakeRuntime:
    def __init__(self, exc: BaseException | None = None, generation: str = "v5") -> None:
        self.exc = exc
        self.generation = generation
        self.requests = []
        self.texts: list[str] = []
        self.thread_ids: list[int] = []

    def synthesize(self, req, *, log_fn=None):
        self.requests.append(req)
        self.texts.append(req.text)
        self.thread_ids.append(threading.get_ident())
        if self.exc is not None:
            raise self.exc
        if log_fn is not None:
            log_fn("fake synthesize")
        audio = torch.zeros(1, max(1, len(req.text)) * 10)
        result_type = SamplingResultV5 if self.generation == "v5" else SamplingResultV4
        return result_type(
            audio=audio,
            audios=[audio],
            sample_rate=1000,
            stage_timings=[],
            total_to_decode=0.1,
            used_seed=123,
            messages=[],
        )


class FakeRuntimeManager:
    def __init__(
        self,
        runtime=None,
        exc: BaseException | None = None,
        selected_checkpoint: str = V5_SMALL,
        loaded_generation: str | None = None,
    ) -> None:
        self.runtime = runtime
        self.exc = exc
        # 読み込み済みのランタイムの世代。None は選んでいるモデルと同じ。
        self.loaded_generation = loaded_generation
        self.checkpoint_path = None
        self.is_loaded = runtime is not None
        self.is_loading = exc is not None
        self.selected_checkpoint = selected_checkpoint
        self.thread_ids: list[int] = []
        self.switched: list[tuple[str, bool]] = []
        self.unload_calls = 0

    def _entry(self):
        return main.catalog_entry(self.selected_checkpoint)

    @property
    def selected_generation(self) -> str:
        entry = self._entry()
        return "v4" if entry is None else entry.generation

    @property
    def selected_voice_caption_supported(self) -> bool:
        entry = self._entry()
        return True if entry is None else entry.voice_caption_supported

    @property
    def selected_meanflow(self) -> bool:
        entry = self._entry()
        return False if entry is None else entry.meanflow

    def get(self, generation=None):
        self.thread_ids.append(threading.get_ident())
        if self.exc is not None:
            raise self.exc
        loaded = self.loaded_generation or self.selected_generation
        if generation is not None and generation != loaded:
            raise RuntimeGenerationChangedError()
        return self.runtime

    def unload(self):
        self.unload_calls += 1
        self.runtime = None
        self.is_loaded = False

    def switch(self, checkpoint: str, load: bool):
        self.switched.append((checkpoint, load))
        self.selected_checkpoint = checkpoint
        self.is_loaded = load

    def delete_if_unused(self, checkpoint, delete):
        if self.selected_checkpoint == checkpoint and (self.is_loaded or self.is_loading):
            raise RuntimeInUseError("Checkpoint is loaded; unload it first.")
        return delete()


class FakeDownloader:
    def __init__(self, downloading: str | None = None, start_result: str = "started") -> None:
        self.downloading = downloading
        self.start_result = start_result
        self.started: list[str] = []

    def state(self):
        return {"active": self.downloading is not None, "checkpoint": self.downloading, "phase": "model"}

    def delete(self, checkpoint):
        if self.is_downloading(checkpoint):
            raise main.model_store.DownloadBusyError("Checkpoint is still downloading.")
        return main.model_store.delete_checkpoint(main.settings, checkpoint)

    def is_downloading(self, checkpoint=None):
        if self.downloading is None:
            return False
        return checkpoint is None or checkpoint == self.downloading

    def start(self, checkpoint: str):
        if main.catalog_entry(checkpoint) is None:
            raise ValueError(f"Unknown checkpoint: {checkpoint}")
        if self.downloading is not None:
            raise main.model_store.DownloadBusyError("busy")
        self.started.append(checkpoint)
        return self.start_result


class NeverAvailableSemaphore:
    async def acquire(self):
        await asyncio.sleep(1)

    def release(self):
        raise AssertionError("release should not be called when acquire times out")


class RecordingSemaphore:
    def __init__(self) -> None:
        self.released = False

    async def acquire(self):
        return True

    def release(self):
        self.released = True


def sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        event = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
        data = next(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
        events.append((event, json.loads(data)))
    return events


def test_health_does_not_load_model(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager())

    response = TestClient(main.app).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["runtime"]["loaded"] is False
    assert body["runtime"]["loading"] is False
    assert body["runtime"]["max_concurrent_synthesis"] == 1
    assert body["runtime"]["synthesis_wait_timeout"] == 300.0
    assert body["voices"]["dir_exists"] is True
    assert body["defaults"]["chunk_min_chars"] == main.settings.default_chunk_min_chars
    assert body["defaults"]["first_sentence_chunk_min_chars"] is None


def test_models_lists_configured_model():
    response = TestClient(main.app).get("/v1/models")

    assert response.status_code == 200
    data = response.json()["data"]
    assert len(data) == 1
    assert data[0]["id"] == main.settings.model_name


def test_auth_required_when_api_key_is_configured(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "secret")
    client = TestClient(main.app)

    missing = client.get("/v1/models")
    wrong = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    ok = client.get("/v1/models", headers={"Authorization": "Bearer secret"})

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert ok.status_code == 200


def test_voice_upload_list_get_replace_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    client = TestClient(main.app)

    created = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.wav", b"old", "audio/wav")},
        data={"voice_id": "sample"},
    )
    listed = client.get("/v1/audio/voices")
    fetched = client.get("/v1/audio/voices/sample")
    replaced = client.put(
        "/v1/audio/voices/sample",
        files={"file": ("sample.flac", b"new", "audio/flac")},
    )
    deleted = client.delete("/v1/audio/voices/sample")
    missing = client.get("/v1/audio/voices/sample")

    assert created.status_code == 201
    assert created.json()["filename"] == "sample.wav"
    assert any(item["id"] == "sample" for item in listed.json()["data"])
    assert fetched.status_code == 200
    assert replaced.status_code == 200
    assert replaced.json()["filename"] == "sample.flac"
    assert not (tmp_path / "sample.wav").exists()
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert missing.status_code == 404


def test_voice_upload_rejects_duplicate_bad_id_and_bad_extension(monkeypatch):
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    client = TestClient(main.app)

    assert (
        client.post(
            "/v1/audio/voices",
            files={"file": ("sample.wav", b"old", "audio/wav")},
            data={"voice_id": "sample"},
        ).status_code
        == 201
    )

    duplicate = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.wav", b"old", "audio/wav")},
        data={"voice_id": "sample"},
    )
    bad_id = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.wav", b"old", "audio/wav")},
        data={"voice_id": "../sample"},
    )
    bad_extension = client.post(
        "/v1/audio/voices",
        files={"file": ("sample.txt", b"text", "text/plain")},
        data={"voice_id": "text"},
    )

    assert duplicate.status_code == 409
    assert bad_id.status_code == 400
    assert bad_extension.status_code == 400


def test_speech_returns_503_when_model_is_loading(monkeypatch):
    monkeypatch.setattr(
        main,
        "runtime_manager",
        FakeRuntimeManager(exc=RuntimeLoadTimeoutError("Model is still loading.")),
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 503
    assert "Model is still loading" in response.json()["error"]["message"]


def test_speech_stream_format_sse_emits_audio_chunk(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert runtime.texts == ["こんにちは。"]
    events = sse_events(response.text)
    assert [event for event, _data in events] == ["audio_chunk", "done"]
    audio_chunk = events[0][1]
    assert audio_chunk["index"] == 0
    assert audio_chunk["text"] == "こんにちは。"
    assert audio_chunk["format"] == "wav"
    assert audio_chunk["media_type"] == "audio/wav"
    assert audio_chunk["seed"] == 123
    assert audio_chunk["total_to_decode"] == 0.1
    assert base64.b64decode(audio_chunk["audio_base64"]).startswith(b"RIFF")
    assert events[1][1] == {"chunks": 1}


def test_speech_rejects_unknown_stream_format_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "stream_format": "jsonl",
        },
    )

    assert response.status_code == 400
    assert "stream_format" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_unsupported_model_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "input": "こんにちは。",
            "voice": "none",
        },
    )

    assert response.status_code == 400
    assert "Unsupported model" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_whitespace_input_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "   \n\t ",
            "voice": "none",
        },
    )

    assert response.status_code == 400
    assert "non-whitespace" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_unknown_response_format(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "xyz",
        },
    )

    assert response.status_code == 400
    assert "Unsupported response_format" in response.json()["error"]["message"]
    assert runtime.texts == []


def test_speech_rejects_invalid_duration_scale_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"duration_scale": 0},
        },
    )

    assert response.status_code == 400
    assert "duration_scale" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_rejects_invalid_duration_range_before_loading_runtime(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"min_seconds": 10, "max_seconds": 1},
        },
    )

    assert response.status_code == 400
    assert "max_seconds" in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


@pytest.mark.parametrize(
    "field",
    ["duration_scale", "chunk_min_chars", "first_sentence_chunk_min_chars", "ref_normalize_db"],
)
def test_speech_rejects_invalid_top_level_numeric_extra_before_loading_runtime(
    monkeypatch,
    field,
):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            field: "bad",
        },
    )

    assert response.status_code == 400
    assert field in response.json()["error"]["message"]
    assert manager.thread_ids == []
    assert runtime.texts == []


def test_speech_returns_400_when_runtime_rejects_request(monkeypatch):
    runtime = FakeRuntime(exc=ValueError("runtime validation failed"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 400
    assert "runtime validation failed" in response.json()["error"]["message"]


def test_speech_returns_400_when_lora_adapter_is_missing(monkeypatch):
    runtime = FakeRuntime(exc=FileNotFoundError("LoRA adapter directory not found"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"lora_adapter": "/missing/adapter"},
        },
    )

    assert response.status_code == 400
    assert "LoRA adapter directory not found" in response.json()["error"]["message"]


def test_speech_returns_400_when_lora_conflicts_with_compile(monkeypatch):
    runtime = FakeRuntime(exc=RuntimeError("Dynamic LoRA loading is not compatible"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"lora_adapter": "/models/adapters/speaker-a"},
        },
    )

    assert response.status_code == 400
    assert "Dynamic LoRA loading is not compatible" in response.json()["error"]["message"]


def test_speech_uses_uploaded_voice_and_returns_headers(tmp_path, monkeypatch):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "speaker",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert response.headers["x-irodori-seed"] == "123"
    assert response.headers["x-irodori-total-to-decode"] == "0.100000"
    assert response.content.startswith(b"RIFF")
    assert runtime.texts == ["こんにちは。"]


def test_speech_passes_lora_adapter_option(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "irodori": {"lora_adapter": "/models/adapters/speaker-a"},
        },
    )

    assert response.status_code == 200
    assert runtime.requests[0].lora_adapter == "/models/adapters/speaker-a"


@pytest.mark.parametrize(
    ("field", "paths"),
    [
        ("ref_wavs", ["/voices/clip-1.wav", "/voices/clip-2.wav"]),
        ("ref_latents", ["/voices/clip-1.pt", "/voices/clip-2.pt"]),
    ],
)
def test_speech_passes_multiple_reference_options(monkeypatch, field, paths):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "irodori": {field: paths},
        },
    )

    assert response.status_code == 200
    assert getattr(runtime.requests[0], field) == paths
    assert runtime.requests[0].max_ref_seconds is None


@pytest.mark.parametrize("value", [[], [""], "clip.wav"])
def test_speech_rejects_invalid_multiple_reference_options(monkeypatch, value):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "ref_wavs": value,
        },
    )

    assert response.status_code in {400, 422}
    assert manager.thread_ids == []
    assert runtime.requests == []


@pytest.mark.parametrize(
    "irodori",
    [
        {"ref_wav": "/voices/one.wav", "ref_wavs": ["/voices/two.wav"]},
        {"ref_latent": "/voices/one.pt", "ref_latents": ["/voices/two.pt"]},
        {"ref_wavs": ["/voices/one.wav"], "ref_latents": ["/voices/one.pt"]},
        {"no_ref": True, "ref_wavs": ["/voices/one.wav"]},
        {"ref_embed": "/voices/speaker.safetensors", "ref_wavs": ["/voices/one.wav"]},
    ],
)
def test_speech_rejects_conflicting_reference_options_before_loading_runtime(monkeypatch, irodori):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "irodori": irodori,
        },
    )

    assert response.status_code == 400
    assert manager.thread_ids == []
    assert runtime.requests == []


def test_speech_runs_model_load_and_synthesis_in_executor(monkeypatch):
    runtime = FakeRuntime()
    manager = FakeRuntimeManager(runtime=runtime)
    monkeypatch.setattr(main, "runtime_manager", manager)
    caller_thread = threading.get_ident()

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert manager.thread_ids
    assert runtime.thread_ids
    assert caller_thread not in manager.thread_ids
    assert caller_thread not in runtime.thread_ids


def test_speech_returns_503_when_synthesis_queue_times_out(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "synthesis_wait_timeout", 0.01)
    monkeypatch.setattr(main.settings, "max_concurrent_synthesis", 1)
    monkeypatch.setattr(main, "_synthesis_semaphore", NeverAvailableSemaphore())
    monkeypatch.setattr(main, "_synthesis_semaphore_limit", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
        },
    )

    assert response.status_code == 503
    assert "Synthesis queue is full" in response.json()["error"]["message"]
    assert runtime.texts == []


def test_speech_stream_format_sse_returns_queue_timeout_as_error_event(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "synthesis_wait_timeout", 0.01)
    monkeypatch.setattr(main.settings, "max_concurrent_synthesis", 1)
    monkeypatch.setattr(main, "_synthesis_semaphore", NeverAvailableSemaphore())
    monkeypatch.setattr(main, "_synthesis_semaphore_limit", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert sse_events(response.text) == [
        (
            "error",
            {
                "error": {
                    "message": "Synthesis queue is full. Retry after a moment. timeout=0.0s",
                    "type": "server_error",
                    "param": None,
                    "code": "synthesis_queue_timeout",
                }
            },
        )
    ]
    assert runtime.texts == []


def test_speech_stream_format_sse_returns_runtime_error_event(monkeypatch):
    runtime = FakeRuntime(exc=ValueError("runtime validation failed"))
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert sse_events(response.text) == [
        (
            "error",
            {
                "error": {
                    "message": "runtime validation failed",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "invalid_request",
                }
            },
        )
    ]


def test_speech_stream_format_sse_releases_slot_before_yielding_chunk(monkeypatch):
    semaphore = RecordingSemaphore()
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    async def fake_acquire_synthesis_slot():
        await semaphore.acquire()
        return semaphore

    monkeypatch.setattr(main, "_acquire_synthesis_slot", fake_acquire_synthesis_slot)

    async def run_test():
        response = main._stream_speech_response(
            main.SamplingRequestV4(text="こんにちは。", no_ref=True),
            ["こんにちは。"],
            "wav",
            0.0,
        )
        chunk = await response.body_iterator.__anext__()
        assert chunk.startswith("event: audio_chunk\n")
        assert semaphore.released is True

    asyncio.run(run_test())


def test_speech_stream_format_sse_holds_slot_until_cancelled_synthesis_finishes(monkeypatch):
    semaphore = RecordingSemaphore()

    async def run_test():
        started = asyncio.Event()
        release_synthesis = asyncio.Event()
        main_thread_loop = asyncio.get_running_loop()

        class SlowRuntime:
            def synthesize(self, req, *, log_fn=None):
                main_thread_loop.call_soon_threadsafe(started.set)
                asyncio.run_coroutine_threadsafe(
                    release_synthesis.wait(), main_thread_loop
                ).result()
                audio = torch.zeros(1, max(1, len(req.text)) * 10)
                return SamplingResultV4(
                    audio=audio,
                    audios=[audio],
                    sample_rate=1000,
                    stage_timings=[],
                    total_to_decode=0.1,
                    used_seed=123,
                    messages=[],
                )

        monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=SlowRuntime()))

        response = main._stream_speech_response(
            main.SamplingRequestV4(text="こんにちは。", no_ref=True),
            ["こんにちは。"],
            "wav",
            0.0,
        )
        stream = response.body_iterator
        task = asyncio.create_task(stream.__anext__())

        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0)
        assert semaphore.released is False

        release_synthesis.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert semaphore.released is True

    async def fake_acquire_synthesis_slot():
        await semaphore.acquire()
        return semaphore

    monkeypatch.setattr(main, "_acquire_synthesis_slot", fake_acquire_synthesis_slot)

    asyncio.run(run_test())


def test_speech_chunking_can_be_disabled_per_request(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": False,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [text]


def test_speech_chunking_splits_only_after_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 35,
            },
        },
    )

    assert response.status_code == 200
    assert len(runtime.texts) == 2
    assert runtime.texts[0].endswith("。")
    assert runtime.texts[1] == "最後です。"


def test_speech_chunking_uses_first_sentence_min_chars_only_for_first_split(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "default_first_sentence_chunk_min_chars", 10)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "最初は速く、すぐ返します。次は長くて、通常のままです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
                "first_sentence_chunk_min_chars": 1,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [
        "最初は速く、",
        "すぐ返します。次は長くて、通常のままです。",
    ]


def test_speech_chunking_uses_default_first_sentence_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "default_first_sentence_chunk_min_chars", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "最初は速く、すぐ返します。次は長くて、通常のままです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [
        "最初は速く、",
        "すぐ返します。次は長くて、通常のままです。",
    ]


def test_speech_chunking_explicit_null_disables_default_first_sentence_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    monkeypatch.setattr(main.settings, "default_first_sentence_chunk_min_chars", 1)

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "最初は速く、すぐ返します。次は長くて、通常のままです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
                "first_sentence_chunk_min_chars": None,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == ["最初は速く、すぐ返します。次は長くて、通常のままです。"]


def test_speech_chunking_does_not_split_shorter_first_sentence(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "短い。これは続きです。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 80,
                "first_sentence_chunk_min_chars": 10,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == ["短い。これは続きです。"]


def test_speech_stream_format_sse_emits_each_chunk(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "stream_format": "sse",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 35,
            },
        },
    )

    assert response.status_code == 200
    assert len(runtime.texts) == 2
    events = sse_events(response.text)
    assert [event for event, _data in events] == ["audio_chunk", "audio_chunk", "done"]
    assert [data["text"] for _event, data in events[:2]] == runtime.texts
    assert events[0][1]["index"] == 0
    assert events[1][1]["index"] == 1
    assert events[2][1] == {"chunks": 2}


def test_speech_chunking_skips_when_seconds_is_explicit(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    text = (
        "これは短い文です。これはまだ同じチャンクに残る文です。"
        "ここまでで十分長くなったので分割されます。最後です。"
    )

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": text,
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 35,
                "seconds": 5.0,
            },
        },
    )

    assert response.status_code == 200
    assert runtime.texts == [text]


def test_speech_rejects_invalid_chunk_min_chars(monkeypatch):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "chunk_min_chars": 0,
            },
        },
    )

    assert response.status_code == 400
    assert "chunk_min_chars" in response.json()["error"]["message"]


@pytest.mark.parametrize("value", [0, -1])
def test_speech_rejects_invalid_first_sentence_chunk_min_chars(monkeypatch, value):
    runtime = FakeRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))

    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={
            "model": "irodori-tts",
            "input": "こんにちは。",
            "voice": "none",
            "response_format": "wav",
            "irodori": {
                "chunking_enabled": True,
                "first_sentence_chunk_min_chars": value,
            },
        },
    )

    assert response.status_code == 400
    assert "first_sentence_chunk_min_chars" in response.json()["error"]["message"]
    assert runtime.texts == []


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        (0, [False] * 5),
        (1, [True] * 5),
        (3, [False, False, True, False, False]),
    ],
)
def test_empty_cache_due_follows_configured_interval(monkeypatch, interval, expected):
    monkeypatch.setattr(main.settings, "empty_cache_interval", interval)
    monkeypatch.setattr(main, "_synthesis_since_empty_cache", 0)

    assert [main._empty_cache_due() for _ in range(5)] == expected


def test_empty_cache_due_counts_failed_syntheses(monkeypatch):
    runtime = FakeRuntime(exc=RuntimeError("boom"))
    monkeypatch.setattr(main.settings, "empty_cache_interval", 2)
    monkeypatch.setattr(main, "_synthesis_since_empty_cache", 0)
    released: list[object] = []
    monkeypatch.setattr(main, "_release_device_cache", released.append)
    request = main._build_sampling_request(
        main.SpeechRequest(model="irodori-tts", input="こんにちは。", voice="none"),
        main.VoiceSpec(voice_id="none", no_ref=True),
        "v5",
    )

    for _ in range(2):
        with pytest.raises(RuntimeError):
            main._synthesize_once(runtime, request)

    assert released == [runtime]


@pytest.mark.parametrize("generation", ["v4", "v5"])
def test_openai_speed_maps_to_inverse_duration_scale(generation):
    payload = main.SpeechRequest(
        model="irodori-tts",
        input="こんにちは。",
        voice="none",
        speed=1.25,
    )
    voice = main.VoiceSpec(voice_id="none", no_ref=True)

    request = main._build_sampling_request(payload, voice, generation)

    assert request.duration_scale == 0.8


# ---- フォーク追加分: 参照音声のサーバー側Latent化（/v1/audio/voices/from-audio） ----


class FakeCodec:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def encode_waveform(self, waveform, sample_rate, *, normalize_db=None, ensure_max=None):
        self.calls.append(
            {
                "shape": tuple(waveform.shape),
                "sample_rate": int(sample_rate),
                "normalize_db": normalize_db,
                "ensure_max": ensure_max,
            }
        )
        steps = max(1, int(waveform.shape[-1]) // 1920)
        return torch.zeros(1, steps, 32, dtype=torch.float32)


class FakeCodecRuntime:
    def __init__(self) -> None:
        self.codec = FakeCodec()


def _reference_wav_bytes(seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buffer = BytesIO()
    sf.write(buffer, torch.zeros(int(seconds * sample_rate)).numpy(), sample_rate, format="WAV")
    return buffer.getvalue()


def test_from_audio_register_creates_latent_voice(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    runtime = FakeCodecRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    client = TestClient(main.app)

    response = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "register", "voice_id": "雪の声", "normalize_db": "-16"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["id"] == "雪の声"
    assert body["filename"] == "雪の声.pt"
    assert body["latent_dim"] == 32
    saved = tmp_path / "雪の声.pt"
    assert saved.is_file()
    latent = torch.load(saved, map_location="cpu", weights_only=True)
    assert latent.ndim == 2 and latent.shape[1] == 32
    assert runtime.codec.calls[0]["normalize_db"] == -16.0


def test_from_audio_download_returns_pt_without_normalization(monkeypatch):
    runtime = FakeCodecRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    client = TestClient(main.app)

    response = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "download"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/octet-stream")
    assert response.headers["x-irodori-latent-dim"] == "32"
    latent = torch.load(BytesIO(response.content), map_location="cpu", weights_only=True)
    assert latent.ndim == 2 and latent.shape[1] == 32
    assert runtime.codec.calls[0]["normalize_db"] is None
    assert runtime.codec.calls[0]["ensure_max"] is True


def test_from_audio_clips_selected_range_before_encode(monkeypatch):
    runtime = FakeCodecRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    client = TestClient(main.app)

    ok = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "download", "start_seconds": "0.25", "end_seconds": "0.75"},
        files={"file": ("ref.wav", _reference_wav_bytes(seconds=1.0, sample_rate=16000), "audio/wav")},
    )
    empty = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "download", "start_seconds": "2", "end_seconds": "1"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )

    assert ok.status_code == 200
    assert runtime.codec.calls[0]["shape"][-1] == 8000
    assert empty.status_code == 400


def test_from_audio_rejects_bad_mode_missing_voice_id_and_non_audio(monkeypatch):
    runtime = FakeCodecRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    client = TestClient(main.app)

    bad_mode = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "encode"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )
    missing_id = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "register"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )
    non_audio = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "download"},
        files={"file": ("latent.pt", b"binary", "application/octet-stream")},
    )

    assert bad_mode.status_code == 400
    assert missing_id.status_code == 400
    assert non_audio.status_code == 400
    assert runtime.codec.calls == []


def test_from_audio_duplicate_requires_replace(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    runtime = FakeCodecRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    client = TestClient(main.app)

    first = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "register", "voice_id": "dup"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )
    duplicate = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "register", "voice_id": "dup"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )
    replaced = client.post(
        "/v1/audio/voices/from-audio",
        data={"mode": "register", "voice_id": "dup", "replace": "true"},
        files={"file": ("ref.wav", _reference_wav_bytes(), "audio/wav")},
    )

    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert replaced.status_code == 201


def test_health_reports_audio_to_latent_capability(monkeypatch):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager())

    body = TestClient(main.app).get("/health").json()

    assert body["voice_api_capabilities"]["audio_to_latent"] is True


# ---- フォーク追加分: モデルの一覧・ダウンロード・削除 ----


def _stub_model_store(monkeypatch, downloaded: set[str], codec_downloaded: bool = True):
    monkeypatch.setattr(
        main.model_store, "is_checkpoint_downloaded", lambda checkpoint: checkpoint in downloaded
    )
    monkeypatch.setattr(
        main.model_store,
        "codec_summary",
        lambda settings: {"repo": settings.codec_repo, "approx_size_gb": 0.43, "downloaded": codec_downloaded},
    )


def test_runtime_models_lists_catalog_with_download_state(monkeypatch):
    monkeypatch.setattr(
        main,
        "runtime_manager",
        FakeRuntimeManager(runtime=FakeRuntime(generation="v4"), selected_checkpoint=V4_SMALL),
    )
    monkeypatch.setattr(main, "model_downloader", FakeDownloader())
    _stub_model_store(monkeypatch, {"Aratako/Irodori-TTS-v4-Small"})

    response = TestClient(main.app).get("/v1/runtime/models")

    assert response.status_code == 200
    body = response.json()
    by_checkpoint = {item["checkpoint"]: item for item in body["data"]}
    assert set(by_checkpoint) == {entry.checkpoint for entry in main.CATALOG}
    small = by_checkpoint["Aratako/Irodori-TTS-v4-Small"]
    assert small["downloaded"] is True
    assert small["loaded"] is True
    assert small["custom"] is False
    assert small["approx_size_gb"] == 3.1
    large = by_checkpoint["Aratako/Irodori-TTS-v4-Large"]
    assert large["downloaded"] is False
    assert large["loaded"] is False
    assert body["downloaded_count"] == 1
    assert body["codec"]["downloaded"] is True
    assert body["download"]["active"] is False
    assert body["runtime"]["selected_checkpoint"] == "Aratako/Irodori-TTS-v4-Small"


def test_runtime_models_prepends_custom_checkpoint(monkeypatch, tmp_path):
    local = tmp_path / "model.safetensors"
    local.write_bytes(b"x")
    monkeypatch.setattr(
        main, "runtime_manager", FakeRuntimeManager(selected_checkpoint=str(local))
    )
    monkeypatch.setattr(main, "model_downloader", FakeDownloader())
    _stub_model_store(monkeypatch, set())

    body = TestClient(main.app).get("/v1/runtime/models").json()

    first = body["data"][0]
    assert first["custom"] is True
    assert first["checkpoint"] == str(local)
    assert first["name"] == "model.safetensors"
    assert len(body["data"]) == len(main.CATALOG) + 1
    assert body["downloaded_count"] == 0


def test_download_runtime_model_starts_and_reports_states(monkeypatch):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager())
    downloader = FakeDownloader()
    monkeypatch.setattr(main, "model_downloader", downloader)
    client = TestClient(main.app)

    started = client.post(
        "/v1/runtime/models/download", json={"checkpoint": "Aratako/Irodori-TTS-v4-Large"}
    )
    assert started.status_code == 202
    assert started.json()["status"] == "started"
    assert downloader.started == ["Aratako/Irodori-TTS-v4-Large"]

    monkeypatch.setattr(main, "model_downloader", FakeDownloader(start_result="already_downloaded"))
    already = client.post(
        "/v1/runtime/models/download", json={"checkpoint": "Aratako/Irodori-TTS-v4-Small"}
    )
    assert already.status_code == 200
    assert already.json()["status"] == "already_downloaded"

    unknown = client.post("/v1/runtime/models/download", json={"checkpoint": "owner/other"})
    assert unknown.status_code == 400

    monkeypatch.setattr(main, "model_downloader", FakeDownloader(downloading="Aratako/Irodori-TTS-v4-Large"))
    busy = client.post(
        "/v1/runtime/models/download", json={"checkpoint": "Aratako/Irodori-TTS-v4-Small"}
    )
    assert busy.status_code == 409

    status = client.get("/v1/runtime/models/download/status")
    assert status.status_code == 200
    assert status.json()["checkpoint"] == "Aratako/Irodori-TTS-v4-Large"


def test_set_runtime_model_rejects_checkpoint_being_downloaded(monkeypatch):
    manager = FakeRuntimeManager()
    monkeypatch.setattr(main, "runtime_manager", manager)
    monkeypatch.setattr(
        main, "model_downloader", FakeDownloader(downloading="Aratako/Irodori-TTS-v4-Large")
    )

    response = TestClient(main.app).post(
        "/v1/runtime/model", json={"checkpoint": "Aratako/Irodori-TTS-v4-Large", "load": True}
    )

    assert response.status_code == 409
    assert manager.switched == []


def test_delete_runtime_model(monkeypatch):
    deleted: list[str] = []
    monkeypatch.setattr(
        main.model_store, "delete_checkpoint", lambda settings, checkpoint: deleted.append(checkpoint)
    )
    monkeypatch.setattr(main, "model_downloader", FakeDownloader())
    _stub_model_store(monkeypatch, {"Aratako/Irodori-TTS-v4-Small"})
    client = TestClient(main.app)

    # ロード中のモデルは消せない。
    monkeypatch.setattr(
        main,
        "runtime_manager",
        FakeRuntimeManager(runtime=FakeRuntime(generation="v4"), selected_checkpoint=V4_SMALL),
    )
    loaded = client.post(
        "/v1/runtime/models/delete", json={"checkpoint": "Aratako/Irodori-TTS-v4-Small"}
    )
    assert loaded.status_code == 409
    assert deleted == []

    unknown = client.post("/v1/runtime/models/delete", json={"checkpoint": "owner/other"})
    assert unknown.status_code == 400

    monkeypatch.setattr(
        main, "model_downloader", FakeDownloader(downloading="Aratako/Irodori-TTS-v4-Large")
    )
    downloading = client.post(
        "/v1/runtime/models/delete", json={"checkpoint": "Aratako/Irodori-TTS-v4-Large"}
    )
    assert downloading.status_code == 409

    # オフロード済みなら消え、一覧が返る。
    monkeypatch.setattr(main, "model_downloader", FakeDownloader())
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager())
    ok = client.post(
        "/v1/runtime/models/delete", json={"checkpoint": "Aratako/Irodori-TTS-v4-Small"}
    )
    assert ok.status_code == 200
    assert deleted == ["Aratako/Irodori-TTS-v4-Small"]
    assert ok.json()["object"] == "list"


# ---- フォーク追加分: モデルの世代（v4 / v5） ----


def _speech(monkeypatch, body: dict, checkpoint: str = V5_SMALL, loaded_generation: str | None = None):
    generation = main.catalog_entry(checkpoint).generation
    runtime = FakeRuntime(generation=loaded_generation or generation)
    monkeypatch.setattr(
        main,
        "runtime_manager",
        FakeRuntimeManager(
            runtime=runtime, selected_checkpoint=checkpoint, loaded_generation=loaded_generation
        ),
    )
    response = TestClient(main.app).post(
        "/v1/audio/speech", json={"model": "irodori-tts", "input": "こんにちは。", **body}
    )
    return response, runtime


@pytest.mark.parametrize(
    ("server_default", "request_options", "expected_steps"),
    [
        (None, {}, None),
        (None, {"irodori": {"num_steps": None}}, None),
        (40, {}, 40),
        (4, {}, 4),
        (None, {"num_steps": 8}, 8),
        (40, {"num_steps": 8}, 8),
        (40, {"irodori": {"num_steps": 4}}, 4),
        (40, {"num_steps": 8, "irodori": {"num_steps": 1}}, 1),
        (40, {"num_steps": 8, "irodori": {"num_steps": None}}, 8),
    ],
)
def test_v5_sampling_step_precedence(monkeypatch, server_default, request_options, expected_steps):
    monkeypatch.setattr(main.settings, "default_num_steps", server_default)

    response, runtime = _speech(monkeypatch, {"voice": "none", **request_options})

    assert response.status_code == 200
    assert len(runtime.requests) == 1
    assert runtime.requests[0].num_steps == expected_steps


def test_v5_passes_conditions_and_guidance_to_the_request(monkeypatch):
    response, runtime = _speech(
        monkeypatch,
        {
            "voice": "none",
            "irodori": {
                "voice_caption": "落ち着いた大人の男性の声。",
                "style_caption": "明るく元気に話す。",
                "cfg_scale_voice": 2.0,
                "cfg_scale_style": 4.0,
                "cfg_scale_tag": 6.0,
                "cfg_min_t_tag": 0.6,
                "speaker_uncond_mode": "noise",
                "max_voice_len": 64,
                "max_style_len": 32,
            },
        },
    )

    assert response.status_code == 200
    request = runtime.requests[0]
    assert isinstance(request, main.SamplingRequestV5)
    assert request.voice_caption == "落ち着いた大人の男性の声。"
    assert request.style_caption == "明るく元気に話す。"
    assert (request.cfg_scale_voice, request.cfg_scale_style, request.cfg_scale_tag) == (2, 4, 6)
    assert request.cfg_min_t_tag == 0.6
    assert request.cfg_min_t_voice == main.SamplingRequestV5(text="").cfg_min_t_voice
    assert request.speaker_uncond_mode == "noise"
    assert (request.max_voice_len, request.max_style_len) == (64, 32)
    assert request.uses_speaker is False


def test_v5_guidance_defaults_follow_the_settings(monkeypatch):
    monkeypatch.setattr(main.settings, "default_cfg_scale_style", 1.5)

    response, runtime = _speech(monkeypatch, {"voice": "none"})

    assert response.status_code == 200
    request = runtime.requests[0]
    assert request.cfg_scale_style == 1.5
    assert request.cfg_scale_voice == main.settings.default_cfg_scale_voice
    assert request.cfg_scale_tag == main.settings.default_cfg_scale_tag
    # Unset: the request leaves the limit to the checkpoint.
    assert request.max_seconds is None
    assert request.num_steps is None


@pytest.mark.parametrize(
    ("option", "replacement"),
    [
        ("caption", "voice_caption"),
        ("cfg_scale_caption", "cfg_scale_voice"),
        ("max_caption_len", "max_voice_len"),
        ("cfg_scale", "cfg_scale_"),
    ],
)
@pytest.mark.parametrize("nested", [True, False])
def test_v5_rejects_options_removed_in_v5(monkeypatch, option, replacement, nested):
    value = "明るい声" if option == "caption" else 3
    body = {"irodori": {option: value}} if nested else {option: value}

    response, runtime = _speech(monkeypatch, {"voice": "none", **body})

    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert option in message and replacement in message
    assert "Irodori-TTS v5" in message
    assert runtime.requests == []


def test_v5_removed_option_is_rejected_even_when_the_other_spelling_is_null(monkeypatch):
    response, runtime = _speech(
        monkeypatch, {"voice": "none", "caption": "明るい声", "irodori": {"caption": None}}
    )

    assert response.status_code == 400
    assert runtime.requests == []


def test_v5_treats_null_removed_options_as_not_sent(monkeypatch):
    response, runtime = _speech(
        monkeypatch, {"voice": "none", "cfg_scale": None, "irodori": {"caption": None}}
    )

    assert response.status_code == 200
    assert len(runtime.requests) == 1


@pytest.mark.parametrize("nested", [True, False])
def test_v5_rejects_the_joint_guidance_mode(monkeypatch, nested):
    body = {"cfg_guidance_mode": "joint"}

    response, runtime = _speech(
        monkeypatch, {"voice": "none", **({"irodori": body} if nested else body)}
    )

    assert response.status_code == 400
    assert "joint" in response.json()["error"]["message"]
    assert runtime.requests == []


@pytest.mark.parametrize("nested", [True, False])
def test_v5_passes_the_cuda_graph_switches_only_when_sent(monkeypatch, nested):
    body = {"rf_cuda_graph": False, "mf_cuda_graph": False}

    response, runtime = _speech(
        monkeypatch, {"voice": "none", **({"irodori": body} if nested else body)}
    )

    assert response.status_code == 200
    assert runtime.requests[0].rf_cuda_graph is False
    assert runtime.requests[0].mf_cuda_graph is False

    # 指定が無ければ渡さず、モデル側の既定（有効）のままにする。
    response, runtime = _speech(monkeypatch, {"voice": "none"})
    assert runtime.requests[0].rf_cuda_graph is True
    assert runtime.requests[0].mf_cuda_graph is True


def test_v5_voice_caption_replaces_the_default_voice(tmp_path, monkeypatch):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    monkeypatch.setattr(main.settings, "default_voice", "speaker")
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    caption = {"irodori": {"voice_caption": "若い女性の明るい声。"}}

    response, runtime = _speech(monkeypatch, caption)
    assert response.status_code == 200
    assert runtime.requests[0].uses_speaker is False
    assert runtime.requests[0].voice_caption == "若い女性の明るい声。"

    # Without a caption the default voice applies.
    response, runtime = _speech(monkeypatch, {})
    assert runtime.requests[0].ref_wav == str(tmp_path / "speaker.wav")


def test_v5_voice_caption_is_dropped_for_a_voice_with_a_reference(tmp_path, monkeypatch, caplog):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))

    with caplog.at_level(logging.WARNING, logger="irodori_openai_tts.app"):
        response, runtime = _speech(
            monkeypatch,
            {
                "voice": "speaker",
                "irodori": {"voice_caption": "若い女性の明るい声。", "style_caption": "明るく話す。"},
            },
        )

    # 参照音声と声質の説明は同時に使えないため、声質の説明だけを外して読み上げを続ける。
    assert response.status_code == 200
    request = runtime.requests[0]
    assert request.ref_wav == str(tmp_path / "speaker.wav")
    assert request.voice_caption is None
    assert request.style_caption == "明るく話す。"
    assert "voice_caption dropped" in caplog.text


def test_v5_voice_caption_is_dropped_for_a_model_without_voice_captions(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    monkeypatch.setattr(main.settings, "default_voice", "speaker")
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))
    caption = {"irodori": {"voice_caption": "若い女性の明るい声。"}}

    with caplog.at_level(logging.WARNING, logger="irodori_openai_tts.app"):
        response, runtime = _speech(monkeypatch, {"voice": "none", **caption}, V5_SMALL_MF)

    assert response.status_code == 200
    assert runtime.requests[0].voice_caption is None
    assert "voice_caption dropped" in caplog.text

    # 声質の説明を使えないモデルでは、声質の説明が既定の声の代わりにならない。
    response, runtime = _speech(monkeypatch, caption, V5_SMALL_MF)
    assert response.status_code == 200
    assert runtime.requests[0].voice_caption is None
    assert runtime.requests[0].ref_wav == str(tmp_path / "speaker.wav")


def test_v5_max_seconds_null_selects_the_checkpoint_limit_over_the_server_default(monkeypatch):
    monkeypatch.setattr(main.settings, "default_max_seconds", 10.0)

    response, runtime = _speech(monkeypatch, {"voice": "none"})
    assert runtime.requests[0].max_seconds == 10.0

    response, runtime = _speech(monkeypatch, {"voice": "none", "irodori": {"max_seconds": None}})
    assert response.status_code == 200
    assert runtime.requests[0].max_seconds is None


@pytest.mark.parametrize("checkpoint", [V4_SMALL, V5_SMALL])
def test_voice_alias_with_no_ref_and_a_reference_is_rejected(tmp_path, monkeypatch, checkpoint):
    (tmp_path / "speaker.wav").write_bytes(b"fake")
    (tmp_path / "voices.json").write_text(
        json.dumps({"mixed": {"no_ref": True, "ref_wav": "speaker.wav"}}), encoding="utf-8"
    )
    monkeypatch.setattr(main, "voice_registry", VoiceRegistry(main.settings))

    response, runtime = _speech(monkeypatch, {"voice": "mixed"}, checkpoint)

    assert response.status_code == 400
    assert "no_ref" in response.json()["error"]["message"]
    assert runtime.requests == []


def test_chunking_keeps_free_form_tags_whole_and_rebalances_scoped_tags():
    def split(text, min_chars=1):
        return main._split_text_for_speech(text, min_chars=min_chars)

    # No split at the comma inside a free-form tag.
    assert split("[calm, matter-of-fact]手続きは以上です。[pause]次です。") == [
        "[calm, matter-of-fact]手続きは以上です。",
        "[pause]次です。",
    ]
    # A scope that is open at a split is closed there and reopened in the next chunk.
    assert split("はい。<whisper>ここだけ。秘密だよ。</whisper>またね。") == [
        "はい。",
        "<whisper>ここだけ。</whisper>",
        "<whisper>秘密だよ。</whisper>",
        "またね。",
    ]
    assert split("<soft><emphasis>あ。い。</emphasis>う。</soft>え。") == [
        "<soft><emphasis>あ。</emphasis></soft>",
        "<soft><emphasis>い。</emphasis></soft>",
        "<soft>う。</soft>",
        "え。",
    ]
    # An opening tag without its closing tag applies to the rest of the text.
    assert split("<whisper>一つ。二つ。") == [
        "<whisper>一つ。</whisper>",
        "<whisper>二つ。</whisper>",
    ]
    # A stray bracket is ordinary text.
    assert split("一つ[。二つ。") == ["一つ[。", "二つ。"]
    # Tags without text after them stay with the text before them.
    assert split("一つ。二つ。[soft breathy giggle]") == ["一つ。", "二つ。[soft breathy giggle]"]
    # A long scoped passage is still split into chunks.
    long_text = "<whisper>" + "これは長い文章の一文です。" * 100 + "</whisper>"
    chunks = split(long_text, min_chars=80)
    assert len(chunks) == 15
    assert all(c.startswith("<whisper>") and c.endswith("</whisper>") for c in chunks)
    assert "".join(c.removeprefix("<whisper>").removesuffix("</whisper>") for c in chunks) == (
        "これは長い文章の一文です。" * 100
    )


def test_chunking_does_not_count_tags_as_length():
    # Six spoken characters per sentence: the tags must not make the first chunk long enough.
    text = "[soft breathy giggle]こんにちは。<emphasis>元気</emphasis>ですか。"

    assert main._split_text_for_speech(text, min_chars=7) == [text]
    assert len(main._split_text_for_speech(text, min_chars=6)) == 2


@pytest.mark.parametrize(
    ("option", "guidance"),
    [
        ("voice_caption", "Use caption."),
        ("style_caption", "Use caption."),
        ("cfg_scale_voice", "Use cfg_scale_caption."),
        ("cfg_scale_style", "Use cfg_scale_caption."),
        ("cfg_scale_tag", "Remove it."),
        ("cfg_min_t_voice", "Use cfg_min_t."),
        ("cfg_min_t_style", "Use cfg_min_t."),
        ("cfg_min_t_tag", "Remove it."),
        ("max_voice_len", "Use max_caption_len."),
        ("max_style_len", "Use max_caption_len."),
        ("speaker_uncond_mode", "Remove it."),
        ("rf_cuda_graph", "Remove it."),
        ("mf_cuda_graph", "Remove it."),
    ],
)
@pytest.mark.parametrize("nested", [True, False])
def test_v4_rejects_options_of_v5(monkeypatch, option, guidance, nested):
    if option.endswith("_caption"):
        value = "明るい声"
    elif option == "speaker_uncond_mode":
        value = "noise"
    else:
        value = 1
    body = {"irodori": {option: value}} if nested else {option: value}

    response, runtime = _speech(monkeypatch, {"voice": "none", **body}, V4_SMALL)

    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert message == f"{option} is not supported by Irodori-TTS v4. {guidance}"
    assert runtime.requests == []


def test_v4_treats_null_v5_options_as_not_sent(monkeypatch):
    response, runtime = _speech(
        monkeypatch,
        {"voice": "none", "style_caption": None, "irodori": {"voice_caption": None}},
        V4_SMALL,
    )

    assert response.status_code == 200
    assert len(runtime.requests) == 1


def test_v4_request_keeps_the_v4_options_and_defaults(monkeypatch):
    response, runtime = _speech(
        monkeypatch,
        {
            "voice": "none",
            "irodori": {
                "caption": "落ち着いた声。",
                "cfg_scale_caption": 2.5,
                "cfg_guidance_mode": "joint",
                "cfg_scale": 2.0,
                "max_caption_len": 64,
            },
        },
        V4_SMALL,
    )

    assert response.status_code == 200
    request = runtime.requests[0]
    assert isinstance(request, main.SamplingRequestV4)
    assert request.no_ref is True
    assert request.caption == "落ち着いた声。"
    assert (request.cfg_scale_caption, request.cfg_scale, request.max_caption_len) == (2.5, 2.0, 64)
    assert request.cfg_guidance_mode == "joint"
    # 設定にも要求にも指定が無いとき、v4 は今までどおりの値を使う。
    assert request.num_steps == 40
    assert request.max_seconds == 30.0


def test_v4_defaults_follow_the_settings_when_set(monkeypatch):
    monkeypatch.setattr(main.settings, "default_num_steps", 20)
    monkeypatch.setattr(main.settings, "default_max_seconds", 12.0)

    response, runtime = _speech(monkeypatch, {"voice": "none"}, V4_SMALL)

    assert response.status_code == 200
    assert runtime.requests[0].num_steps == 20
    assert runtime.requests[0].max_seconds == 12.0


@pytest.mark.parametrize(("checkpoint", "expected_chunks"), [(V4_SMALL, 3), (V5_SMALL, 2)])
def test_default_chunk_min_chars_follows_the_generation(monkeypatch, checkpoint, expected_chunks):
    # 1文が句点込みで11文字。v4 は80文字、v5 は150文字を超えた文の終わりで分ける。
    text = "これは十文字の文です。" * 20

    response, runtime = _speech(monkeypatch, {"voice": "none", "input": text}, checkpoint)

    assert response.status_code == 200
    assert len(runtime.texts) == expected_chunks
    assert "".join(runtime.texts) == text


@pytest.mark.parametrize(
    ("checkpoint", "generation", "voice_caption_supported", "meanflow", "chunk_min_chars"),
    [
        (V5_SMALL, "v5", True, False, 150),
        (V5_SMALL_MF, "v5", False, True, 150),
        (V4_SMALL, "v4", True, False, 80),
    ],
)
def test_generation_is_reported_by_health_and_runtime_endpoints(
    monkeypatch, checkpoint, generation, voice_caption_supported, meanflow, chunk_min_chars
):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(selected_checkpoint=checkpoint))
    monkeypatch.setattr(main, "model_downloader", FakeDownloader())
    _stub_model_store(monkeypatch, set())
    client = TestClient(main.app)
    expected = {
        "generation": generation,
        "voice_caption_supported": voice_caption_supported,
        "meanflow": meanflow,
    }

    health = client.get("/health").json()
    assert health["voice_api_capabilities"]["model_generation"] is True
    assert {key: health["model"][key] for key in expected} == expected
    assert health["defaults"]["chunk_min_chars"] == chunk_min_chars

    models = client.get("/v1/runtime/models").json()
    assert {key: models["runtime"][key] for key in expected} == expected
    by_checkpoint = {item["checkpoint"]: item for item in models["data"]}
    assert [item["checkpoint"] for item in models["data"]] == [
        entry.checkpoint for entry in main.CATALOG
    ]
    for entry in main.CATALOG:
        item = by_checkpoint[entry.checkpoint]
        assert item["generation"] == entry.generation
        assert item["voice_caption_supported"] is entry.voice_caption_supported
        assert item["meanflow"] is entry.meanflow
    assert {key: by_checkpoint[checkpoint][key] for key in expected} == expected

    unloaded = client.post("/v1/runtime/unload").json()
    assert {key: unloaded[key] for key in expected} == expected


def test_catalog_lists_the_six_models_in_order():
    assert [(entry.checkpoint, entry.generation, entry.approx_size_gb) for entry in main.CATALOG] == [
        ("Aratako/Irodori-TTS-v5-Small", "v5", 4.77),
        ("Aratako/Irodori-TTS-v5-Small-MF", "v5", 4.78),
        ("Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only", "v5", 1.43),
        ("Aratako/Irodori-TTS-v4-Small", "v4", 3.1),
        ("Aratako/Irodori-TTS-v4.1-Small", "v4", 3.1),
        ("Aratako/Irodori-TTS-v4-Large", "v4", 13.2),
    ]
    assert [entry.checkpoint for entry in main.CATALOG if entry.meanflow] == [V5_SMALL_MF]
    assert [entry.checkpoint for entry in main.CATALOG if not entry.voice_caption_supported] == [
        V5_SMALL_MF
    ]


def test_runtime_models_reports_the_generation_of_a_custom_checkpoint(monkeypatch):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(selected_checkpoint="owner/repo"))
    monkeypatch.setattr(main, "model_downloader", FakeDownloader())
    _stub_model_store(monkeypatch, set())

    first = TestClient(main.app).get("/v1/runtime/models").json()["data"][0]

    assert first["custom"] is True
    assert (first["generation"], first["voice_caption_supported"], first["meanflow"]) == (
        "v4",
        True,
        False,
    )


@pytest.mark.parametrize(
    ("checkpoint", "loaded_generation"), [(V5_SMALL, "v4"), (V4_SMALL, "v5")]
)
def test_speech_returns_400_when_the_model_changed_after_the_request_was_built(
    monkeypatch, checkpoint, loaded_generation
):
    response, runtime = _speech(
        monkeypatch, {"voice": "none"}, checkpoint, loaded_generation=loaded_generation
    )

    assert response.status_code == 400
    assert "selected model changed" in response.json()["error"]["message"]
    assert runtime.requests == []


def test_speech_stream_reports_a_model_change_as_an_error_event(monkeypatch):
    response, runtime = _speech(
        monkeypatch, {"voice": "none", "stream_format": "sse"}, V5_SMALL, loaded_generation="v4"
    )

    assert response.status_code == 200
    events = sse_events(response.text)
    assert [event for event, _data in events] == ["error"]
    assert "selected model changed" in events[0][1]["error"]["message"]
    assert events[0][1]["error"]["type"] == "invalid_request_error"
    assert runtime.requests == []


# ---- フォーク追加分: 要求に載せて送る参照音声 ----


@pytest.fixture
def inline_store(tmp_path, monkeypatch):
    store = InlineReferenceStore(0)
    store.root = tmp_path / "inline"
    monkeypatch.setattr(main, "inline_references", store)
    return store


def _ref_file(filename: str, content: bytes = b"reference") -> dict[str, str]:
    return {"filename": filename, "data": base64.b64encode(content).decode("ascii")}


def _left(store) -> list[str]:
    return sorted(path.name for path in store.root.iterdir()) if store.root.is_dir() else []


class ReadingRuntime(FakeRuntime):
    """合成のときに参照のファイルを読み、中身と場所を控える。"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.references: list[tuple[str, str, bytes]] = []

    def synthesize(self, req, *, log_fn=None):
        for field in ("ref_wav", "ref_latent", "ref_embed"):
            value = getattr(req, field)
            if value is not None:
                path = Path(value)
                self.references.append((field, path.name, path.read_bytes()))
        return super().synthesize(req, log_fn=log_fn)


def _inline_speech(monkeypatch, irodori, runtime=None, **extra):
    runtime = runtime or ReadingRuntime()
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=runtime))
    response = TestClient(main.app).post(
        "/v1/audio/speech",
        json={"model": "irodori-tts", "input": "こんにちは。次です。", "irodori": irodori, **extra},
    )
    return response, runtime


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("filename", "field", "suffix"),
    [
        ("声.WAV", "ref_wav", ".wav"),
        ("voice.pt", "ref_latent", ".pt"),
        ("../../voice.speaker.safetensors", "ref_embed", ".speaker.safetensors"),
    ],
)
def test_inline_reference_is_used_and_removed(
    monkeypatch, inline_store, stream, filename, field, suffix
):
    irodori = {
        "ref_file": _ref_file(filename),
        "voice_caption": "若い女性の声。",
        "chunking_enabled": True,
        "chunk_min_chars": 1,
    }
    extra = {"stream_format": "sse"} if stream else {}
    response, runtime = _inline_speech(monkeypatch, irodori, **extra)

    assert response.status_code == 200
    if stream:
        # 最後の区切りまで返してから消える。
        assert [event for event, _ in sse_events(response.text)] == [
            "audio_chunk",
            "audio_chunk",
            "done",
        ]
    assert len(runtime.references) == 2
    for used_field, name, content in runtime.references:
        assert (used_field, content) == (field, b"reference")
        assert name.endswith(suffix) and "voice" not in name
    # 参照を持つ声として扱い、声質の説明は外す。
    assert runtime.requests[0].voice_caption is None
    assert _left(inline_store) == []


@pytest.mark.parametrize("stream", [False, True])
def test_inline_reference_is_removed_when_synthesis_fails(monkeypatch, inline_store, stream):
    extra = {"stream_format": "sse"} if stream else {}
    response, runtime = _inline_speech(
        monkeypatch,
        {"ref_file": _ref_file("a.wav")},
        runtime=ReadingRuntime(exc=ValueError("bad reference")),
        **extra,
    )
    assert response.status_code == (200 if stream else 400)
    assert "bad reference" in response.text
    assert len(runtime.references) == 1
    assert _left(inline_store) == []


@pytest.mark.parametrize(
    ("irodori", "status"),
    [
        ({"ref_file": "voice.wav"}, 400),
        ({"ref_file": {"filename": "a.wav"}}, 400),
        ({"ref_file": {"data": "cmVm"}}, 400),
        ({"ref_file": {"filename": "a.wav", "data": "not base64!"}}, 400),
        ({"ref_file": {"filename": "a.txt", "data": "cmVm"}}, 400),
        ({"ref_file": _ref_file("a.wav"), "ref_wav": "b.wav"}, 400),
        ({"ref_file": _ref_file("a.wav"), "ref_latents": ["b.pt"]}, 400),
        ({"ref_file": _ref_file("a.wav"), "no_ref": True}, 400),
        ({"ref_file": _ref_file("a.wav", b"x" * 33)}, 413),
        ({"ref_file": _ref_file("a.wav", b"x" * 300)}, 413),
    ],
)
def test_inline_reference_rejects_unusable_input(monkeypatch, inline_store, irodori, status):
    monkeypatch.setattr(inline_reference, "MAX_REFERENCE_BYTES", 32)
    monkeypatch.setattr(inline_reference, "MAX_ENCODED_LENGTH", 44)
    response, runtime = _inline_speech(monkeypatch, irodori)
    assert response.status_code == status
    assert runtime.requests == []
    assert _left(inline_store) == []


def test_inline_reference_is_removed_when_the_client_leaves_before_the_stream_starts(
    monkeypatch, inline_store
):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager(runtime=ReadingRuntime()))
    payload = main.SpeechRequest(
        model="irodori-tts",
        input="こんにちは。",
        stream_format="sse",
        irodori={"ref_file": _ref_file("a.wav")},
    )

    async def receive():
        return {"type": "http.disconnect"}

    async def send(_message):
        raise OSError("disconnected")

    async def run_test():
        response = await main.create_speech(payload)
        assert len(_left(inline_store)) == 1
        try:
            await response({"type": "http", "asgi": {"spec_version": "2.0"}}, receive, send)
        except Exception:
            pass

    asyncio.run(run_test())
    assert _left(inline_store) == []


def test_inline_reference_leftovers_are_cleared_at_startup(monkeypatch, inline_store):
    inline_store.root.mkdir()
    (inline_store.root / "left.wav").write_bytes(b"old")
    monkeypatch.setattr(main.settings, "preload", False)
    main.startup()
    assert _left(inline_store) == []


def test_inline_reference_removal_is_retried_while_the_file_is_in_use(
    tmp_path, monkeypatch, inline_store
):
    monkeypatch.setattr(inline_reference, "REMOVE_RETRY_SECONDS", 0.01)
    path = tmp_path / "used.wav"
    path.write_bytes(b"x")
    unlink = Path.unlink
    calls = []
    removed = threading.Event()

    def busy_once(self, missing_ok=False):
        calls.append(self)
        if len(calls) == 1:
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)
        removed.set()

    monkeypatch.setattr(Path, "unlink", busy_once)
    inline_store.remove(path)
    assert removed.wait(5)
    assert not path.exists()


def test_health_reports_inline_reference_capability(monkeypatch):
    monkeypatch.setattr(main, "runtime_manager", FakeRuntimeManager())
    body = TestClient(main.app).get("/health").json()
    assert body["voice_api_capabilities"]["inline_reference"] is True
