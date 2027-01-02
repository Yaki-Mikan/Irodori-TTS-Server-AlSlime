from __future__ import annotations

import threading

import pytest

from irodori_openai_tts import runtime as runtime_module
from irodori_openai_tts.config import Settings
from irodori_openai_tts.runtime import RuntimeLoadTimeoutError, RuntimeManager


def test_runtime_load_timeout_while_another_thread_is_loading(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"test")
    settings = Settings(
        checkpoint=str(checkpoint),
        model_device="cpu",
        codec_device="cpu",
        model_load_timeout=0.05,
        _env_file=None,
    )
    manager = RuntimeManager(settings)
    started = threading.Event()
    release = threading.Event()
    loaded_runtime = object()
    errors: list[BaseException] = []

    def fake_from_key(_key):
        started.set()
        release.wait(timeout=2)
        return loaded_runtime

    monkeypatch.setattr(
        runtime_module.v4_runtime.InferenceRuntime,
        "from_key",
        staticmethod(fake_from_key),
    )

    def load_runtime():
        try:
            assert manager.get() is loaded_runtime
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    thread = threading.Thread(target=load_runtime)
    thread.start()
    assert started.wait(timeout=1)

    with pytest.raises(RuntimeLoadTimeoutError):
        manager.get()

    release.set()
    thread.join(timeout=2)
    assert errors == []
    assert manager.is_loaded
    assert not manager.is_loading


def test_runtime_resolves_local_checkpoint_path(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"test")
    manager = RuntimeManager(Settings(checkpoint=str(checkpoint), _env_file=None))

    assert manager._resolve_checkpoint_path() == str(checkpoint)


def test_runtime_rejects_missing_local_checkpoint(tmp_path):
    manager = RuntimeManager(
        Settings(checkpoint=str(tmp_path / "missing.safetensors"), _env_file=None)
    )

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        manager._resolve_checkpoint_path()


def test_runtime_downloads_hf_checkpoint_when_local_checkpoint_is_unset(monkeypatch):
    manager = RuntimeManager(Settings(hf_checkpoint="owner/repo", _env_file=None))

    def fake_download(repo_id):
        assert repo_id == "owner/repo"
        return "/cache/model.safetensors"

    monkeypatch.setattr(runtime_module.v4_runtime, "download_hf_checkpoint", fake_download)

    assert manager._resolve_checkpoint_path() == "/cache/model.safetensors"


def test_runtime_switch_waits_for_loading_and_times_out(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"test")
    settings = Settings(
        checkpoint=str(checkpoint),
        model_device="cpu",
        codec_device="cpu",
        model_load_timeout=0.05,
        _env_file=None,
    )
    manager = RuntimeManager(settings)
    started = threading.Event()
    release = threading.Event()

    def fake_from_key(_key):
        started.set()
        release.wait(timeout=2)
        return object()

    monkeypatch.setattr(
        runtime_module.v4_runtime.InferenceRuntime, "from_key", staticmethod(fake_from_key)
    )
    thread = threading.Thread(target=manager.get)
    thread.start()
    assert started.wait(timeout=1)

    # ロード中は設定を書き換えず、ロード待ちと同じタイムアウトで失敗する。
    with pytest.raises(RuntimeLoadTimeoutError):
        manager.switch("owner/other", load=False)
    assert settings.checkpoint == str(checkpoint)

    release.set()
    thread.join(timeout=2)
    assert manager.is_loaded


def test_runtime_switch_unloads_and_rewrites_settings(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"test")
    settings = Settings(checkpoint=str(checkpoint), model_device="cpu", codec_device="cpu", _env_file=None)
    manager = RuntimeManager(settings)
    monkeypatch.setattr(
        runtime_module.v4_runtime.InferenceRuntime, "from_key", staticmethod(lambda _key: object())
    )
    manager.get()
    assert manager.is_loaded

    manager.switch("owner/other", load=False)

    assert not manager.is_loaded
    assert manager.checkpoint_path is None
    assert settings.checkpoint is None
    assert settings.hf_checkpoint == "owner/other"
    assert manager.selected_checkpoint == "owner/other"

    manager.switch(str(checkpoint), load=False)
    assert settings.checkpoint == str(checkpoint)


def test_delete_holds_runtime_guard_until_files_are_removed(monkeypatch):
    from irodori_openai_tts.runtime import RuntimeInUseError

    manager = RuntimeManager(Settings(hf_checkpoint="owner/repo", model_load_timeout=0, _env_file=None))
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def delete():
        entered.set()
        assert release.wait(timeout=2)
        completed.set()
        return True

    worker = threading.Thread(target=lambda: manager.delete_if_unused("owner/repo", delete))
    worker.start()
    try:
        assert entered.wait(timeout=2)
        with pytest.raises(RuntimeLoadTimeoutError):
            manager.get()
        with pytest.raises(RuntimeLoadTimeoutError):
            manager.switch("owner/other", load=False)
    finally:
        release.set()
        worker.join(timeout=2)
    assert completed.is_set()
    manager._loaded = (object(), "v4")
    with pytest.raises(RuntimeInUseError):
        manager.delete_if_unused("owner/repo", lambda: pytest.fail("loaded model deleted"))


# ---- フォーク追加分: モデルの世代（v4 / v5） ----


def _write_checkpoint(path, flat_config: dict) -> None:
    import torch
    from safetensors.torch import save_file

    from irodori_tts.checkpoint import build_export_metadata

    save_file({"w": torch.zeros(1)}, str(path), metadata=build_export_metadata(flat_config, None))


def _v5_flat_config(**overrides) -> dict:
    from dataclasses import asdict

    from irodori_tts.config import ModelConfig

    return {**asdict(ModelConfig()), **overrides}


def test_local_checkpoint_traits_reads_the_generation_from_the_header(tmp_path):
    v5 = tmp_path / "v5.safetensors"
    _write_checkpoint(v5, _v5_flat_config())
    meanflow = tmp_path / "v5-mf.safetensors"
    _write_checkpoint(meanflow, _v5_flat_config(flow_parameterization="meanflow"))
    v4 = tmp_path / "v4.safetensors"
    _write_checkpoint(v4, {"model_dim": 512, "caption_dim": 512})
    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(b"test")

    assert runtime_module.local_checkpoint_traits(v5) == runtime_module.ModelTraits(
        "v5", voice_caption_supported=True, meanflow=False
    )
    # 速いモデルは、声質の説明を使えない側に倒す。
    assert runtime_module.local_checkpoint_traits(meanflow) == runtime_module.ModelTraits(
        "v5", voice_caption_supported=False, meanflow=True
    )
    v4_traits = runtime_module.ModelTraits("v4", voice_caption_supported=True, meanflow=False)
    assert runtime_module.local_checkpoint_traits(v4) == v4_traits
    assert runtime_module.local_checkpoint_traits(broken) == v4_traits


@pytest.mark.parametrize(
    ("checkpoint", "generation", "voice_caption_supported", "meanflow"),
    [
        ("Aratako/Irodori-TTS-v5-Small", "v5", True, False),
        ("Aratako/Irodori-TTS-v5-Small-MF", "v5", False, True),
        ("Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only", "v5", True, False),
        ("Aratako/Irodori-TTS-v4-Small", "v4", True, False),
        ("Aratako/Irodori-TTS-v4.1-Small", "v4", True, False),
        ("Aratako/Irodori-TTS-v4-Large", "v4", True, False),
        # 一覧に無いリポジトリは v4 として扱う。
        ("owner/repo", "v4", True, False),
    ],
)
def test_selected_traits_follow_the_catalog(checkpoint, generation, voice_caption_supported, meanflow):
    manager = RuntimeManager(Settings(hf_checkpoint=checkpoint, _env_file=None))

    assert manager.selected_generation == generation
    assert manager.selected_voice_caption_supported is voice_caption_supported
    assert manager.selected_meanflow is meanflow
    assert manager.loaded_generation is None


def test_selected_traits_of_a_local_checkpoint_are_cached_until_the_file_changes(
    tmp_path, monkeypatch
):
    import os

    checkpoint = tmp_path / "model.safetensors"
    _write_checkpoint(checkpoint, _v5_flat_config())
    manager = RuntimeManager(Settings(checkpoint=str(checkpoint), _env_file=None))
    calls: list[str] = []
    original = runtime_module.local_checkpoint_traits

    def counting(path):
        calls.append(str(path))
        return original(path)

    monkeypatch.setattr(runtime_module, "local_checkpoint_traits", counting)

    assert manager.selected_generation == "v5"
    assert manager.selected_generation == "v5"
    assert len(calls) == 1

    _write_checkpoint(checkpoint, {"model_dim": 512})
    stat = checkpoint.stat()
    os.utime(checkpoint, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert manager.selected_generation == "v4"
    assert len(calls) == 2


def test_selected_traits_of_a_missing_local_checkpoint_are_v4(tmp_path):
    manager = RuntimeManager(Settings(checkpoint=str(tmp_path / "missing.safetensors"), _env_file=None))

    assert manager.selected_generation == "v4"


@pytest.mark.parametrize(
    ("checkpoint", "generation"),
    [("Aratako/Irodori-TTS-v5-Small", "v5"), ("Aratako/Irodori-TTS-v4-Small", "v4")],
)
def test_runtime_loads_with_the_program_of_the_selected_generation(
    monkeypatch, checkpoint, generation
):
    settings = Settings(
        hf_checkpoint=checkpoint,
        model_device="cpu",
        codec_device="cpu",
        compile_model=True,
        _env_file=None,
    )
    manager = RuntimeManager(settings)
    loaded: dict[str, list] = {"v4": [], "v5": []}
    for name, module in (("v4", runtime_module.v4_runtime), ("v5", runtime_module.v5_runtime)):
        monkeypatch.setattr(
            module, "download_hf_checkpoint", lambda repo_id, name=name: f"/cache/{name}/{repo_id}"
        )
        monkeypatch.setattr(
            module.InferenceRuntime,
            "from_key",
            staticmethod(lambda key, name=name: loaded[name].append(key) or object()),
        )

    manager.get(generation)

    other = "v4" if generation == "v5" else "v5"
    assert loaded[other] == []
    (key,) = loaded[generation]
    assert key.checkpoint == f"/cache/{generation}/{checkpoint}"
    assert manager.loaded_generation == generation
    if generation == "v4":
        assert isinstance(key, runtime_module.v4_runtime.RuntimeKey)
        assert key.compile_model is True
    else:
        # v5 のプログラムには compile の設定が無い。
        assert isinstance(key, runtime_module.v5_runtime.RuntimeKey)
        assert not hasattr(key, "compile_model")


def test_runtime_get_rejects_a_request_prepared_for_another_generation(monkeypatch):
    from irodori_openai_tts.runtime import RuntimeGenerationChangedError

    manager = RuntimeManager(Settings(hf_checkpoint="Aratako/Irodori-TTS-v4-Small", _env_file=None))
    runtime = object()
    manager._loaded = (runtime, "v4")

    assert manager.get() is runtime
    assert manager.get("v4") is runtime
    with pytest.raises(RuntimeGenerationChangedError, match="selected model changed"):
        manager.get("v5")


@pytest.mark.parametrize(
    ("generation", "precision", "expected"),
    [("v5", "fp16", "fp16"), ("v4", "fp16", "bf16"), ("v4", "fp32", "fp32"), ("v5", "BF16", "bf16")],
)
def test_runtime_key_uses_a_precision_the_generation_supports(generation, precision, expected):
    settings = Settings(
        model_device="cpu",
        codec_device="cpu",
        model_precision=precision,
        codec_precision=precision,
        _env_file=None,
    )
    key = RuntimeManager(settings)._runtime_key(generation, "model.safetensors")
    assert (key.model_precision, key.codec_precision) == (expected, expected)


@pytest.mark.parametrize(("quantized", "expected"), [(True, "bf16"), (False, "fp16")])
def test_runtime_key_does_not_use_fp16_for_a_quantized_model(tmp_path, quantized, expected):
    import json

    import torch
    from irodori_tts.checkpoint import build_export_metadata
    from irodori_tts.quantization import torchao
    from safetensors.torch import save_file

    metadata = build_export_metadata({"prefix_dim": 8}, None)
    if quantized:
        metadata[torchao.QUANTIZATION_METADATA_KEY] = json.dumps(
            {
                "format_version": torchao.QUANTIZATION_FORMAT_VERSION,
                "backend": torchao.QUANTIZATION_BACKEND,
                "quantization_type": sorted(torchao.QUANTIZATION_TYPES)[0],
            }
        )
    path = tmp_path / "model.safetensors"
    save_file({"w": torch.zeros(1)}, str(path), metadata=metadata)

    settings = Settings(
        model_device="cpu",
        codec_device="cpu",
        model_precision="fp16",
        codec_precision="fp16",
        _env_file=None,
    )
    key = RuntimeManager(settings)._runtime_key("v5", str(path))
    assert (key.model_precision, key.codec_precision) == (expected, "fp16")
