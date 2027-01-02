from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from irodori_tts import checkpoint as v5_checkpoint
from irodori_tts import inference_runtime as v5_runtime
from irodori_tts_v4 import inference_runtime as v4_runtime

from .config import Settings
from .model_catalog import GENERATION_V4, GENERATION_V5, catalog_entry

logger = logging.getLogger(__name__)

# 世代ごとの読み込みプログラム。v5 は元の名前、v4 は別の名前で取り込んでいる。
_RUNTIME_MODULES = {GENERATION_V4: v4_runtime, GENERATION_V5: v5_runtime}


@dataclass(frozen=True)
class ModelTraits:
    """選んでいるモデルの性質。モデルを読み込まずに決める。"""

    generation: str
    voice_caption_supported: bool
    meanflow: bool


_V4_TRAITS = ModelTraits(GENERATION_V4, voice_caption_supported=True, meanflow=False)


def local_checkpoint_traits(path: Path) -> ModelTraits:
    """ローカルのチェックポイントの見出しから世代を決める。

    v5 の形の見出しを持てば v5、それ以外と読み取れないファイルは v4 とする。
    v5 の速いモデル（MeanFlow）が声質の説明を使えるかは見出しだけでは
    確かめられないため、使えない側に倒す。
    """
    try:
        _metadata, flat_config, _text_encoder = v5_checkpoint.read_export_header(path)
        model_config, _inference = v5_checkpoint.split_export_config(flat_config)
        if not v5_checkpoint.is_v5_model_config(model_config):
            return _V4_TRAITS
    except Exception:  # v5 の見出しとして読めないものは v4 として扱う。
        return _V4_TRAITS
    meanflow = str(model_config.get("flow_parameterization", "")).strip().lower() == "meanflow"
    return ModelTraits(GENERATION_V5, voice_caption_supported=not meanflow, meanflow=meanflow)


def _supported_precision(precision: str, generation: str) -> str:
    """その世代のプログラムで使える計算精度。

    v4 のプログラムは fp16 に対応していない。fp16 を選んだまま v4 のモデルへ
    切り替えても読み込めるように、同じ半精度の bf16 を使う。
    """
    value = str(precision).strip().lower()
    return "bf16" if generation == GENERATION_V4 and value == "fp16" else value


def _is_quantized(checkpoint_path: str) -> bool:
    try:
        metadata, _config, _text_encoder = v5_checkpoint.read_export_header(Path(checkpoint_path))
        return v5_checkpoint.parse_quantization_metadata(metadata) is not None
    except Exception:  # 読めないファイルの扱いは、この後の読み込みに任せる。
        return False


def _supported_model_precision(precision: str, generation: str, checkpoint_path: str) -> str:
    """本体の計算精度。

    量子化モデルは bf16 用に作られていて、fp16 では音声が壊れた値（NaN）になる。
    """
    value = _supported_precision(precision, generation)
    return "bf16" if value == "fp16" and _is_quantized(checkpoint_path) else value


class RuntimeLoadTimeoutError(RuntimeError):
    pass


class RuntimeInUseError(RuntimeError):
    pass


class RuntimeGenerationChangedError(ValueError):
    """要求を組み立てた後、読み込みまでの間に別の世代のモデルへ切り替わった。"""

    def __init__(self) -> None:
        super().__init__(
            "The selected model changed while the request was being prepared. Retry the request."
        )


class RuntimeManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        # 読み込んだランタイムとその世代。組で持ち、片方だけ新しい状態を読まないようにする。
        self._loaded: tuple[Any, str] | None = None
        self._checkpoint_path: str | None = None
        # ローカルのチェックポイントの判定結果（パスと更新時刻ごと）。
        self._local_traits_cache: dict[tuple[str, int], ModelTraits] = {}

    def get(self, generation: str | None = None) -> Any:
        """ランタイムを返す（未読み込みなら読み込む）。

        generation を渡すと、読み込んだランタイムの世代と比べ、違えば
        RuntimeGenerationChangedError を投げる。要求はモデルの読み込みより先に
        世代ごとの形で組み立てるため、その後にモデルが切り替わった要求を
        別の世代のランタイムへ渡さないための検査。
        """
        loaded = self._loaded
        if loaded is None:
            loaded = self._load()
        runtime, loaded_generation = loaded
        if generation is not None and generation != loaded_generation:
            raise RuntimeGenerationChangedError()
        return runtime

    def _load(self) -> tuple[Any, str]:
        timeout = float(self.settings.model_load_timeout)
        acquired = self._lock.acquire(timeout=max(timeout, 0.0))
        if not acquired:
            raise RuntimeLoadTimeoutError(
                f"Model is still loading. Retry after a moment. timeout={timeout:.1f}s"
            )

        try:
            if self._loaded is None:
                generation = self.selected_generation
                logger.info("loading runtime: generation=%s", generation)
                t0 = time.perf_counter()
                self._checkpoint_path = self._resolve_checkpoint_path(generation)
                logger.info("checkpoint resolved: %s", self._checkpoint_path)
                module = _RUNTIME_MODULES[generation]
                runtime = module.InferenceRuntime.from_key(
                    self._runtime_key(generation, self._checkpoint_path)
                )
                self._loaded = (runtime, generation)
                elapsed = time.perf_counter() - t0
                logger.info("runtime loaded in %.2fs", elapsed)
            return self._loaded
        finally:
            self._lock.release()

    def _runtime_key(self, generation: str, checkpoint_path: str) -> Any:
        module = _RUNTIME_MODULES[generation]
        common: dict[str, Any] = {
            "checkpoint": checkpoint_path,
            "model_device": self._resolve_device(self.settings.model_device, generation),
            "codec_repo": str(self.settings.codec_repo),
            "model_precision": _supported_model_precision(
                self.settings.model_precision, generation, checkpoint_path
            ),
            "codec_device": self._resolve_device(self.settings.codec_device, generation),
            "codec_precision": _supported_precision(self.settings.codec_precision, generation),
            "codec_deterministic_encode": bool(self.settings.codec_deterministic_encode),
            "codec_deterministic_decode": bool(self.settings.codec_deterministic_decode),
        }
        if generation == GENERATION_V4:
            # v5 のプログラムには無い設定。v4 のときだけ渡す。
            common["compile_model"] = bool(self.settings.compile_model)
            common["compile_dynamic"] = bool(self.settings.compile_dynamic)
        return module.RuntimeKey(**common)

    @property
    def checkpoint_path(self) -> str | None:
        return self._checkpoint_path

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    @property
    def is_loading(self) -> bool:
        return self._loaded is None and self._lock.locked()

    @property
    def loaded_generation(self) -> str | None:
        """読み込んだランタイムの世代。未読み込みなら None。"""
        loaded = self._loaded
        return None if loaded is None else loaded[1]

    # ---- フォーク追加分: 選んでいるモデルの世代（v4 / v5） ----

    @property
    def selected_traits(self) -> ModelTraits:
        """選んでいるモデルの世代・声質の説明の可否・速いモデルか。

        一覧にあるモデルは一覧の値、ローカルのファイルは見出しから決める。
        一覧に無い Hugging Face のリポジトリは v4 として扱う。
        """
        if self.settings.checkpoint is not None and str(self.settings.checkpoint).strip() != "":
            return self._local_traits(Path(str(self.settings.checkpoint)).expanduser())
        entry = catalog_entry(str(self.settings.hf_checkpoint))
        if entry is None:
            return _V4_TRAITS
        return ModelTraits(entry.generation, entry.voice_caption_supported, entry.meanflow)

    @property
    def selected_generation(self) -> str:
        return self.selected_traits.generation

    @property
    def selected_voice_caption_supported(self) -> bool:
        return self.selected_traits.voice_caption_supported

    @property
    def selected_meanflow(self) -> bool:
        return self.selected_traits.meanflow

    def _local_traits(self, path: Path) -> ModelTraits:
        try:
            key = (str(path), path.stat().st_mtime_ns)
        except OSError:
            return _V4_TRAITS
        traits = self._local_traits_cache.get(key)
        if traits is None:
            traits = local_checkpoint_traits(path)
            self._local_traits_cache = {key: traits}
        return traits

    # ---- フォーク追加分: 解放・切替（AlSlime のエンジン管理用） ----

    @property
    def selected_checkpoint(self) -> str:
        """現在設定中のチェックポイント（ローカルパスまたは HF リポジトリID）。"""
        if self.settings.checkpoint is not None and str(self.settings.checkpoint).strip() != "":
            return str(self.settings.checkpoint)
        return str(self.settings.hf_checkpoint)

    def unload(self) -> None:
        """ロード済みランタイムを解放し、GPU メモリのキャッシュも解放する。"""
        with self._lock:
            unloaded = self._drop_runtime_locked()
        if unloaded:
            self._release_device_memory()

    def delete_if_unused(self, checkpoint: str, delete: Callable[[], bool]) -> bool:
        """削除完了までロード・切替を止め、確認後に使用状態が変わる競合を防ぐ。"""
        if not self._lock.acquire(blocking=False):
            raise RuntimeInUseError("Runtime is busy; retry after loading finishes.")
        try:
            if self.selected_checkpoint == checkpoint and self.is_loaded:
                raise RuntimeInUseError("Checkpoint is loaded; unload it first.")
            return delete()
        finally:
            self._lock.release()

    def switch(self, checkpoint: str, load: bool) -> None:
        """チェックポイントを切り替える（要件どおり旧モデルの解放を先に行う）。

        checkpoint がローカルファイルとして存在すればローカル指定、
        そうでなければ HF リポジトリID として扱う。load が真なら
        切替後にそのままロードまで行う。解放と設定の書き換えは同じロックの
        中で行い、その隙間に別リクエストが旧設定でロードしないようにする。
        ロード中はロード待ちと同じ時間だけ待ち、間に合わなければ
        RuntimeLoadTimeoutError を投げる。
        """
        value = str(checkpoint).strip()
        if value == "":
            raise ValueError("checkpoint must not be empty.")
        timeout = float(self.settings.model_load_timeout)
        if not self._lock.acquire(timeout=max(timeout, 0.0)):
            raise RuntimeLoadTimeoutError(
                f"Model is still loading. Retry after a moment. timeout={timeout:.1f}s"
            )
        try:
            unloaded = self._drop_runtime_locked()
            path = Path(value).expanduser()
            if path.is_file():
                self.settings.checkpoint = value
            else:
                self.settings.checkpoint = None
                self.settings.hf_checkpoint = value
        finally:
            self._lock.release()
        if unloaded:
            self._release_device_memory()
        if load:
            self.get()

    def _drop_runtime_locked(self) -> bool:
        """ロックを持った状態でランタイムの参照を外す。外した場合は真。"""
        unloaded = self._loaded is not None
        self._loaded = None
        self._checkpoint_path = None
        return unloaded

    @staticmethod
    def _release_device_memory() -> None:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # torch 無し・デバイス無しでも解放自体は成立させる。
            pass
        logger.info("runtime unloaded")

    def _resolve_checkpoint_path(self, generation: str | None = None) -> str:
        if self.settings.checkpoint is not None and str(self.settings.checkpoint).strip() != "":
            path = Path(str(self.settings.checkpoint)).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            return str(path)

        repo_id = str(self.settings.hf_checkpoint).strip()
        if repo_id == "":
            raise ValueError("Set IRODORI_CHECKPOINT or IRODORI_HF_CHECKPOINT.")
        logger.info("downloading checkpoint assets from hf://%s", repo_id)
        t0 = time.perf_counter()
        module = _RUNTIME_MODULES[generation or self.selected_generation]
        path = module.download_hf_checkpoint(repo_id)
        elapsed = time.perf_counter() - t0
        logger.info("checkpoint download/cache lookup completed in %.2fs", elapsed)
        return path

    @staticmethod
    def _resolve_device(value: str, generation: str = GENERATION_V5) -> str:
        raw = str(value).strip().lower()
        if raw in {"", "auto"}:
            return _RUNTIME_MODULES[generation].default_runtime_device()
        return str(value)
