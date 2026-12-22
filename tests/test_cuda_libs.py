from __future__ import annotations

from pathlib import Path

import pytest

from irodori_openai_tts import cuda_libs


def _make_bundle(root: Path) -> Path:
    site = root / "site-packages"
    cublas = site / "nvidia" / "cublas" / "lib"
    nvrtc = site / "nvidia" / "cuda_nvrtc" / "lib"
    cublas.mkdir(parents=True)
    nvrtc.mkdir(parents=True)
    for path in (
        cublas / "libcublas.so.12",
        cublas / "libcublasLt.so.12",
        cublas / "libnvblas.so.12",
        nvrtc / "libnvrtc.so.12",
        nvrtc / "libnvrtc-builtins.so.12.8",
    ):
        path.write_bytes(b"")
    return site


def _as_linux_before_torch(monkeypatch):
    monkeypatch.setattr(cuda_libs.sys, "platform", "linux")
    monkeypatch.setattr(cuda_libs, "_torch_already_imported", lambda: False)


def test_bundled_libraries_are_listed_in_dependency_order(tmp_path):
    site = _make_bundle(tmp_path)

    found = cuda_libs.bundled_cuda_libraries([str(tmp_path / "missing"), str(site)])

    # libcublas は libcublasLt に依存するため、libcublasLt を先に読み込む。
    assert [path.name for path in found] == [
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libnvrtc.so.12",
    ]


def test_bundled_libraries_are_empty_without_the_nvidia_packages(tmp_path):
    assert cuda_libs.bundled_cuda_libraries([str(tmp_path)]) == []


def test_preload_loads_every_bundled_library_on_linux(tmp_path, monkeypatch):
    site = _make_bundle(tmp_path)
    _as_linux_before_torch(monkeypatch)
    calls: list[str] = []

    loaded = cuda_libs.preload_bundled_cuda_libraries([str(site)], lambda p: calls.append(p.name))

    assert calls == ["libcublasLt.so.12", "libcublas.so.12", "libnvrtc.so.12"]
    assert [Path(path).name for path in loaded] == calls


def test_preload_skips_a_library_that_fails_to_load(tmp_path, monkeypatch):
    site = _make_bundle(tmp_path)
    _as_linux_before_torch(monkeypatch)

    def load(path: Path) -> None:
        if path.name == "libcublasLt.so.12":
            raise OSError("cannot open shared object file")

    loaded = cuda_libs.preload_bundled_cuda_libraries([str(site)], load)

    assert [Path(path).name for path in loaded] == ["libcublas.so.12", "libnvrtc.so.12"]


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_preload_does_nothing_outside_linux(tmp_path, monkeypatch, platform):
    site = _make_bundle(tmp_path)
    monkeypatch.setattr(cuda_libs.sys, "platform", platform)
    monkeypatch.setattr(cuda_libs, "_torch_already_imported", lambda: False)
    calls: list[Path] = []

    assert cuda_libs.preload_bundled_cuda_libraries([str(site)], calls.append) == []
    assert calls == []


def test_preload_does_nothing_once_torch_is_imported(tmp_path, monkeypatch):
    site = _make_bundle(tmp_path)
    monkeypatch.setattr(cuda_libs.sys, "platform", "linux")
    monkeypatch.setattr(cuda_libs, "_torch_already_imported", lambda: True)
    calls: list[Path] = []

    assert cuda_libs.preload_bundled_cuda_libraries([str(site)], calls.append) == []
    assert calls == []
