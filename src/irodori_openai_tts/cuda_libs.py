"""フォーク追加分: 環境に同梱された GPU 計算ライブラリを torch より先に読み込む。

Linux の動的リンカーは ``LD_LIBRARY_PATH`` を torch の同梱ライブラリより先に探す。
そこに別のバージョンの CUDA（コンテナのイメージに入っているものなど）があると、
``libcublas`` は同梱のもの、対になる ``libcublasLt`` は別のバージョン、という
食い違った組で読み込まれ、行列計算が ``CUBLAS_STATUS_NOT_INITIALIZED`` で失敗する。

同じ名前のライブラリは最初に読み込まれたものが使われ続けるので、同梱のものを
絶対パスで先に読み込んでおけば、後から torch が読み込むときも同梱のものになる。
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

# パッケージごとの読み込み順。同じパッケージの中では、依存される側を先に書く。
_PRELOAD_ORDER: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cublas", ("libcublasLt.so.*", "libcublas.so.*")),
    ("cuda_nvrtc", ("libnvrtc.so.*",)),
)


def bundled_cuda_libraries(search_paths: Iterable[str] | None = None) -> list[Path]:
    """同梱ライブラリのパスを、読み込む順に返す（見つからなければ空）。"""
    paths = list(sys.path if search_paths is None else search_paths)
    found: list[Path] = []
    for package, patterns in _PRELOAD_ORDER:
        for base in paths:
            lib_dir = Path(base) / "nvidia" / package / "lib"
            if not lib_dir.is_dir():
                continue
            for pattern in patterns:
                found.extend(sorted(lib_dir.glob(pattern)))
            break
    return found


def _torch_already_imported() -> bool:
    return "torch" in sys.modules


def _load(path: Path) -> None:
    ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


def preload_bundled_cuda_libraries(
    search_paths: Iterable[str] | None = None,
    load: Callable[[Path], None] | None = None,
) -> list[str]:
    """同梱ライブラリを先に読み込み、読み込めたパスを返す。

    Linux 以外と、torch を読み込んだ後（もう組が決まっている）は何もしない。
    読み込めないライブラリは飛ばす。CPU 用の環境には同梱ライブラリが無く、空を返す。
    """
    if not sys.platform.startswith("linux") or _torch_already_imported():
        return []
    loader = _load if load is None else load
    loaded: list[str] = []
    for path in bundled_cuda_libraries(search_paths):
        try:
            loader(path)
        except OSError:
            continue
        loaded.append(str(path))
    return loaded
