"""OpenAI-compatible inference server for Irodori-TTS."""

from .cuda_libs import preload_bundled_cuda_libraries

__version__ = "0.1.0"

# フォーク追加分: torch を読み込む前に、同梱の GPU 計算ライブラリを先に読み込む。
PRELOADED_CUDA_LIBRARIES = preload_bundled_cuda_libraries()
