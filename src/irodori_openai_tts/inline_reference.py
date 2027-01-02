"""フォーク追加分: 読み上げの要求に載せて送られた参照音声の置き場所。

声を登録せずに、要求ごとに参照音声・Latent・話者の埋め込みを受け取る。受け取った内容は
一時ファイルに書き、サーバーの中のファイルの場所を渡すときと同じ処理へつなぐ。
"""

from __future__ import annotations

import base64
import binascii
import logging
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from .voices import (
    LATENT_EXTENSIONS,
    SPEAKER_INVERSION_SUFFIX,
    VOICE_EXTENSIONS,
    VoiceSpec,
    managed_file_kind,
    managed_suffix,
)

logger = logging.getLogger(__name__)

MAX_REFERENCE_BYTES = 50 * 1024 * 1024
# base64 の長さの上限（4文字で3バイト。端数は切り上げ）。
MAX_ENCODED_LENGTH = (MAX_REFERENCE_BYTES + 2) // 3 * 4
# 読み込み中で消せなかったファイルを消し直す間隔と回数。
REMOVE_RETRY_SECONDS = 5.0
REMOVE_RETRY_COUNT = 12


class ReferenceTooLargeError(ValueError):
    """受け取った参照音声が上限より大きい。"""


class InlineReferenceStore:
    def __init__(self, port: int) -> None:
        # 同じ PC で別のポートのサーバーが動いていても、互いのファイルを消さない。
        self.root = Path(tempfile.gettempdir()) / f"irodori-openai-tts-references-{port}"

    def clear(self) -> None:
        """前回の終了のときに残ったファイルを消す。起動のときに一度だけ呼ぶ。"""
        if not self.root.is_dir():
            return
        for path in self.root.iterdir():
            if path.is_file():
                self.remove(path)

    def write(self, reference: Any) -> tuple[Path, VoiceSpec]:
        """参照音声を一時ファイルに書き、その場所と、それを指す声を返す。"""
        filename = reference.get("filename") if isinstance(reference, dict) else None
        data = reference.get("data") if isinstance(reference, dict) else None
        if not isinstance(filename, str) or not isinstance(data, str) or not data:
            raise ValueError("ref_file requires 'filename' and base64 'data'.")
        kind = managed_file_kind(filename)
        if kind is None:
            allowed = ", ".join(
                sorted(VOICE_EXTENSIONS | LATENT_EXTENSIONS | {SPEAKER_INVERSION_SUFFIX})
            )
            raise ValueError(f"Unsupported ref_file extension. Use one of: {allowed}.")
        if len(data) > MAX_ENCODED_LENGTH:
            raise ReferenceTooLargeError("ref_file is too large (up to 50 MiB).")
        try:
            content = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("ref_file data is not valid base64.") from exc
        if not content:
            raise ValueError("ref_file is empty.")
        if len(content) > MAX_REFERENCE_BYTES:
            raise ReferenceTooLargeError("ref_file is too large (up to 50 MiB).")

        self.root.mkdir(parents=True, exist_ok=True)
        # 送られた名前は拡張子を決めるためだけに使う。
        path = self.root / f"{uuid.uuid4().hex}{managed_suffix(filename).lower()}"
        try:
            path.write_bytes(content)
        except OSError:
            self.remove(path)
            raise
        field = {"voice": "ref_wav", "latent": "ref_latent", "embed": "ref_embed"}[kind]
        return path, VoiceSpec(voice_id="request", **{field: str(path)})

    def remove(self, path: Path, retries: int = REMOVE_RETRY_COUNT) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            # Windows では、取り消した合成が読み終えるまで消せないことがある。
            if retries <= 0:
                logger.warning("inline reference could not be removed: %s", exc)
                return
            timer = threading.Timer(REMOVE_RETRY_SECONDS, self.remove, (path, retries - 1))
            timer.daemon = True
            timer.start()
