"""AlSlimeフォークのモデルカタログ。

フォーク追加分: AlSlime の画面から選べるチェックポイントの一覧。容量は
Hugging Face のファイル一覧に表示される合計（GB）を手で写した固定値で、
未ダウンロードのモデルにも「おおよその容量」を出すために使う。

世代（generation）は、読み上げ要求をどちらのプログラム（v4 / v5）の形で
組み立てるかを決める。モデルを読み込む前に決める必要があるため、ここに持つ。
"""

from __future__ import annotations

from dataclasses import dataclass

GENERATION_V4 = "v4"
GENERATION_V5 = "v5"


@dataclass(frozen=True)
class CatalogEntry:
    checkpoint: str
    name: str
    approx_size_gb: float
    generation: str
    # 声質の説明（v4 は caption、v5 は voice_caption）を使えるか。
    voice_caption_supported: bool = True
    # 少ないステップで生成する速いモデル（MeanFlow）か。
    meanflow: bool = False


CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry("Aratako/Irodori-TTS-v5-Small", "Irodori-TTS v5 Small", 4.77, GENERATION_V5),
    CatalogEntry(
        "Aratako/Irodori-TTS-v5-Small-MF",
        "Irodori-TTS v5 Small（高速）",
        4.78,
        GENERATION_V5,
        voice_caption_supported=False,
        meanflow=True,
    ),
    CatalogEntry(
        "Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only",
        "Irodori-TTS v5 Small（量子化）",
        1.43,
        GENERATION_V5,
    ),
    CatalogEntry("Aratako/Irodori-TTS-v4-Small", "Irodori-TTS v4 Small", 3.1, GENERATION_V4),
    CatalogEntry("Aratako/Irodori-TTS-v4.1-Small", "Irodori-TTS v4.1 Small", 3.1, GENERATION_V4),
    CatalogEntry("Aratako/Irodori-TTS-v4-Large", "Irodori-TTS v4 Large", 13.2, GENERATION_V4),
)

# 音声コーデック（Semantic-DACVAE）の weights.pth。初回のモデル取得時に一緒に落とす。
CODEC_APPROX_SIZE_GB = 0.43


def catalog_entry(checkpoint: str) -> CatalogEntry | None:
    value = str(checkpoint).strip()
    for entry in CATALOG:
        if entry.checkpoint == value:
            return entry
    return None
