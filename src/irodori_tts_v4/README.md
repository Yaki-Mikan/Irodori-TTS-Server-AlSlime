# irodori_tts_v4

Irodori-TTS v4 以前のモデルを読み込むためのプログラムを、別の名前で取り込んだもの。

- 取り込み元: https://github.com/Aratako/Irodori-TTS
- タグ: `v4`
- コミット: `f01c08cd40c0afa62a862439a5de12f6dcf62054`
- 取り込んだもの: `irodori_tts/` の 21 ファイル（中身は書き換えていない）と `LICENSE`

Irodori-TTS の v5 以降のプログラムは v5 のモデルしか読み込めないため、v4 以前のモデルはこのフォルダーのプログラムで読み込む。v5 のプログラムは元の名前（`irodori_tts`）のまま依存として入る。

中の読み込みはすべて相対（`from .x import`）のため、フォルダー名を替えただけで動く。依存は v5 の `irodori-tts` のものに従い、このフォルダーからは持ち込まない。

ライセンスは同じフォルダーの `LICENSE`（MIT）を参照。
