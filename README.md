# Irodori OpenAI TTS Server (AlSlime fork)

[AlSlime](https://github.com/Yaki-Mikan/alslime) の音声読み上げ（Irodori-TTS連携）で利用するための、[Aratako/Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server) のフォークです。ライセンスは本家と同じMITです。

## AlSlimeでの利用のための変更点

本家サーバーの Voice ファイル API は、参照音声（音声ファイル）のアップロードを対象とした設計です。AlSlime の Voice 管理には Latent（`.pt` / `.pth`）の直接登録や日本語の Voice ID を使う機能があるため、本フォークでは本家の設計を保ったまま次の拡張を加えています。

- `POST/PUT /v1/audio/voices` が、音声ファイルに加えて latent（`.pt` / `.pth`）と Speaker Inversion（`.speaker.safetensors`）のアップロードを受け付けます。AlSlime の「Latentを生成して登録」がこのサーバーに対してそのまま使えます
- `GET/DELETE /v1/audio/voices/{voice_id}` が latent／Speaker Inversion の Voice ファイルも管理対象にします（ディレクトリスキャンが認識する範囲と Voice ファイル API の管理範囲を揃える拡張です）
- `voice_id` に日本語などの非ASCII文字を使えます（ファイル名として使えない文字 `\ / : * ? " < > |`・制御文字・`.` `..` のみ拒否）。キャラクター名をそのまま Voice ID にできます
- `POST /v1/audio/voices/from-audio` を追加しています。参照音声をサーバー側で latent に変換して登録（`mode=register`）またはダウンロード（`mode=download`）できます
- 読み上げの要求に、参照音声そのものを載せられます（`irodori.ref_file`）。声を登録しておく必要がなく、受け取ったファイルは要求が終わると消えます（下の「Reference voices」の表）
- ランタイム管理 API を追加しています。AlSlime のエンジン管理（モデルの一覧・ダウンロード・削除・ロード／オフロード・動作モード・サーバー再起動）がこのサーバーに対して使えます
  - `GET /v1/runtime/models`（選べるモデルの一覧。各モデルのおおよその容量・ダウンロード済みか・ロード中か、コーデックの状態、ダウンロードの進捗、現在のロード状態）／`POST /v1/runtime/model`（チェックポイント切替＋ロード。ローカルパスまたは Hugging Face リポジトリID。ロードまで成功したモデルは `runtime_profile.json` へ記憶し、次回起動時はそのモデルを選んだ状態で始めます。記憶したローカルファイルが無くなっていた場合と、記憶したモデルを `POST /v1/runtime/models/delete` で削除した場合は既定のモデルに戻ります）／`POST /v1/runtime/unload`（メモリからの解放）
  - `POST /v1/runtime/models/download`（一覧のモデルをバックグラウンドで取得。初回はコーデックも一緒に取得）／`GET /v1/runtime/models/download/status`（進捗。`phase` は `idle` / `codec` / `model` / `done` / `error`）／`POST /v1/runtime/models/delete`（保存場所から削除。ロード中・取得中のモデルは 409）
  - `GET /v1/runtime/profiles`／`POST /v1/runtime/profile`（動作モード。通常モード／省メモリモード（codec を CPU へ）と、本体の計算精度 `model_precision`（`fp32` / `bf16` / `fp16`。`bf16` は CUDA / XPU、`fp16` は CUDA のときだけ選べます。`fp16` で動かない v4 のモデルと量子化モデルは `bf16` で読み込みます）。どちらも省略可で、送った項目だけが `runtime_profile.json` へ保存され、次回起動から有効）
  - `POST /v1/runtime/restart`（サーバー自身の再起動。`python -m irodori_openai_tts` 起動を前提に自己再実行します。コンテナ運用では再起動ポリシーでの復帰でも成立します）
- Hugging Face から取得したモデル（本体・トークナイザ・コーデック）の保存場所を `IRODORI_MODELS_DIR`（既定 `models/`、作業ディレクトリ基準）に固定しています。`HF_HOME` の `hub` 配下だけがここへ移り、トークンなどは `HF_HOME` のままです
- Linux の CUDA 環境では、v5 の `fp16` / `bf16` で高速な計算処理を使います。最初の1回は準備に数十秒かかることがあります。既定では、初めての長さの文のたびに速い処理を測って選ぶため、その分も待ちます。環境変数 `IRODORI_AUTOTUNE=off` でこの計測を省けます。準備の結果は `~/.triton/cache`（`TRITON_CACHE_DIR` で変更可）に残り、次の起動から使い回します
- 起動スクリプトとして `start_irodori_server.bat`（Windows）と `start_irodori_server.sh`（Linux。**動作未確認**）を同梱しています。どちらも uv の取得・Python 環境の準備・起動までを行い、`uv.lock` が変わったときだけ環境を作り直します
- `GET /health` に `voice_api_capabilities` ブロック（`latent_upload` / `unicode_voice_id` / `runtime_api` / `audio_to_latent` / `model_generation` / `inline_reference`）を追加し、AlSlime が接続先サーバーの対応状況を自動判定できるようにしています
- Irodori-TTS の v5 と v4 の両方のモデルを選べます。v5 のプログラム（`irodori_tts`）に加えて、v4 のプログラムを別の名前（`src/irodori_tts_v4/`。Irodori-TTS のタグ `v4` をそのまま同梱）で持ち、選んでいるモデルの世代に合った方で読み込みます。本家サーバーは v5 専用です
  - 世代は `GET /health` の `model.generation`（`v4` / `v5`）・`model.voice_caption_supported`（声質の説明を使えるか）・`model.meanflow`（速いモデルか）で返します。`GET /v1/runtime/models` の各モデルと `runtime` にも同じ項目が付きます
  - 読み上げ要求の項目と既定値は世代ごとに異なります。選んでいるモデルの世代に無い項目を送ると 400 を返します（下の「Model generations」）
  - v5 では、参照音声を持つ声と、声質の説明を使えないモデル（v5 Small MF）に対して送られた声質の説明（`voice_caption`）を、エラーにせず外して読み上げます
- Linux では起動時に、Python 環境に同梱された GPU 計算ライブラリ（`libcublasLt` / `libcublas` / `libnvrtc`）を PyTorch より先に読み込みます。`LD_LIBRARY_PATH` に別のバージョンの CUDA が入っている環境（CUDA 入りのコンテナイメージなど）で、ライブラリの組が食い違って読み上げが `CUBLAS_STATUS_NOT_INITIALIZED` で失敗するのを防ぐためです（下の「Installation」の注意）

導入方法・起動方法・API仕様は、上の変更点を除いて本家と同じです。以下は本家ドキュメントに、本フォークの違い（v4 のモデルの扱いなど）を書き足したものです。本家サーバーにあって本フォークに無い機能（続きの読み上げ、長さの予測、同時要求のまとめ処理）は載せていません。

For non-Japanese readers: this fork extends the voice file API for [AlSlime](https://github.com/Yaki-Mikan/alslime) integration — latent (`.pt`/`.pth`) and speaker-inversion uploads, non-ASCII voice ids, API deletion of latent voices, reference files sent inside a speech request — and adds a `voice_api_capabilities` block to `GET /health` so clients can detect these extensions. It serves both Irodori-TTS v5 and v4 checkpoints (the upstream server is v5 only); see [Model generations](#model-generations). MIT License, unchanged. Everything below is the upstream documentation with the differences of this fork written in.

---

OpenAI Text-to-Speech API compatible server for [Irodori-TTS](https://github.com/Aratako/Irodori-TTS).

This server targets [Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small). It supports voice cloning, voice design from a Voice caption, Style captions, inline tags, OpenAI-style response formats, and automatic long text chunking.

This fork also serves Irodori-TTS v4 checkpoints (v4 Small, v4.1 Small, v4 Large) with the v4 request options. See [Model generations](#model-generations).

Standard requests return one complete audio response. Chunk-level Server-Sent Events are also available for long text.

## Features

- OpenAI-compatible `POST /v1/audio/speech`
- Reference voices from files, multiple waveform or latent clips, `voices.json`, or HTTP upload
- Voice design from a Voice caption, Style captions, and Speaker Inversion
- Inline tags in the input text: free-form `[...]` tags and scoped tags such as `<whisper>...</whisper>`
- Irodori-TTS v5 and v4 checkpoints, selectable at runtime
- Up to 120 seconds of combined reference audio
- Response formats: `wav`, `mp3`, `flac`, `opus`, `aac`, `pcm`
- Automatic long text chunking
- Per-request dynamic LoRA adapter loading
- Optional bearer token auth

## Requirements

For local Python:

- Python 3.12 or newer
- uv
- FFmpeg for compressed audio formats

For Docker:

- Docker Engine with Docker Compose, or Docker Desktop
- NVIDIA Container Toolkit or Docker Desktop GPU support for CUDA inference
- ROCm-capable Docker host for AMD GPU inference

A CUDA or ROCm GPU is recommended for practical inference.

## Installation

```bash
git clone https://github.com/Aratako/Irodori-TTS-Server.git
cd Irodori-TTS-Server
uv sync --extra cu128
cp .env.example .env
```

Choose one PyTorch backend extra:

```bash
uv sync --extra cu128  # NVIDIA CUDA 12.8
uv sync --extra rocm   # AMD ROCm on Linux
uv sync --extra cpu    # CPU-only
```

The PyTorch backend extras are mutually exclusive. The `cu128` extra uses the PyTorch CUDA 12.8 index, the `rocm` extra uses the PyTorch ROCm index on Linux, and the `cpu` extra uses the CPU PyTorch index on Linux/Windows.

After syncing with a backend extra, use `uv run --no-sync ...` for the commands
below to avoid re-syncing the environment without the selected PyTorch backend
extra.

Notes for this fork (Linux with an NVIDIA GPU):

- Install with `uv sync` so that the versions in `uv.lock` are used. `torchcodec` must
  stay on 0.10.x to match PyTorch 2.10. If you install with `uv pip install` instead, do
  not pass `--torch-backend` for `torchcodec`: the CUDA build of `torchcodec` needs NVIDIA
  NPP libraries that the Python environment does not bundle. The CPU build from PyPI is
  enough.
- If `LD_LIBRARY_PATH` points at another CUDA version (for example `/usr/local/cuda/lib64`
  in a CUDA container image), the dynamic linker can pair the bundled `libcublas` with the
  system `libcublasLt`, and every synthesis fails with
  `CUDA error: CUBLAS_STATUS_NOT_INITIALIZED when calling cublasSgemm`. The server preloads
  the bundled libraries at startup to avoid this, and logs them as
  `preloaded bundled CUDA libraries: ...`. If the error still appears, put the bundled
  directories first before starting the server:

  ```bash
  N="$PWD/.venv/lib/python3.12/site-packages/nvidia"
  export LD_LIBRARY_PATH="$N/cublas/lib:$N/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
  ```

By default, the server downloads [`Aratako/Irodori-TTS-v5-Small`](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) and its bundled tokenizer from Hugging Face when the model is first loaded. In this fork the files are stored under `IRODORI_MODELS_DIR` (default `models/`). To use a local checkpoint, set:

```bash
IRODORI_CHECKPOINT=/path/to/model.safetensors
```

`IRODORI_HF_CHECKPOINT` also accepts a checkpoint subfolder inside a Hugging Face repo:

```bash
IRODORI_HF_CHECKPOINT=Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only
IRODORI_MODEL_PRECISION=bf16
```

For local checkpoints, keep the exported `tokenizer/` directory next to
`model.safetensors`, or at the parent level when checkpoints are organized into
variant subfolders. Older v4 checkpoints without bundled tokenizer assets continue
to use the tokenizer repository recorded in their checkpoint metadata.

For MeanFlow inference, set:

```bash
IRODORI_HF_CHECKPOINT=Aratako/Irodori-TTS-v5-Small-MF
```

The runtime selects the MeanFlow sampler automatically. Leave
`IRODORI_DEFAULT_NUM_STEPS` unset to use the model default (RF: 40, MeanFlow: 4).
If an existing `.env` sets it to `40`, remove or comment out that line to enable
the model default. Request-level `num_steps` overrides the server default.
Inference-time CFG and Sway Sampling settings are ignored for MeanFlow checkpoints,
and the released MeanFlow model does not accept a Voice caption.

To use a v4 model, set `IRODORI_HF_CHECKPOINT=Aratako/Irodori-TTS-v4-Small` (or select it
through `POST /v1/runtime/model`). The server remembers the last model it loaded and
selects it again on the next start.

## Running

```bash
uv run --no-sync python -m irodori_openai_tts --host 0.0.0.0 --port 8088
```

This uses the PyTorch backend selected during `uv sync`.

Open the health endpoint:

```bash
curl http://localhost:8088/health
```

## Docker

Create `.env` first:

```bash
cp .env.example .env
```

Set the backend used when the image is built:

```env
IRODORI_TTS_BACKEND=cu128
```

Supported values are `cu128`, `rocm`, and `cpu`.

On the first run, or after updating the server code, build and recreate the container:

```bash
docker compose up --build --force-recreate
```

After that, start the existing image normally:

```bash
docker compose up
```

For NVIDIA GPU settings, build and recreate with both Compose files:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build --force-recreate
```

Then use this for normal GPU startup:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up
```

For AMD ROCm, set `IRODORI_TTS_BACKEND=rocm` in `.env`, then build and recreate with the ROCm Compose file:

```bash
docker compose -f compose.yaml -f compose.rocm.yaml up --build --force-recreate
```

Then use this for normal ROCm startup:

```bash
docker compose -f compose.yaml -f compose.rocm.yaml up
```

For CPU-only Docker images, set `IRODORI_TTS_BACKEND=cpu` in `.env` before building.

Reference voices placed in `./voices` are available inside the container. Downloaded Hugging Face files are kept in a Docker volume so they are reused across container recreations.

## Quick Usage

Put a reference voice in `voices/`. Files can be added before or after the server starts; the directory is scanned when a request resolves a voice.

```text
voices/
  sample.wav
```

Then call the speech endpoint:

```bash
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "irodori-tts",
    "input": "こんにちは。これはIrodori-TTSのAPIテストです。",
    "voice": "sample",
    "response_format": "wav"
  }' \
  --output speech.wav
```

Using the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8088/v1",
    api_key="not-used",
)

with client.audio.speech.with_streaming_response.create(
    model="irodori-tts",
    voice="sample",
    input="こんにちは。これはIrodori-TTSのAPIテストです。",
    response_format="wav",
) as response:
    response.stream_to_file("speech.wav")
```

The SDK method name contains `streaming_response`, but this server still generates a complete response internally.

### Model generations

This fork serves both Irodori-TTS v5 and v4 checkpoints. The generation is decided from
the selected checkpoint, before the model is loaded:

- a checkpoint of the model list (`GET /v1/runtime/models`) has the generation listed there;
- a local file (`IRODORI_CHECKPOINT`) is v5 when its header holds a v5 model config, and v4 otherwise;
- any other Hugging Face repository is treated as v4.

`GET /health` reports it as `model.generation` (`"v4"` or `"v5"`), together with
`model.voice_caption_supported` and `model.meanflow`.

The request options differ between the generations. An option that the selected
generation does not have is rejected with HTTP 400 and a message that names the
replacement; a `null` value counts as not sent.

| | v5 | v4 |
| --- | --- | --- |
| Captions | `voice_caption`, `style_caption` | `caption` |
| Caption guidance | `cfg_scale_voice`, `cfg_scale_style`, `cfg_scale_tag`, `cfg_min_t_voice`, `cfg_min_t_style`, `cfg_min_t_tag` | `cfg_scale_caption`, `cfg_scale` |
| Caption length | `max_voice_len`, `max_style_len` | `max_caption_len` |
| `cfg_guidance_mode` | `independent`, `alternating` | `independent`, `joint`, `alternating` |
| `speaker_uncond_mode` | yes | no |
| `rf_cuda_graph`, `mf_cuda_graph` | yes (default: enabled) | no |
| Inline tags in `input` | yes | no |
| Default `num_steps` | model default (40; MeanFlow 4) | 40 |
| Default `max_seconds` | checkpoint limit (60 seconds for v5 Small) | 30 seconds |
| Default `chunk_min_chars` | 150 (`IRODORI_DEFAULT_CHUNK_MIN_CHARS`) | 80 (`IRODORI_DEFAULT_CHUNK_MIN_CHARS_V4`) |
| `IRODORI_COMPILE_MODEL`, `IRODORI_COMPILE_DYNAMIC` | not used | used |

With a v5 model, a Voice caption cannot be combined with a reference voice, and the
MeanFlow model does not accept one. In both cases this fork drops the Voice caption,
logs a warning and synthesizes the request, so that a client that sends a fixed caption
per character keeps working.

If the model is switched to the other generation after a request was accepted and before
the model is loaded for it, the request is rejected with HTTP 400
(`The selected model changed while the request was being prepared. Retry the request.`).

### Captions and Tags (v5)

Irodori-TTS v5 takes two captions. A **Voice caption** describes who speaks and is a
speaker source of its own; a **Style caption** describes how the text is spoken and
works with any speaker source. Captions can be written in Japanese or English.

For voice design without reference audio, use the built-in `none` voice and
describe the voice with `irodori.voice_caption`:

```bash
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "irodori-tts",
    "input": "本日はお越しいただき、ありがとうございます。",
    "voice": "none",
    "response_format": "wav",
    "irodori": {
      "voice_caption": "落ち着いた低めの女性の声。",
      "style_caption": "丁寧で穏やかな話し方。"
    }
  }' \
  --output voice_design.wav
```

A request takes its voice from one source, so a Voice caption cannot be combined
with a reference voice (this fork drops the Voice caption in that case and logs a
warning). When a request has a Voice caption and no `voice`, the
caption is used instead of `IRODORI_DEFAULT_VOICE`.

To control the delivery of a cloned voice, combine a registered reference voice
with a Style caption:

```bash
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "irodori-tts",
    "input": "[cheerful, animated]それでは、元気よく始めましょう！",
    "voice": "alice",
    "response_format": "wav",
    "irodori": {
      "style_caption": "明るく元気で、楽しそうな話し方。"
    }
  }' \
  --output styled_clone.wav
```

Tags are written inside `input`: free-form tags such as `[soft breathy giggle]` or
`[calm, matter-of-fact]` describe delivery and non-verbal sounds in English, and
scoped tags (`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`,
`<forceful>`) apply up to their closing tag. Text without any tags tends to be
read flatly. See the
[inference and control guide](https://github.com/Aratako/Irodori-TTS/blob/main/docs/inference.md)
of Irodori-TTS for how to write tags and captions.

### Caption (v4)

The v4 models take one caption, which describes both the voice and the delivery.
They support pure Voice Design without reference audio and caption-controlled
voice cloning. They have no inline tags.

For pure Voice Design, use the built-in `none` voice and describe the desired
voice and delivery with `irodori.caption`:

```bash
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "irodori-tts",
    "input": "本日はお越しいただき、ありがとうございます。",
    "voice": "none",
    "response_format": "wav",
    "irodori": {
      "caption": "落ち着いた低めの女性の声。丁寧で穏やかな話し方。"
    }
  }' \
  --output voice_design.wav
```

For caption-controlled voice cloning, specify both a registered reference voice
and a caption. The reference supplies the speaker identity while the caption
guides voice characteristics and delivery:

```bash
curl http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "irodori-tts",
    "input": "それでは、元気よく始めましょう！",
    "voice": "alice",
    "response_format": "wav",
    "irodori": {
      "caption": "明るく元気で、楽しそうな話し方。"
    }
  }' \
  --output styled_clone.wav
```

The `none` voice is available when `IRODORI_ALLOW_NO_REF_VOICE=true`, which is
enabled by default.

## API

### `GET /health`

Returns server status and current configuration. This endpoint does not load the model.

### `GET /v1/models`

Returns the model ID accepted by the speech endpoint.

Example response:

```json
{
  "object": "list",
  "data": [
    {
      "id": "irodori-tts",
      "object": "model",
      "created": 0,
      "owned_by": "irodori-tts"
    }
  ]
}
```

### `POST /v1/audio/speech`

Synthesizes speech and returns audio bytes.

Request fields:

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `model` | string | yes | Use `irodori-tts` unless you changed `IRODORI_MODEL_NAME`. |
| `input` | string | yes | Text to synthesize. |
| `voice` | string or object | no | Voice ID, or `{ "id": "voice_id" }`. Uses `IRODORI_DEFAULT_VOICE` if omitted. |
| `response_format` | string | no | `wav`, `mp3`, `flac`, `opus`, `aac`, or `pcm`. |
| `speed` | number | no | Speaking speed, from `0.25` to `4.0`. Higher is faster; internally this is converted to an inverse duration scale. |
| `stream_format` | string | no | Set to `sse` to receive chunk-level Server-Sent Events. |
| `irodori` | object | no | Irodori-specific inference options. |

When `stream_format: "sse"` is set, the response is `text/event-stream`.
The server synthesizes each text chunk sequentially and emits one `audio_chunk`
event per chunk, followed by a final `done` event:

For consistent voice tone across chunks, specify a reference voice with `voice`,
`irodori.ref_wav`, or `irodori.ref_wavs`. Without a reference, each chunk is synthesized
independently and the perceived voice tone may vary between chunks.

```bash
curl -N http://localhost:8088/v1/audio/speech \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{
    "model": "irodori-tts",
    "input": "最初の文です。次の文です。",
    "voice": "sample",
    "response_format": "wav",
    "stream_format": "sse",
    "irodori": {
      "chunking_enabled": true,
      "chunk_min_chars": 1
    }
  }'
```

```text
event: audio_chunk
data: {"index":0,"text":"最初の文です。","format":"wav","media_type":"audio/wav","audio_base64":"...","seed":123,"total_to_decode":0.1}

event: audio_chunk
data: {"index":1,"text":"次の文です。","format":"wav","media_type":"audio/wav","audio_base64":"...","seed":123,"total_to_decode":0.1}

event: done
data: {"chunks":2}
```

Each `audio_base64` value contains a complete audio file for that chunk, so
clients can decode and enqueue chunks while later chunks are still generating.

Irodori-specific options:

```json
{
  "model": "irodori-tts",
  "input": "こんにちは。",
  "voice": "sample",
  "response_format": "wav",
  "speed": 1.1,
  "irodori": {
    "num_steps": 24,
    "cfg_scale_text": 3.0,
    "cfg_scale_speaker": 5.0,
    "cfg_scale_tag": 5.0,
    "lora_adapter": "/models/adapters/speaker-a",
    "seed": 1234,
    "t_schedule_mode": "sway",
    "sway_coeff": -1.0
  }
}
```

Common `irodori` options:

| Field | Notes |
| --- | --- |
| `num_steps` | Sampling steps. Overrides `IRODORI_DEFAULT_NUM_STEPS`; if neither is set, v5 uses the model default (RF: 40, MeanFlow: 4) and v4 uses 40. |
| `seed` | Fixed random seed for reproducible output. |
| `cfg_scale_text` | Strength of text guidance. |
| `cfg_scale_speaker` | Strength of speaker/reference-voice guidance. |
| `cfg_scale_voice` / `cfg_scale_style` | (v5) Strength of Voice caption and Style caption guidance. |
| `cfg_scale_tag` | (v5) Strength of the tags written in the text. |
| `cfg_guidance_mode` | `independent` (every guided input at every step) or `alternating` (one input per step). v4 also accepts `joint`. |
| `lora_adapter` | PEFT LoRA adapter directory to load dynamically for this request. The adapter is not merged into the base checkpoint. |
| `t_schedule_mode` | Sampling schedule, usually `linear` or `sway`. |
| `sway_coeff` | Sway schedule coefficient when using `t_schedule_mode: "sway"`. |
| `chunking_enabled` | Enable or disable automatic long text chunking for this request. |
| `chunk_min_chars` | Minimum non-space characters before a chunk split point is used. |
| `first_sentence_chunk_min_chars` | Optional minimum non-space characters used only for splitting the first sentence. |
| `ref_wav` / `ref_latent` | One reference waveform or precomputed latent path. |
| `ref_wavs` / `ref_latents` | Ordered arrays of reference paths. The runtime concatenates them and applies the reference-duration limit. Do not combine singular and plural reference fields. |
| `ref_file` | (this fork) One reference file sent in the request itself: `{"filename": "voice.wav", "data": "<base64>"}`. Do not combine with the other reference fields or `no_ref`. |
| `max_ref_seconds` | Override the reference-duration limit. When omitted, the checkpoint value is used (120 seconds for v5 Small and v4 Small); legacy checkpoints fall back to 30 seconds. |
| `voice_caption` | (v5) Description of the speaker. A speaker source of its own: not combined with a reference voice. |
| `style_caption` | (v5) Description of the delivery. Works with any speaker source. |
| `max_seconds` | Upper bound of the generated length. When omitted, v5 uses the checkpoint limit (60 seconds for v5 Small) and v4 uses 30 seconds. |
| `max_voice_len` / `max_style_len` | (v5) Optional maximum caption token lengths. |
| `caption` | (v4) Voice/style description for caption-enabled VoiceDesign checkpoints. Ignored by checkpoints without caption conditioning. |
| `cfg_scale_caption` | (v4) Strength of caption guidance. |
| `max_caption_len` | (v4) Optional maximum caption token length. |

With a v5 model, the options of v4 (`caption`, `cfg_scale_caption`, `max_caption_len`, `cfg_scale`, and the `joint` guidance mode) are rejected with an error that names the replacement. With a v4 model, the options marked (v5) are rejected in the same way.

Dynamic LoRA loading is per runtime process. The first request for an adapter loads it into memory; later requests for the same adapter reuse the cached adapter. To run the base model after an adapter has been loaded, omit `lora_adapter` or set it to `null`, `"none"`, or `"base"`. With a v4 model, dynamic LoRA is not compatible with `IRODORI_COMPILE_MODEL=true`.

### Voice Management

The server scans `IRODORI_VOICES_DIR` for voice files. File stems become voice IDs.

Supported audio extensions:

- `.wav`
- `.flac`
- `.mp3`
- `.m4a`
- `.ogg`
- `.opus`
- `.aac`
- `.webm`

Latent references and Speaker Inversion are also supported:

- `.pt`
- `.pth`
- `.speaker.safetensors`

Examples:

```text
voices/
  alice.wav      -> voice: "alice"
  bob.flac       -> voice: "bob"
  cached.pt      -> voice: "cached"
```

Each file discovered this way becomes a separate voice. The server does not infer
that similarly named files belong to the same speaker.

Reference voices can be supplied in five ways:

| Method | Single reference | Multiple references | Lifetime |
| --- | --- | --- | --- |
| Place a file in `voices/` | yes | no | Persistent; the filename stem becomes the voice ID. |
| Voice upload API | yes | no | Persistent; each upload creates or replaces one voice file. |
| `voices/voices.json` alias | yes | yes | Persistent; use `ref_wavs` or `ref_latents` to group multiple files under one voice ID. |
| Request-level `irodori.ref_wav` / `irodori.ref_wavs` | yes | yes | One request only; no voice is registered. |
| Request-level `irodori.ref_file` (this fork) | yes | no | One request only; the file is sent in the request and removed when it ends. |

`irodori.ref_file` accepts the same file types as the voice upload API (audio, `.pt`/`.pth`
latents and `.speaker.safetensors`) up to 50 MiB. The file name is used only to determine
the type. Larger files are rejected with HTTP 413.

Paths passed directly in a request are resolved on the server, not on the client
machine. They must be local paths visible to the server process; HTTP URLs are not
accepted. With Docker, use paths visible inside the container. A remote client
that cannot provide a server-side path can upload a single reference and use the
resulting voice ID. Reusable multi-file groups still require a server-side
`voices.json` definition.

To register multiple clips as one persistent voice, create `voices/voices.json`:

```json
{
  "alice": "alice.wav",
  "bob": "bob_reference.flac",
  "cached": "cached.pt",
  "alice_long": {
    "ref_wavs": ["alice_01.wav", "alice_02.wav", "alice_03.wav"]
  }
}
```

Paths in `voices.json` are resolved relative to `IRODORI_VOICES_DIR`. Array entries
are processed in the order shown. The example above registers the three clips as
one voice named `alice_long`, which can then be used like any other voice:

```json
{
  "model": "irodori-tts",
  "input": "登録済みの複数参照音声を使用します。",
  "voice": "alice_long",
  "response_format": "wav"
}
```

The upload API accepts one file at a time and does not append clips to an existing
voice group. To create a reusable multi-clip voice, place or upload the individual
files and define their grouping in `voices.json`. For a one-off request that does
not need registration, pass the paths directly with `irodori.ref_wavs` or
`irodori.ref_latents` as described below.

Text-only inference is available with `voice: "none"` when `IRODORI_ALLOW_NO_REF_VOICE=true`.

Voice file endpoints:

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/v1/audio/voices` | List resolved voices. |
| `POST` | `/v1/audio/voices` | Upload voice file with multipart `file` and optional `voice_id`. |
| `GET` | `/v1/audio/voices/{voice_id}` | Get uploaded voice file metadata. |
| `PUT` | `/v1/audio/voices/{voice_id}` | Replace uploaded voice file. |
| `DELETE` | `/v1/audio/voices/{voice_id}` | Delete uploaded voice file. |

Upload example:

```bash
curl http://localhost:8088/v1/audio/voices \
  -F voice_id=sample \
  -F file=@sample.wav
```

## Long Reference Audio

Irodori-TTS-v5-Small and v4-Small accept up to 120 seconds of combined reference audio. Pass
multiple clips in input order with `irodori.ref_wavs`. These paths refer to files
visible to the server process, or to the container when running with Docker:

```json
{
  "model": "irodori-tts",
  "input": "複数の参照音声を使った音声合成です。",
  "irodori": {
    "ref_wavs": [
      "voices/speaker_01.wav",
      "voices/speaker_02.wav",
      "voices/speaker_03.wav"
    ]
  }
}
```

The clips are encoded separately, concatenated in the supplied order, and cut at
the checkpoint-specific reference limit. The model was trained using concatenated
short clips, so multiple representative clips from the same speaker are the
recommended way to use the extended context. A single long recording is accepted,
but its behavior is less established because it does not match the primary
training construction.

`ref_latents` provides the equivalent ordered input for precomputed latent files.
Do not mix waveform and latent references, or singular and plural forms in the
same request. Set `irodori.max_ref_seconds` only when an explicit override is
needed; omitting it uses checkpoint metadata and preserves the 30-second fallback
for older checkpoints.

## Long Text Chunking

Long text chunking is enabled by default.

When enabled, the server splits text only when both conditions are met:

- the current chunk has at least `chunk_min_chars` non-space characters (default: 150 for v5, 80 for v4)
- the current character is punctuation or a line break

Tags are handled as follows: the text is not split inside a free-form `[...]` tag,
a scoped tag that is open where the text is split is closed at the end of the
chunk and opened again in the next one, and tags do not count towards
`chunk_min_chars`. Each chunk is synthesized on its own, so a delivery tag at the
beginning of the text does not carry over to later chunks; repeat it where needed,
or disable chunking (a single generation covers up to 60 seconds).

Set `irodori.first_sentence_chunk_min_chars` to use a smaller threshold only
for the first sentence. Later sentences keep the normal `chunk_min_chars`
threshold.

Each chunk is synthesized sequentially, then concatenated into one audio response.

Per-request override:

```json
{
  "model": "irodori-tts",
  "input": "長い本文...",
  "voice": "sample",
  "response_format": "wav",
  "irodori": {
    "chunking_enabled": true,
    "chunk_min_chars": 150,
    "first_sentence_chunk_min_chars": 1
  }
}
```

If `irodori.seconds` is set, chunking is skipped because that fixed duration applies to the whole request.

## Request Queue

Only one synthesis request runs at a time by default. Additional requests wait for an available slot.

You can tune the queue with:

```env
IRODORI_MAX_CONCURRENT_SYNTHESIS=1
IRODORI_SYNTHESIS_WAIT_TIMEOUT=300
```

If the model is still loading or no synthesis slot becomes available before the configured timeout, the server returns HTTP 503.

## Configuration

Server defaults are configured with environment variables. For local runs and Docker Compose, copy `.env.example` to `.env` and edit it as needed.

All environment variables use the `IRODORI_` prefix. Request fields override these defaults when the corresponding option is provided in the API request.

| Variable | Default | Notes |
| --- | --- | --- |
| `IRODORI_HOST` | `0.0.0.0` | Server host. |
| `IRODORI_PORT` | `8088` | Server port. |
| `IRODORI_TTS_BACKEND` | `cu128` | Docker build backend: `cu128`, `rocm`, or `cpu`. |
| `IRODORI_API_KEY` | unset | Optional bearer token. |
| `IRODORI_MODEL_NAME` | `irodori-tts` | Model ID used in requests. |
| `IRODORI_HF_CHECKPOINT` | `Aratako/Irodori-TTS-v5-Small` | Hugging Face repo or `repo/subfolder` containing `model.safetensors` and optional bundled tokenizer assets. |
| `IRODORI_CHECKPOINT` | unset | Local checkpoint path. Takes precedence over `IRODORI_HF_CHECKPOINT`; keep a bundled `tokenizer/` beside the checkpoint or above its variant subfolder. |
| `IRODORI_CODEC_REPO` | `Aratako/Semantic-DACVAE-Japanese-32dim` | DACVAE codec repo or path. |
| `IRODORI_MODELS_DIR` | `models` | (AlSlime fork) Where downloaded checkpoints, tokenizers and the codec are stored (`HF_HUB_CACHE`). Relative to the working directory. |
| `IRODORI_MODEL_DEVICE` | `auto` | `auto`, `cuda`, `mps`, or `cpu`. |
| `IRODORI_CODEC_DEVICE` | `auto` | `auto`, `cuda`, `mps`, or `cpu`. |
| `IRODORI_MODEL_PRECISION` | `fp32` | `fp32`, `bf16` or `fp16` (CUDA only; v4 and quantized checkpoints load in `bf16` instead). |
| `IRODORI_CODEC_PRECISION` | `fp32` | `fp32`, `bf16` or `fp16` (CUDA only; v4 checkpoints use `bf16` instead). |
| `IRODORI_COMPILE_MODEL` | `false` | (v4 only) Enable `torch.compile` for core inference methods. Keep disabled when using dynamic LoRA adapters. |
| `IRODORI_COMPILE_DYNAMIC` | `false` | (v4 only) Use `dynamic=True` for `torch.compile`. |
| `IRODORI_PRELOAD` | `false` | Load the model during startup. |
| `IRODORI_MODEL_LOAD_TIMEOUT` | `300` | Seconds to wait for model loading. |
| `IRODORI_MAX_CONCURRENT_SYNTHESIS` | `1` | Maximum simultaneous synthesis jobs. |
| `IRODORI_SYNTHESIS_WAIT_TIMEOUT` | `300` | Seconds to wait for a synthesis slot. |
| `IRODORI_EMPTY_CACHE_INTERVAL` | `10` | Release the accelerator allocator cache every N syntheses. `0` disables it, `1` releases after every synthesis. |
| `IRODORI_VOICES_DIR` | `voices` | Directory scanned for reference voices. |
| `IRODORI_DEFAULT_VOICE` | unset | Used when request omits `voice`. |
| `IRODORI_ALLOW_NO_REF_VOICE` | `true` | Allow `voice: "none"` text-only inference. |
| `IRODORI_DEFAULT_RESPONSE_FORMAT` | `wav` | Default response format. |
| `IRODORI_DEFAULT_NUM_STEPS` | unset | Default sampling steps. When unset, v5 uses the model default (RF: 40, MeanFlow: 4) and v4 uses 40. |
| `IRODORI_DEFAULT_T_SCHEDULE_MODE` | `linear` | Default timestep schedule. |
| `IRODORI_DEFAULT_SWAY_COEFF` | `-1.0` | Default sway coefficient. Used only when `t_schedule_mode` is `sway`. |
| `IRODORI_DEFAULT_DURATION_SCALE` | `1.0` | Default duration scale. |
| `IRODORI_DEFAULT_CFG_SCALE_TEXT` | `3.0` | Default text CFG scale. |
| `IRODORI_DEFAULT_CFG_SCALE_SPEAKER` | `5.0` | Default speaker CFG scale. |
| `IRODORI_DEFAULT_CFG_SCALE_VOICE` | `3.0` | (v5) Default Voice caption CFG scale. |
| `IRODORI_DEFAULT_CFG_SCALE_STYLE` | `5.0` | (v5) Default Style caption CFG scale. |
| `IRODORI_DEFAULT_CFG_SCALE_TAG` | `5.0` | (v5) Default CFG scale of the tags in the text. |
| `IRODORI_DEFAULT_CFG_GUIDANCE_MODE` | `independent` | Default CFG guidance mode: `independent` or `alternating` (v4 also accepts `joint`). |
| `IRODORI_DEFAULT_MAX_SECONDS` | unset | Upper bound of the generated length. When unset, v5 uses the checkpoint limit (60 seconds for v5 Small) and v4 uses 30 seconds. |
| `IRODORI_DEFAULT_MAX_REF_SECONDS` | unset | Reference-duration override. Unset uses the checkpoint value (120 seconds for v5 Small and v4 Small); legacy checkpoints fall back to 30 seconds. |
| `IRODORI_DEFAULT_CHUNKING_ENABLED` | `true` | Enable punctuation-aware chunking by default. |
| `IRODORI_DEFAULT_CHUNK_MIN_CHARS` | `150` | Minimum non-space characters before a split point is used, for v5 models. |
| `IRODORI_DEFAULT_CHUNK_MIN_CHARS_V4` | `80` | (AlSlime fork) The same threshold for v4 models. |
| `IRODORI_DEFAULT_FIRST_SENTENCE_CHUNK_MIN_CHARS` | unset | Minimum non-space characters before the first sentence split point is used. Unset keeps normal `chunk_min_chars` behavior. |

## Development

Run tests:

```bash
uv run --extra dev pytest
```

Run lint:

```bash
uv run --extra dev ruff check src tests
```

Run import/bytecode checks:

```bash
uv run python -m compileall src tests
```

## License

This server code is released under the MIT License. See [LICENSE](LICENSE).

Model weights and codec assets are distributed separately. Check the Hugging Face model cards for their licenses and usage terms:

- [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)
- [Aratako/Irodori-TTS-v4-Small](https://huggingface.co/Aratako/Irodori-TTS-v4-Small)
- [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
