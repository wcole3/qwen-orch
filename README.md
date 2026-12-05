# Run Qwen locally with llama.cpp or SGLang

A handful of scripts to download **Qwen3.6-27B** and **Qwen3.8-27B** (plus a
few community finetunes up to 40B, Gemma 4, Recursive's Flint, Thinking
Machines' Inkling 2 Mini, and Qwen4-35B-A3B with its 1M-token window) and serve
them on your own GPU, behind an OpenAI-compatible API, tuned for **precise
coding**. GGUF goes through llama.cpp — a host build, or the official
container; the NVFP4 safetensors checkpoints go through SGLang in Docker.

The point is that one command gets you a working server. Every model in the
table launches with settings that already match its own recommendations —
sampling, context length, speculative decoding, vision — instead of leaving you
to reconstruct them from a dozen model cards.

- **MTP speculative decoding** is baked into most of the GGUFs (~1.4–2.2×
  faster generation, identical output) — no separate draft model to manage.
- **Vision** works out of the box on Qwen3.8: the projector is downloaded and
  wired up for you.
- **Per-model defaults** live in one table, so `./run.sh <key>` is the whole
  command, and `--save-defaults` makes your own tweaks stick.

Qwen3.6 keys are unprefixed (`q8`, `bf16`, …); Qwen3.8 keys are prefixed `38-`.

Most of this is one person on one workstation. The exception is
[`deploy.sh`](#deploysh-a-shared-server-in-docker): one command that puts a
model on a box for a team — several slots, a shared context pool, an API key,
nothing compiled on the host.

## Quick start

```bash
./fetch-models.sh          # menu: every model, its size, and your free space
./fetch-models.sh q8       # Qwen3.6-27B Q8_0 — 29 GB down, 28 GiB on disk
./run.sh q8                # serve on http://0.0.0.0:8081 (OpenAI-compatible /v1)
```

```bash
./fetch-models.sh 38-q8    # Qwen3.8-27B + vision — 29 GB + 0.9 GB projector
./run.sh 38-q8             # serves text, images and video
./run.sh --list            # every model: disk, VRAM, defaults
```

```bash
docker pull lmsysorg/sglang:qwen4   # one image for both SGLang scripts
./run-sglang.sh            # Qwen3.8-27B NVFP4 under SGLang, http://0.0.0.0:30000/v1
./run-sglang-qwen4.sh      # or Qwen4-35B-A3B NVFP4, 500k context (--ctx 1M), same port
```

```bash
./deploy.sh flint-q4       # Flint for a team: pulls the llama.cpp image, fetches
                           # 25 GB, serves 8 slots with an API key, waits for health
./deploy.sh smoke          # 8 parallel requests + a tool call against it
./deploy.sh inkling-q4     # or Inkling 2 Mini (vision) on the same box instead
```

Point any OpenAI-compatible client at `http://localhost:8081/v1`:

```bash
curl -s http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a bash one-liner to count files by extension."}]}'
```

## Requirements

- **An NVIDIA GPU**, ideally with enough VRAM to hold the model (see
  [How much VRAM?](#how-much-vram)). The scripts always request full GPU
  offload (`-ngl 99`).
- **A CUDA build of llama.cpp** — see [Building llama.cpp](#building-llamacpp).
  Set `LLAMA_SERVER` if yours is not in a location [env.sh](env.sh) probes.
  Or no build at all: `./run.sh <key> --docker` and `./deploy.sh` use the
  official llama.cpp image, which needs Docker and nvidia-container-toolkit
  instead.
- **Python 3 with the `venv` module** — `fetch-models.sh` uses the `hf` CLI
  from your `PATH`, and otherwise installs it into `./.venv` (not
  `pip --user`, which current Debian and Ubuntu refuse).
- **Disk space**, from 17 GiB for one small model to ~520 GiB for all of them.
  See [Disk space](#disk-space).

Developed on Linux against an RTX PRO 6000 Blackwell (96 GB), which fits every
entry in the table at full 262k context and gets the native FP4 path for the
NVFP4 quants. Nothing here is specific to that card — smaller GPUs work with a
smaller quant, a shorter context, or both.

## Models

Download is what comes over the wire; disk is the free space you need to hold
it. They differ because HuggingFace counts in decimal GB and `df` counts in
GiB — 29 GB of bytes occupies 27 GiB — so the ~7% gap is a unit change, not
overhead.

| key | download | disk | ~VRAM* | what it is |
|---|---|---|---|---|
| `nvfp4` | 18 GB | 17 GiB | 40 GB | [CodeFault NVFP4-A](https://huggingface.co/CodeFault/Nvidia-Qwen3.6-27B-NVFP4-GGUF): NVFP4 FFN+attention, MTP head BF16. Native Blackwell FP4 kernels — fastest. |
| `nvfp4-attn` | 28 GB | 27 GiB | 50 GB | Same repo, attention upcast to BF16 — quality/speed middle ground. |
| `q8` | 29 GB | 28 GiB | 50 GB | [unsloth MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF) `Q8_0` — near-lossless 8-bit. |
| `bf16` | 55 GB | 51 GiB | 76 GB | Same repo, BF16 split GGUF — full-precision reference. |
| `hauhau` | 44 GB | 41 GiB | 51 GB | [HauhauCS Aggressive](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive) `Q8_K_P` — uncensored 35B-A3B MoE (256 experts). No MTP head → MTP off by default. |
| `huihui` | 29 GB | 28 GiB | 50 GB | [huihui-ai abliterated MTP-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.6-27B-abliterated-MTP-GGUF) `Q8_0` — 27B abliterated, official GGUF of [the safetensors original](https://huggingface.co/huihui-ai/Huihui-Qwen3.6-27B-abliterated), MTP intact. |
| `aeon` | 29 GB | 28 GiB | 50 GB | [theLittleStone MTP-i1 GGUF](https://huggingface.co/theLittleStone/Qwen3.6-27B-AEON-Ultimate-Uncensored-MTP-i1-GGUF) `Q8_0` — imatrix conversion of [AEON Ultimate Uncensored BF16](https://huggingface.co/AEON-7/Qwen3.6-27B-AEON-Ultimate-Uncensored-BF16) with the MTP head kept. |
| `deckard` | 43 GB | 40 GiB | 57 GB† | [DavidAU NEO-CODE IMatrix-MAX GGUF](https://huggingface.co/DavidAU/Qwen3.6-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking-NEO-CODE-Di-IMatrix-MAX-GGUF) `Q8_0` — his own GGUF of the [40B Deckard/Heretic finetune](https://huggingface.co/DavidAU/Qwen3.6-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking), a layer-stacked 27B (96 layers vs 65). No MTP head; KV ≈1.5× per token → defaults to 131k ctx. |
| `nvfp4-unsloth` | 23 GB | 22 GiB | — | [official unsloth NVFP4](https://huggingface.co/unsloth/Qwen3.6-27B-NVFP4), **safetensors — vLLM/SGLang only**. `run.sh` refuses it; serve with `vllm serve unsloth/Qwen3.6-27B-NVFP4` (vLLM reads the same HF cache). No unsloth NVFP4 *GGUF* exists, and safetensors→GGUF NVFP4 conversion is [known-flaky](https://github.com/ggml-org/llama.cpp/discussions/23627). |
| `38-q8` | 29 GB + 0.9 | 27 GiB + 1 | 51 GB‡ | **Qwen3.8-27B**, [unsloth GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) `Q8_0` + `mmproj-F16` — vision-language, MTP baked in. |
| `38-bf16` | 55 GB + 0.9 | 51 GiB + 1 | 76 GB | Same repo, BF16 split GGUF + the same projector — full-precision reference. |
| `38-huihui` | 29 GB + 0.9 | 27 GiB + 1 | 51 GB‡ | **Qwen3.8-27B abliterated**, [huihui-ai GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF) `Q8_0` + `mmproj-model-bf16` — official GGUF of [the safetensors original](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated); vision and MTP untouched by the ablation. Its own repo directory, so its projector is a second 0.9 GB download. A `Q8_0_L` (38.8 GB, ablated tensors kept at BF16) sits in the same repo. |
| `38-nvfp4` | 17 GB | 16 GiB§ | — | [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4), **safetensors — SGLang only**. `run.sh` refuses it; serve with [`./run-sglang.sh`](#run-sglangsh-sglang-in-docker). W4A4 + FP8 projections, ~16.5 GB of weights, and the checkpoint declares FP8 KV. |
| `qwen4-nvfp4` | 46.9 GB | 44 GiB§ | — | **Qwen4-35B-A3B** MoE, [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), **safetensors — SGLang only**. Hybrid GDN + sparse attention, vision, MTP head, **1,048,576-token** native context. Serve with [`./run-sglang-qwen4.sh`](#run-sglang-qwen4sh-qwen4-35b-a3b-up-to-1m-context). |
| `g4-heretic` | 17 GB + 1.2 | 16 GiB + 1 | ~25 GB (est.) | **Gemma 4 26B-A4B** MoE, [llmfan46 heretic GGUF](https://huggingface.co/llmfan46/gemma-4-26B-A4B-it-uncensored-heretic-GGUF) `Q4_K_M` + `mmproj-BF16` — uncensored, vision. ~4B active params, so decode is fast. MTP via Google's separate drafter (see below). |
| `g4-huihui` | 17 GB + 1.2 | 16 GiB + 1 | ~25 GB (est.) | **Gemma 4 26B-A4B** MoE, [groxaxo UD GGUF](https://huggingface.co/groxaxo/Huihui-gemma-4-26B-A4B-it-abliterated-GGUF) `UD-Q4_K_M` + `mmproj-F16` of [huihui-ai's abliteration](https://huggingface.co/huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated) — vision. MTP via Google's separate drafter (see below). |
| `flint-q4` | 25 GB | 24 GiB | 43 GB¶ | **Recursive Flint** (40B-A2.5B MoE), [unsloth GGUF](https://huggingface.co/unsloth/flint-GGUF) `UD-Q4_K_XL` — text only, ~2.5B active params so decode is fast. Defaults are for a team: 8 slots on a shared 655k-token KV pool. Needs llama.cpp ≥ b11803; serve with [`./deploy.sh`](#deploysh-a-shared-server-in-docker). |
| `flint-nvfp4` | 23 GB | 22 GiB | 41 GB¶ | Same model, [Recursive's own NVFP4 GGUF](https://huggingface.co/RecursiveSI/flint-nvfp4-gguf) — quantization-aware 4-bit, within about a point of BF16 on Recursive's benchmarks. Same team defaults. Recursive tested it on Blackwell only. |
| `inkling-q4` | 17.6 GB + 0.6 | 17 GiB + 1 | 42 GB‖ | **Thinking Machines Inkling 2 Mini** (26B-A5.4B looped MoE), [unsloth GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) `UD-Q4_K_XL` in the mainline llama.cpp layout + `mmproj-F16` — text and image in. Defaults are for a team: 8 slots on a shared 524k KV pool. Needs llama.cpp ≥ b12611; serve with [`./deploy.sh`](#inkling-2-mini). |
| `inkling-q8` | 22.9 GB + 0.6 | 22 GiB + 1 | 40 GB‖ | Same repo, `UD-Q8_K_XL` — the lossless reference (original NVFP4 experts, the rest BF16). 5 GiB more weights, so a smaller 393k pool. |

\* at each model's *own* defaults (262k context, f16 KV unless its `args` say
otherwise). Smaller `--ctx` or `--kv q8_0` shrinks it a lot — see
[How much VRAM?](#how-much-vram).
† at its default 131k context; ~69 GB at 262k (`--ctx 262144` still fits).
‡ measured on `38-q8` (51,230 MiB, projector loaded, 262k f16). `38-huihui`
carries the same number: identical architecture, identical 866-tensor set, and
a byte-for-byte identical 29.047 GB file size. `38-bf16` is extrapolated from
the measurement by the weight delta.

¶ measured: 43,100 MiB (`flint-q4`) and 40,650 MiB (`flint-nvfp4`) with all 8
slots and the full 655,360-token pool at f16.
The pool is allocated up front, so use barely moves it (43,170 MiB after
700k tokens of prompts). That leaves about 2.9 GiB on a 48 GB card (46,068 MiB
as `nvidia-smi` counts it).

‖ measured: 41,811 MiB (`inkling-q4`, 524,288-token pool) and 40,257 MiB
(`inkling-q8`, 393,216-token pool), 8 slots, projector loaded, f16 KV,
`--ubatch 64`. Unlike the other entries, most of what the pool costs here is
not KV — see [Inkling 2 Mini](#inkling-2-mini).

The `+ 0.9` / `+ 1` on the Qwen3.8 rows is the vision projector. `38-q8` and
`38-bf16` live in one directory, so theirs is downloaded once and counted once;
`38-huihui` is a different repo and carries its own copy.

§ `38-nvfp4` and `qwen4-nvfp4` are pulled by the SGLang container into the
same HF cache on first launch, so `./fetch-models.sh <key>` is optional — a
pre-pull, not a prerequisite.

The Gemma 4 entries use Google's sampler (temp 1.0, top-p 0.95, top-k 64) in
both thinking modes instead of the Qwen pair — the table's `sampling` field.
Their image budgets run 70–1120 tokens, so they carry no `--image-min-tokens`
floor. Gemma 4 keeps its MTP head out of the weights, as a separate drafter —
[`google/gemma-4-26B-A4B-it-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant),
taken here as [AtomicChat's `Q8_0` GGUF](https://huggingface.co/AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF)
(0.46 GB, shared by both keys). The table's `draftrepo`/`draft` fields name it;
`fetch-models.sh` downloads it and `run.sh` passes it as `-md` with
`--spec-type draft-mtp`, so `--mtp N` / `--no-mtp` work as for the Qwen
entries. It shares the target's KV cache, so it adds no KV memory. It was
trained against stock Gemma 4, so expect somewhat lower acceptance on the
heretic/abliterated weights.

### Qwen3.8 vs Qwen3.6

Qwen3.8-27B is a different architecture, not a point release — GGUF arch
`qwen35`, hidden layout `16 × (3 × Gated DeltaNet → 1 × Gated Attention)`,
64 layers, 24 Q heads / 4 KV heads at head-dim 256, and a **native vision
encoder** (images and video, 27-layer ViT, patch 16). Three things follow:

- **Vision is wired in.** The table entries carry an `mmproj` field;
  `fetch-models.sh` downloads it and `run.sh` passes `--mmproj` automatically.
  `--no-vision` serves text-only and frees the projector's memory.
- **Different sampling.** Qwen recommends **temp 1.0** in thinking mode (3.6
  wants 0.6), so every Qwen3.8 entry sets `temp=1.0` in the table's `temp` field.
  Every other sampler value is unchanged.
- **`reasoning_effort`.** Its template accepts `low`, `medium`, `xhigh`
  (default) — exposed as `--effort`. There is no `none`; use `--no-think`.

`38-q8` and `38-bf16` share one repo directory, so their 0.9 GB projector is
downloaded once and reused. `38-huihui` comes from huihui-ai's own repo, so it
downloads a second projector of its own.

The four finetune quants are provisional Q8-class picks; other sizes exist in
the same repos — edit the `file`/`path`/`size`/`disk`/`vram` fields in
[env.sh](env.sh) to switch.

## Disk space

Weights go to the standard HuggingFace cache — `~/.cache/huggingface/hub`,
laid out as `models--<org>--<name>/snapshots/<commit>/` — the same one
transformers, vLLM and the SGLang container read, so a model fetched once
serves them all. The scripts resolve load paths inside it themselves. Put it on
another filesystem the usual HuggingFace way:

```bash
export HF_HOME=/mnt/big/huggingface      # or HF_HUB_CACHE for just hub/
```

Per-model requirements are the `disk` column above and in `./run.sh --list`.
**Holding every entry at once takes ~520 GiB.** Nothing forces you to: most
people want one or two.

`fetch-models.sh` adds up what is actually missing and refuses to start a
download that would not fit, so you find out before spending an hour on it:

```
$ ./fetch-models.sh 38-bf16
Space: need ~52 GiB, have 31 GiB free at /mnt/small/huggingface/hub

Not enough free space: 52 GiB required, 31 GiB available.
Free up space, set HF_HOME to a bigger filesystem, or fetch fewer
models — ./fetch-models.sh lists the per-model requirement.
```

Files already present cost nothing further, so re-running after an interrupted
download only asks for the remainder. Downloads resume rather than restart.

Two pairs of keys share a directory — `q8`/`bf16` and `38-q8`/`38-bf16` — so
fetching the second of a pair does not re-download anything shared.

## How much VRAM?

Roughly: **weights + KV cache + ~2–3 GB** of compute buffers, plus ~1 GB for
the vision projector on Qwen3.8.

The KV cache is the part you control, and on these models it is unusually
small. Qwen3.6-27B and Qwen3.8-27B are hybrids — 48 of their 64 layers are
Gated DeltaNet (linear attention, constant-size state, **no per-token KV**) and
only 16 are quadratic attention with 4 KV heads. So the cache is ~17 GB (3.6)
or ~16 GiB (3.8) at the full 262,144-token context, and it scales linearly:

| context | KV at f16 | KV at `--kv q8_0` |
|---|---|---|
| 262,144 | ~17 GB | ~9 GB |
| 131,072 | ~8.5 GB | ~4.5 GB |
| 65,536 | ~4.3 GB | ~2.2 GB |
| 32,768 | ~2.1 GB | ~1.1 GB |

So `q8` (28 GiB of weights) needs ~50 GB at its default 262k context, but only
~33 GB at 32k — and `nvfp4` (17 GiB) lands near ~22 GB at 32k. Shortening the
context is the cheapest lever; `--kv q8_0` is the next one and is
near-lossless.

```bash
./run.sh q8 --ctx 32768              # much smaller KV
./run.sh q8 --ctx 65536 --kv q8_0    # smaller still
```

If a model does not fit even then, use a smaller quant. The repos linked above
carry the full ladder (`Q4_K_M`, `IQ4_XS`, `Q5_K_M`, …) at roughly 4–20 GiB;
add one as a new entry in the [env.sh](env.sh) table — copy an existing block
and change `file`, `path`, `size`, `disk` and `vram`. llama.cpp will also spill
to system RAM rather than fail, at a large speed cost.

## Listing models

`./run.sh --list` (or `./fetch-models.sh` with no arguments) prints every key
with its download state (`dl` = weights on disk), download size, disk
requirement, expected VRAM, and the defaults it will launch with. `[saved]`
marks a `settings/<key>.conf` override, `[vision]` a model with its projector
downloaded.

## run.sh

```
./run.sh <model> [flags]      # the model key must be the first argument

--ctx N                 context length        (default 262144 = native max; positive integer)
--kv f16|bf16|q8_0      KV cache type         (default f16; refuses q4_0/q4_1/q5_0/q5_1/iq4_nl — corrupts code/structured output at long context)
--mtp N                 MTP draft depth 1-16 (useful range 1-6; default 2);
                        re-enables MTP after a --no-mtp default
--no-mtp                disable speculative decoding
--think                 enable thinking mode  (default)
--no-think              disable thinking mode entirely
--preserve-thinking     keep prior-turn thinking (default)
--no-preserve-thinking  drop prior-turn thinking from the chat template
--temp T                temperature override  (default 0.6 thinking / 0.7 not)
--effort L              reasoning_effort: low|medium|xhigh   (Qwen3.8 only; ignored with --no-think)
--no-vision             skip --mmproj on a vision model, serve text-only
--image-tokens N[:M]    tokens per image: floor N, optional ceiling M
        | auto          (default 2048 on the Qwen3.8 keys; auto = let
                        llama.cpp size images from the model)
--port P                listen port           (default 8081; 1-65535)
--ngl N                 layers offloaded to GPU              (default 99 = all)
--parallel N            server slots                    (default: llama-server)
--slot-save-path DIR    where slot KV state is saved    (default: llama-server)
--cache-reuse N         prompt-prefix cache reuse chunk (default: llama-server)
--lora PATH             load a LoRA adapter, repeatable
--save-defaults         persist this launch's flags as the model's defaults
--reset-defaults        delete the saved defaults and exit
```

### Serving several clients: `--parallel`

`--parallel N` gives llama-server N slots, so N requests are served
concurrently. The context is **split between them** — `--ctx 262144 --parallel
2` is 131,072 tokens per slot, not 262,144 — so raise `--ctx` if each client
needs the full window and you have the VRAM for it.

`--slot-ctx N` changes that split into a **shared pool**: `--ctx` becomes the
total every slot draws on, and N is the most one slot may hold
(`--kv-unified --kv-unified-per-slot N`). Eight slots on a 655k pool with a
131k cap lets a few long conversations and several short ones coexist, where an
even split would give each a fixed 82k. It also turns on llama-server's
`/metrics` endpoint. This is what the team entries use — see
[deploy.sh](#deploysh-a-shared-server-in-docker).

`--ubatch N` sets the micro-batch (`-ub`): how many prompt tokens one forward
pass processes. Unset leaves llama-server's 512. It only affects how fast a
prompt is read, not decode speed. It matters for Inkling 2 Mini, whose compute
buffer grows with `--ctx` × this value; see [Inkling 2 Mini](#inkling-2-mini).

`--api-key KEY` makes the server require that key; `--print` shows the exact
command a launch would run, without running it.

`--slot-save-path DIR` lets the server persist a slot's KV cache to disk (the
directory is created for you), and `--cache-reuse N` sets how much of a prompt
prefix it will reuse from cache via KV shifting. Both are llama-server features
passed straight through; unset means llama-server's own default, so nothing
changes unless you ask for it.

### LoRA adapters

`--lora PATH` is repeatable and implies `--lora-init-without-apply`: adapters
are loaded but start **inactive**, and a client attaches the ones it wants
per request through the server's API. Requests that ask for nothing run on
clean base weights, which is what you want when some of your traffic (tool
calls, structured output) must not be nudged by a style adapter.

### Port conflicts

If the port is held by a `llama-server` from the same build, `run.sh` stops it,
waits for it to unbind (up to 30s — a big model takes a while to release its
VRAM), and launches. If it is held by anything else, `run.sh` names the holder
and refuses, rather than letting llama-server die on a raw bind error after it
has already started loading weights:

```
FAIL: port 8081 is already in use
      held by pid 4412 (node)
      Stop it, or serve elsewhere: ./run.sh q8 --port <other>
```

The pid is hidden when the holder belongs to another user; the refusal is the
same. `preflight.sh` reports the same information up front as a warning.

### Per-model defaults

Every model launches with one command — `./run.sh deckard` — because defaults
are layered, last one wins:

1. built-ins (262k ctx, f16 KV, MTP on at depth 2, thinking on)
2. the model's `args` field in the [env.sh](env.sh) table (e.g. `deckard`
   ships `--no-mtp --ctx 131072`)
3. `settings/<key>.conf` — written by `--save-defaults`, **replaces** the
   table args entirely when present
4. CLI flags

`--save-defaults` snapshots the *effective* settings (not just the flags you
typed), so a table default like `--no-mtp` survives a `--ctx`-only save:

```bash
./run.sh deckard --ctx 65536 --save-defaults   # settings/deckard.conf: --no-mtp --ctx 65536
./run.sh deckard                               # relaunches with exactly that
./run.sh deckard --reset-defaults              # back to the table args
```

`EXTRA_ARGS="..."` is appended raw to the llama-server argv, after everything
else (llama-server is last-flag-wins, so it overrides the composed flags).
Use it for YaRN or sampler experiments. Values containing spaces are not
supported (the string is word-split).

Baked-in sampling defaults follow the
[Unsloth Qwen3.6 recommendations](https://unsloth.ai/docs/models/qwen3.6) for
**coding in thinking mode**: `temp 0.6, top-p 0.95, top-k 20, min-p 0.0,
presence-penalty 0.0, repeat-penalty 1.0`. With `--no-think` the script
switches to the non-thinking recommendation (`temp 0.7, top-p 0.8,
presence-penalty 1.5`). Clients can still override any of these per-request.

[Qwen3.8's recommendations](https://unsloth.ai/docs/models/qwen3.8) match on
every value except temperature — **1.0** in thinking mode — so the thinking
temperature lives in the table's `temp` field per model rather than in `args`.
`--no-think` uses 0.7 for every model (all generations agree there), and
`--temp` overrides whichever per-mode default applies.

**Preserve thinking** (on by default) keeps prior-turn reasoning in the
context — Qwen3.6 was trained for this and it improves multi-turn coding. Turn
it off with `--no-preserve-thinking`.

Under the hood this is llama-server's `--reasoning on|off` and
`--reasoning-preserve` / `--no-reasoning-preserve`, not raw template kwargs:
setting `enable_thinking` through `--chat-template-kwargs` is deprecated, and
`--reasoning-preserve` sets `preserve_thinking`, `clear_thinking` **and**
`truncate_history_thinking` in one go, so it also covers templates that spell
the idea differently. It is likewise the key llama-server checks before
warning that a template's preserve support is going unused.

**Reasoning effort** (Qwen3.8) tunes how long the model thinks:
`--effort low|medium|xhigh`. It has no dedicated llama-server flag, so it is
the one thing still passed as `--chat-template-kwargs` — they share the same
map server-side, so the two forms mix cleanly. Unset means the template's own
default (`xhigh`). Passing it to a Qwen3.6 model is harmless — that template
never reads the key.

### Vision

The Qwen3.8 and Gemma 4 entries declare an `mmproj` in the table, so `run.sh`
adds `--mmproj` automatically — resolved from the model's own HF cache entry,
so keys sharing a repo share the projector — and the OpenAI-compatible endpoint accepts `image_url`
content parts. `./run.sh --list` marks the state:
`[vision]` once the projector is on disk, `[vision: not dl]` before that.

A missing projector is a warning, not a failure — the server still starts,
text-only. `--no-vision` does the same deliberately.

Images reach the server three ways, all verified against `38-q8`: a
`data:image/png;base64,...` URI, a remote `https://` URL (llama-server
downloads it itself), and `file://` relative to `--media-path` if you pass that
through `EXTRA_ARGS`.

#### Image tokens

An image is expanded into tokens before the model sees it, and left alone
llama.cpp sizes that from the image's own resolution — roughly
**(width / 32) × (height / 32)**, which is patch size 16 times the projector's
spatial merge of 2. Measured on `38-q8`:

| image | native image tokens |
|---|---|
| 112×112 | 18 |
| 224×224 | 51 |
| 448×448 | 198 |
| 896×896 | 786 |
| 1344×756 | 1010 |

That is a problem at the small end, because llama.cpp warns at load:

```
Qwen-VL models require at minimum 1024 image tokens to function correctly
on grounding tasks
if you encounter problems with accuracy, try adding --image-min-tokens 1024
```

A 448×448 screenshot lands at 198 — five times under the floor Qwen-VL wants
for grounding work (bounding boxes, "point at the X"). So the Qwen3.8 entries
carry `imgtok=2048` in the table, and `run.sh` passes `--image-min-tokens 2048`
whenever a projector is loaded. Every image is padded up to at least 2048
tokens; anything already larger is untouched.

**It is not free.** The floor is a prefill cost — that same 448×448 image
measures **2,118** tokens with the floor on, against 198 without it, so it costs
about eleven times the prefill work and eleven times the context. (It overshoots
2048 because the image is rescaled up to a whole patch grid, not to the number
exactly.) Eight images at the floor is ~17k of your context window. Plain
description and OCR were fine at the native sizing; the floor buys grounding
accuracy.

Override per launch, or turn it off entirely:

```bash
./run.sh 38-q8 --image-tokens 1024        # floor only
./run.sh 38-q8 --image-tokens 1024:4096   # floor and ceiling — caps 4K screenshots
./run.sh 38-q8 --image-tokens auto        # neither flag; llama.cpp sizes from the model
./run.sh 38-q8 --image-tokens 4096 --save-defaults
```

A ceiling matters for large inputs: an unclamped 4K screenshot (3840×2160)
costs ~8,100 tokens on its own. The floor and ceiling map to llama-server's
`--image-min-tokens` and `--image-max-tokens`; `--mtmd-batch-max-tokens` is not
wrapped, so reach it through `EXTRA_ARGS`.

Because `imgtok` is its own table field rather than part of `args`, a
`settings/<key>.conf` written by `--save-defaults` cannot silently drop it —
saving an unrelated `--ctx` change leaves the model's floor intact.

**MTP** uses the model's built-in draft head (`--spec-type draft-mtp`),
giving ~1.4–2.2x generation speedup at identical output quality. The optimal
`--mtp` depth is hardware-dependent — try 1–6 and watch tokens/sec.

⚠ **MTP on a model without the head is a hard failure**: llama-server aborts
at load with *"context type MTP requested but model doesn't contain MTP
layers"* — there is no graceful fallback. That is why `hauhau` and `deckard`
ship `--no-mtp` in their table args. To check a GGUF for the head:

```bash
# from your llama.cpp checkout
python3 gguf-py/gguf/scripts/gguf_dump.py --no-tensors <model.gguf> | grep -i nextn
```

`nextn_predict_layers ≥ 1` means the head exists — drop `--no-mtp` from the
model's `args` in env.sh (or just `./run.sh <key> --mtp 2 --save-defaults`).

## run-sglang.sh (SGLang in Docker)

`run.sh` serves GGUF through llama.cpp. `run-sglang.sh` is the other backend:
the **NVFP4 W4A4** safetensors checkpoint through lmsys' prebuilt SGLang image,
which is the only way to get the native FP4 path plus the in-checkpoint MTP
head, the `qwen3_coder` tool-call parser and an Anthropic-compatible
`/v1/messages` endpoint in one server.

Nothing is installed on the host — the image ships its own SGLang build:

```bash
docker pull lmsysorg/sglang:qwen4
./run-sglang.sh                    # the verified defaults
./run-sglang.sh --print            # show the docker argv, launch nothing
./run-sglang.sh --effort low       # shallower thinking, server-wide
./run-sglang.sh --concurrency 8    # pin --max-running-requests
```

Flags: `--quant nvfp4|fp8|bf16`, `--effort low|medium|xhigh`, `--no-preserve-thinking`,
`--ctx N`, `--concurrency N`, `--avg-len N`, `--mamba-ratio R`, `--radix`,
`--ssm-dtype`, `--kv-dtype`, `--mem-fraction F`, `--prefill-chunk N`,
`--attention-backend B`, `--spec eagle|none`, `--no-replayssm`, `--mm-transport`,
`--served-name`, `--api-key`, `--port`, `--name`, `--print`, `--save-defaults`,
`--reset-defaults`. See `./run-sglang.sh --help`.

The defaults reproduce the lmsys cookbook's **verified** RTX PRO 6000 /
NVFP4 / EAGLE / low-latency / float32-state cell verbatim:

| default | value | why |
|---|---|---|
| checkpoint | `RadixArk/Qwen3.8-27B-NVFP4` | W4A4 + FP8 projections, ~16.5 GB of weights |
| KV cache | `fp8_e4m3` | the checkpoint declares `kv_cache_quant_algo: FP8` |
| attention | `flashinfer` | `trtllm_mha` is SM100-only — it will not run on Blackwell SM120 |
| prefill chunk | `2048` | decode stalls behind each prefill chunk on hybrid GDN; 8192 stalls it ~600 ms at a time |
| mem fraction | `0.85` | |
| spec decoding | `EAGLE` 3 / 1 / 4 + `--enable-linear-replayssm-spec` | the in-checkpoint MTP head; ReplaySSM moves the verify intermediates onto a fixed ring |
| radix strategy | `extra_buffer` | 5 GDN state slots per running request |
| GDN state dtype | `float32` | the checkpoint's declared precision, 153.9 MB per slot |
| parsers | `qwen3` + `qwen3_coder` | without them a harness gets tool calls as raw text |
| mm transport | `cpu` | the one deviation from the panel — see [WSL2](#wsl2-cuda-ipc) below |
| mamba ratio | `0.29` | see below |

Weights come from the HuggingFace repo id through the bound `$HF_CACHE` — the
same cache `./fetch-models.sh` fills — so the container pulls anything missing
on first launch. **`./fetch-models.sh 38-nvfp4` is not a prerequisite**, only a
way to pre-pull.

### WSL2: CUDA IPC

**If you are on WSL2, this is the one thing you must not leave on the default.**
`run-sglang.sh` already handles it; this is why.

Left unset, `--mm-feature-transport` auto-resolves to `cuda_ipc` on any
single-node CUDA box. Image and video features are then handed from the
multimodal processor to the scheduler through a CUDA IPC handle — and **CUDA IPC
does not work under WSL2's GPU paravirtualization.** Qwen3.8 is a
vision-language model, so SGLang's own startup warmup sends an image, and the
server dies seconds after reporting that it started:

```
[...] Failed to deserialize from cached pooled CUDA IPC handle (CUDA error: invalid resource handle
[...] torch.AcceleratorError: CUDA error: invalid resource handle
[...] SIGQUIT received. signum=None, frame=None. It usually means one child failed.
```

It is not an SGLang bug. A bare twenty-line PyTorch script that passes one CUDA
tensor between two processes fails on the same host with the identical error.

The fix is one flag, which the script passes by default:

```
--mm-feature-transport cpu
```

Features cross through CPU memory instead. Slightly more latency on image
requests, no effect on text, and it frees the 1 GiB the IPC pool would have
reserved on the GPU. On a native-Linux host you can take the faster path back
with `./run-sglang.sh --mm-transport cuda_ipc`.

`--dist-init-addr` looks like it should help — `determine_tensor_transport_mode()`
returns CPU transport for multi-node — but that value feeds a different code
path. `use_cuda_ipc` reads `server_args.mm_feature_transport`, so only this flag
changes the behaviour. Tested: setting `--dist-init-addr` alone still crashes.

### Thinking depth

Qwen3.8 always reasons; the depth is `reasoning_effort`, one of `low`,
`medium`, `xhigh` (the template's own default). SGLang has no dedicated flag
for it — the server-wide default is a chat-template kwarg:

```bash
./run-sglang.sh --effort low
#  -> --default-chat-template-kwargs '{"reasoning_effort":"low"}'
```

That applies to every request **that does not carry its own**
`chat_template_kwargs` or `reasoning_effort`; a client that sends one still
wins. Per request:

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"RadixArk/Qwen3.8-27B-NVFP4",
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"Reverse a linked list in Rust."}]}'
```

`--no-preserve-thinking` rides in the same map and drops prior-turn reasoning
from the template. The mechanism mirrors `run.sh --effort` on the llama.cpp
side, which passes the same key through `--chat-template-kwargs`.

### --mamba-full-memory-ratio

This is the one sizing flag that matters on hybrid GDN. Post-weight memory
splits into a worst-case-reserved **GDN state pool** (which sets the
concurrency ceiling) and a paged **attention KV pool**, divided by this ratio.
SGLang's own default (0.9) over-provisions KV and silently clamps concurrency.

```
ratio = (S + D) × state_bytes / (L × kv_bytes_per_token)
```

- `S` — state slots per running request: `extra_buffer` 5, `extra_buffer_lazy` 4,
  `no_buffer` 3, radix cache off 1.
- `D` — speculative verify intermediates: **0** with spec off *and* 0 with
  `--enable-linear-replayssm-spec`; otherwise `--speculative-num-draft-tokens`.
- `state_bytes / kv_bytes_per_token` — the state slot priced in KV tokens:
  **4698** at fp32 state over fp8 KV, **2394** at bf16 state.
- `L` — average total request length in tokens, input **+** output.

The built-in `0.29` is the cookbook panel's own pin, which at the defaults
(`S=5`, `D=0`) corresponds to `L` ≈ 81k. If your workload is shorter, let the
script recompute it for the flags actually in effect:

```bash
./run-sglang.sh --avg-len 32768                             # -> 0.72
./run-sglang.sh --avg-len 32768 --radix extra_buffer_lazy   # S=4 -> 0.57
./run-sglang.sh --mamba-ratio 1.5                           # or set it directly
```

Every launch prints the ratio it used and the average request length that
implies. After boot, check the `max_running_requests` line in the server log —
it should not be capped below your target concurrency.

### Concurrency

With speculative decoding on, SGLang pins `--max-running-requests` to **48**
whenever you leave it unset. The script warns and does not guess; pass
`--concurrency N` sized for what you actually run.

### Pointing a harness at it

The OpenAI endpoint is `http://localhost:30000/v1` and the `model` string must
equal `--model-path` (`RadixArk/Qwen3.8-27B-NVFP4`) unless you shorten it with
`--served-name`. SGLang also serves an Anthropic-compatible `/v1/messages` at
`http://localhost:30000`, which is what Claude Code wants:

```bash
export ANTHROPIC_BASE_URL=http://localhost:30000   # no /v1 suffix
export ANTHROPIC_AUTH_TOKEN=placeholder
```

`--api-key` is unset by default, so the server accepts unauthenticated
requests — set one if the port is reachable beyond localhost. Full OpenCode /
Pi / Claude Code / Hermes wiring is in the
[lmsys cookbook page](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-27B#3-agent-harnesses).

### One image for both scripts

Both scripts run `lmsysorg/sglang:qwen4` (`$SGLANG_IMAGE`). The Qwen3.8 cookbook
cell was verified on `lmsysorg/sglang:qwen38-27b`. That image shares only
12 GB of layers with `qwen4`, so keeping both costs ~47 GB of disk. The newer
image (SGLang 0.5.24.dev1) runs Qwen3.8 the same way.

Measured with `./run-sglang.sh --concurrency 8` on each image:

| | `qwen38-27b` | `qwen4` |
|---|---|---|
| smoke (chat, tool call, 8 streams, image) | pass | pass |
| KV pool | 1,355,934 tokens | 1,353,739 tokens |
| 1 stream, effort `xhigh` | 88 tok/s | 93 tok/s |
| 1 stream, effort `low` | 125–128 tok/s | 118–128 tok/s |
| 8 streams, aggregate | 539–543 tok/s | 574–613 tok/s |
| boot (no kernel cache) | 4.2 min | 7.0 min |

To go back to the verified image:
`SGLANG_IMAGE=lmsysorg/sglang:qwen38-27b ./run-sglang.sh`.

## run-sglang-qwen4.sh: Qwen4-35B-A3B, up to 1M context

The Qwen4 sibling of `run-sglang.sh`, built the same way: lmsys' prebuilt
image, weights read from `$HF_CACHE` by repo id, one named container the script
owns and replaces. It has its own script because almost none of the Qwen3.8
knobs carry over: Qwen4 has a different speculative algorithm, different
effort names, no ReplaySSM, and no cookbook mamba ratio.

```bash
docker pull lmsysorg/sglang:qwen4
./run-sglang-qwen4.sh                   # the verified cell at 500k context, 8 streams
./run-sglang-qwen4.sh --ctx 1M          # the native 1,048,576-token window
./run-sglang-qwen4.sh --print           # show the docker argv, launch nothing
./run-sglang-qwen4.sh --effort off      # no thinking, server-wide
./run-sglang-qwen4.sh --concurrency 16  # more parallel requests
```

`--ctx` takes a token count, `Nk` (×1000, so `500k` is 500,000), or `1M` /
`native`. `1M` is an alias for the checkpoint's native window, 1,048,576, not
1,000,000. Anything past the native window is refused, since the checkpoint
has no rope scaling.

Flags: `--effort xhigh|high|low|off`, `--no-preserve-thinking`,
`--ctx N|Nk|1M|native`, `--concurrency N|auto`, `--mamba-ratio R`, `--ssm-dtype`, `--kv-dtype`,
`--mem-fraction F`, `--prefill-chunk N`, `--spec nextn|none`, `--ple-offload`,
`--mm-transport`, `--served-name`, `--api-key`, `--port`, `--name`, `--print`,
`--save-defaults`, `--reset-defaults`. See `./run-sglang-qwen4.sh --help`.

Both SGLang scripts publish port 30000 by default, and the GPU holds only one
of them at a time. Stop one before you start the other.

The defaults reproduce the
[cookbook's](https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)
**verified** RTX PRO 6000 / NVFP4 / MTP cell flag for flag, in the same order,
with the deviations marked:

| default | value | why |
|---|---|---|
| checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` | NVFP4 routed experts; attention, shared experts, vision and MTP are BF16; the n-gram PLE table is FP8 |
| PLE table | on the GPU (`--no-ple-offload-embedding`) | `--ple-offload` moves it to host RAM. That saves ~19 GiB of VRAM and costs ~2% throughput, per the cookbook |
| QSA indexer cache | `fp8_e4m3` | |
| GDN backends | `flashinfer` prefill + decode | |
| GDN state dtype | `bfloat16` | the cookbook's pin. The checkpoint declares float32 (`--ssm-dtype float32`) |
| mem fraction | `0.85` | |
| prefill chunk | `8192` | |
| spec decoding | `NEXTN` 3 / 1 / 4 | the in-checkpoint MTP head |
| parsers | `auto` + `auto` | both resolve to `qwen4` |
| context | `500000` | **Deviation:** the panel leaves it unset, which means the native 1,048,576. `--ctx 1M` restores that |
| concurrency | `8` | **Deviation:** the panel leaves it unset, and SGLang then pins 48 with speculative decoding on. `--concurrency auto` restores that |
| mm transport | `cpu` | **Deviation:** Qwen4 is vision-language, so this is the same [WSL2 fix](#wsl2-cuda-ipc) as Qwen3.8 |
| allocator | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | **Deviation:** without it 1M context does not work under WSL2. See below |
| kernel cache | `$SGLANG_KERNEL_CACHE` bound to `/root/.cache/sglang` | not a server flag. It keeps JIT kernels and FlashInfer autotune results across `--rm` launches |

The panel lists NVFP4 as a source-build recipe only and greys out its Docker
toggle. The script runs NVFP4 from `lmsysorg/sglang:qwen4` anyway. lmsys pushed
that image 16 minutes after the single commit of the Qwen4 support PR
([sgl-project/sglang#55182](https://github.com/sgl-project/sglang/pull/55182)).

### 1M context under WSL2

The KV cache is FP4 by default, so the pool is not the limit:

| setting | KV pool |
|---|---|
| `--ctx 1M`, 48 streams | 2.87M tokens |
| the 500k / 8-stream defaults | 3.67M tokens |

Prefill workspace is the limit.

The QSA indexer scores each prefill chunk into an fp32 `[chunk, prefix/4]`
buffer, so the buffer is larger on every chunk. PyTorch's caching allocator
keeps each outgrown block. On native Linux, a near-OOM makes it release that
cache and retry. Under WSL2 the driver first spills VRAM into system RAM, so
the allocator never sees an OOM. VRAM sits at ~96.5 of 97.9 GB and prefill
falls from ~20k to ~40 tokens/s.

Measured without the fix:

| setting | prefill collapses at |
|---|---|
| `--mem-fraction 0.85` | ~300k tokens |
| `--prefill-chunk 2048` | ~200k tokens |
| `--mem-fraction 0.70` | ~450k tokens |

`expandable_segments:True` fixes it, because outgrown blocks can be reused.
With the fix, a 1,040,120-token prompt prefills in 63 s at 91 GB peak, and a
needle placed two thirds of the way in comes back correct. The script passes
the variable by default.

First boot takes ~14 minutes, ~8 of them FlashInfer autotune. Later boots take
~5.5 minutes, because the results persist in `$SGLANG_KERNEL_CACHE`
(`~/.cache/sglang-docker`). The preflight says when that cache is empty.

### Throughput

Measured on the RTX PRO 6000 (NEXTN 3/1/4) with `--ctx 1M --concurrency auto`,
which lets up to 48 requests run at once. The prompt was a 44-token coding
request with 2048 output tokens (1024 when concurrent).

At the 500k / 8-stream defaults, 8 streams ran at ~125–140 tok/s each, ~930
tok/s aggregate. A 485k-token prompt took 25 s to the first token, then
decoded at ~208 tok/s.

| load | per-stream decode | aggregate |
|---|---|---|
| 1 stream, effort `high` | ~200 tok/s | — |
| 1 stream, effort `off` | ~255 tok/s | — |
| 4 streams | ~162 tok/s | 576 tok/s |
| 8 streams | ~135 tok/s | 1,013 tok/s |
| 16 streams | ~96 tok/s | 1,355 tok/s |
| 32 streams | ~76 tok/s | 2,278 tok/s |
| 48 streams (SGLang's cap with spec on) | ~55 tok/s | 2,462 tok/s |

Long prompts, one stream, effort `off`:

| prompt | time to first token (cold) | decode |
|---|---|---|
| 126k tokens | 5.5 s (~23k tok/s prefill) | ~220–250 tok/s |
| 500k tokens | 25 s (~20k tok/s) | ~220 tok/s |
| 1.04M tokens | 60 s (~17k tok/s) | ~110–175 tok/s |

The 126k prompt hit the prefix cache on a repeat (0.13 s to first token). The
500k and 1M repeats did not: they took the full cold time again.

### Thinking depth

Thinking is on by default at `reasoning_effort` `high`. The template accepts
`xhigh`, `high`, `low` and `off`, and raises on anything else. `--effort` sets
the server-wide default through `--default-chat-template-kwargs`, as on
Qwen3.8. A request that sends its own `reasoning_effort` still wins. The API
also takes aliases per request (`max`, `medium`, `minimal`, `none`), but the
template kwarg does not, so the script rejects them and names the canonical
value.

Sampling comes from the checkpoint's `generation_config.json`: temperature 1.0,
top-p 0.95, top-k 20. For non-thinking requests, Qwen recommends temperature
0.7, top-p 0.80 and presence penalty 1.5. Send those per request.

### Pointing a harness at it

This works as described for [`run-sglang.sh`](#pointing-a-harness-at-it). The
`model` string is `RadixArk/Qwen4-35B-A3B-NVFP4` unless you set
`--served-name`.

## deploy.sh (a shared server in Docker)

Everything above is one person on one workstation. `deploy.sh` is for the other
case: a box that serves a team. One command checks the machine, pulls the
official llama.cpp image, downloads the weights, starts the server in the
background behind an API key, and waits until it answers.

```bash
git clone <this repo> && cd <this repo>
./deploy.sh flint-q4        # ~25 GB download the first time
./deploy.sh smoke           # 8 parallel requests + a tool call
```

```
Serving flint-q4 — healthy after 94s
  endpoint:  http://localhost:8081/v1   (OpenAI-compatible)
  model id:  flint
  API key:   in /path/to/settings/api-key   (./deploy.sh --print-key)
```

| command | what it does |
|---|---|
| `./deploy.sh <key> [flags]` | deploy; any [`run.sh`](#runsh) flag passes through (`--ctx`, `--parallel`, `--port`, …) |
| `./deploy.sh status` | container state, model, endpoint, `/health` |
| `./deploy.sh smoke [N]` | one chat, one tool call, N parallel streams (default 8) with tokens/s each |
| `./deploy.sh logs` | follow the server log |
| `./deploy.sh stop` | remove the container |
| `./deploy.sh --print-key` | print the API key — the running server's, if one is up |

Flags of its own: `--update` pulls a newer image, `--no-auth` serves without a
key, `--timeout S` changes how long it waits for the server (default 1200).

It is `run.sh --docker --detach` with the steps around it, so the model flags
are the same ones documented above; `./run.sh flint-q4 --docker --detach
--print` shows the `docker run` it will issue (deploy adds only the API key,
passed as an environment variable).

### What the box needs

Nothing is compiled or installed by the script, and it never uses `sudo`. It
checks for each of these and stops with what to install:

- an NVIDIA driver (`nvidia-smi` works). The image is the CUDA 12 build, which
  should run on R525 and newer drivers; the script prints the driver version
  it finds
- Docker, usable by your user without `sudo`
- [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
  so containers can see the GPU
- `curl`, and Python 3 with the `venv` module (for the `hf` download CLI and
  the smoke test)
- disk for the weights, plus about 7 GB for the image

System RAM matters less than it looks. The weights are memory-mapped and
copied to the GPU, so a 24 GiB file loads on a machine with less RAM than that;
what the server itself holds is small (0.3 GiB idle, about 5 GiB after several
hundred thousand tokens of prompts, bounded by llama-server's 8 GiB prompt
cache — lower it with `EXTRA_ARGS="--cache-ram 4096"` if you need to). Do not
add `--no-mmap` or `--mlock` on a box with less RAM than the model file.

### One model, several people

A GPU holds one model at a time. The container is always named `llm-serve`
(`DEPLOY_CONTAINER`), so deploying again — the same model or another —
replaces whatever is running, and says what it replaced. Port and URL stay the
same, so clients do not have to change. It restarts with the Docker daemon, so
it comes back after a reboot.

The entries meant for this start with settings a single-user entry would not
want. For `flint-q4`:

| setting | value | why |
|---|---|---|
| `--parallel 8` | 8 slots | eight requests decode at once |
| `--ctx 655360` | the KV pool | one pool every slot draws on, not 655k each |
| `--slot-ctx 131072` | per-request cap | no single conversation can take more than this |
| `--no-mtp` | | Flint has no MTP head |

The pool is the number to understand. It is shared, so the limit is on the
total held across all eight slots, not on each: eight people at 80k tokens fit,
and so do two at 131k with six at 60k. When the pool is full the server evicts
the cached prompt of an idle slot to make room; that person's next request
re-reads its prompt instead of resuming from cache, and nobody gets an error.
A single request over the cap gets a clean `400` naming the limit.

**Set each agent's context limit to 131,072 or less** (most harnesses call it
the context window or max input tokens). An agent that believes it has 262k
will be refused once it passes the cap.

Change the shape per deploy — fewer, longer conversations, for example:

```bash
./deploy.sh flint-q4 --parallel 4 --slot-ctx 163840    # same 655k pool, 4 slots
./deploy.sh flint-q4 --ctx 393216                      # smaller pool, ~7 GiB less VRAM
```

Flint's KV costs 28 KiB per token at f16, so the pool is 17.5 GiB of the
43 GB total; shrink `--ctx` if the card is short.

### What to expect

Measured on an RTX PRO 6000 Blackwell with the container (llama.cpp b12429).
**Not measured on an A40**, which is what these defaults are sized for: memory
use should match closely, speed will be lower.

| | `flint-q4` | `flint-nvfp4` |
|---|---|---|
| VRAM, 8 slots + full pool | 43,100 MiB | 40,650 MiB |
| cold start (weights not in page cache) | 94 s | 85 s |
| 8 streams at once | 44 tok/s each, 353 tok/s together | 43 tok/s each, 345 tok/s together |
| 8 prompts of 88k tokens at once (706k, over the pool) | all succeeded, 216 s, ~3,300 tok/s prompt processing together | not run |
| one 124k-token prompt | 31 s | not run |

`flint-nvfp4` ran here on the card's native FP4 path. That says nothing about
cards without one (anything before Blackwell): it may be slower there, or not
load. `flint-q4` is the entry to start with on such a card.

Flint decides for itself, turn by turn, whether to reason, so `--no-think` and
`--effort` do not apply to it and `run.sh` says so. Reasoning comes back in
`reasoning_content`; send it back with the conversation history, as the model
card asks. Tool calls work through the standard OpenAI `tools` field.

### Inkling 2 Mini

```bash
./deploy.sh inkling-q4      # ~18 GB download the first time; model id inkling-2-mini
./deploy.sh inkling-q8      # the lossless quant instead, ~23 GB
```

Thinking Machines' 26B looped MoE: 24 layers of weights, of which the middle 12
run three times per token, text and image in. It is served here by llama.cpp
because that is the only engine that runs it on an A40. The
[SGLang cookbook recipe](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini)
and vLLM's both need Hopper or Blackwell: on Ampere SGLang stops at load with
`NVFP4 expert computation requires an SM100, SM103 or SM107 GPU`.

The entries use the `Mainline_Support/` files of Unsloth's repo, the layout
mainline llama.cpp reads. They are named `*.gguf_file` upstream; llama-server
loads them as they are. **The image must be llama.cpp b12611 or newer.** An
older build does not refuse the model, it answers with garbage, so `deploy.sh`
checks the build and pulls once if the image on the box is older (one left by
a Flint deploy may be).

**Memory works differently from Flint.** Measured:

```
VRAM (MiB) ≈ 19,300 + pool × (31.7 KB + 200 B × ubatch)      inkling-q4
             24,300 + …                                       inkling-q8
```

Only 8 of the 48 layer visits keep KV for the whole sequence, 31 KiB per token;
the other 40 use a 1,024-token window. The larger term is llama.cpp's compute
buffer, which grows with pool × micro-batch. At llama-server's default
micro-batch of 512 it costs three times what the KV does, and Flint's 655k pool
would need 100 GB. The entries therefore set `--ubatch 64`:

| setting | `inkling-q4` | `inkling-q8` | why |
|---|---|---|---|
| `--parallel 8` | 8 slots | 8 slots | eight requests decode at once |
| `--ctx` | 524,288 | 393,216 | the shared pool: 65k or 49k per slot if all eight are full |
| `--slot-ctx 131072` | | | the most one conversation may hold |
| `--ubatch 64` | | | keeps the compute buffer at 13 KB per pool token |

Trading the other way is one flag: `--ubatch 128 --ctx 393216` on `inkling-q4`
reads a long prompt about 9% faster and holds a quarter less.

**What to expect.** Measured on an RTX PRO 6000 Blackwell (llama.cpp b12774),
**not on an A40**. Memory should match closely. Speed will be lower, by about
half going by Unsloth's own benchmark of mainline llama.cpp (a different test
from the table below: 1,024 generated tokens, no server): 45 tokens/s on an
A100 against 81 on this card.

| | `inkling-q4` | `inkling-q8` |
|---|---|---|
| VRAM, 8 slots + full pool | 41,811 MiB | 40,257 MiB |
| cold start | 31 s (weights in page cache) | 86 s (not) |
| one stream | 57 tok/s | 61 tok/s |
| 8 streams at once | 17 tok/s each, 135 tok/s together | 18 tok/s each, 143 tok/s together |
| one 20k-token prompt | 31 s (644 tok/s) | not run |
| four 20k-token prompts at once | 185 s (432 tok/s together) | not run |
| one 125k-token prompt | 348 s (359 tok/s) | not run |

Two things to plan around. Decode barely batches: eight streams together get
2.4 times one stream's throughput (135 tok/s, where Flint's eight total 353).
And reading a
prompt is slow and gets slower with length, so a cold 125k-token conversation
waits almost six minutes here before its first token. Prompt caching hides this
for an agent that keeps appending to the same conversation; a cache eviction or
a fresh long prompt pays it in full. Decode speed did not move with the pool
size or the micro-batch; prompt speed moves only with the micro-batch, as
above. Unsloth's llama.cpp fork claims about 1.5× mainline decode
speed for this model; it is not what these entries run.

`docker stats` shows the q8 container at ~21 GiB right after a cold start. That
is the file's page cache, which the kernel reclaims; the process itself holds
about 2 GiB.

**Reasoning.** The model always reasons, at an effort level, and has no off
switch: `--think` and `--no-think` are refused. `--effort
none|minimal|low|medium|high|xhigh|max` sets the server-wide default (unset is
the template's own, `high`); `none` lowers reasoning but does not remove it. A
request that sends its own `reasoning_effort` overrides the default, and an
unknown value there is a `500` from the template. Reasoning comes back in
`reasoning_content`; send it back with the history. Thinking Machines'
model card warns that the model can loop in its reasoning, especially while
debugging: cap output tokens and agent turns in the harness.

**Vision** is on by default (a 0.6 GB projector); `--no-vision` drops it.
Sampling is the model card's: temperature 1.0 and no truncation.

### The API key

A shared server listens on every interface, so `deploy.sh` does not start one
without a key unless you pass `--no-auth`. The key is, in order: `$API_KEY`;
the contents of `settings/api-key`; or a new random key written to that file
(mode 600, and `settings/` is gitignored). It reaches the container as an
environment variable, not on a command line. Clients send it as the usual
bearer token:

```bash
curl -s http://<host>:8081/v1/chat/completions \
  -H "Authorization: Bearer $(./deploy.sh --print-key)" \
  -H 'Content-Type: application/json' \
  -d '{"model":"flint","messages":[{"role":"user","content":"hello"}]}'
```

It is one shared key, not one per person. `HOST=127.0.0.1 ./deploy.sh <key>`
publishes the port on localhost only, for use behind a reverse proxy or an SSH
tunnel.

### When it does not come up

`deploy.sh` stops waiting as soon as the server exits, prints the last lines of
its log, and stops the container so it does not reload in a loop.

- **Out of memory while loading** (`cudaMalloc failed: out of memory`): the pool
  does not fit next to the weights. Deploy with a smaller `--ctx`; every 100k
  tokens is about 2.7 GiB.
- **`no CUDA device is visible inside a container`**: nvidia-container-toolkit
  is missing, or the driver is too old for the image.
- **Image too old for the model**: Flint needs llama.cpp ≥ b11803, Inkling 2
  Mini ≥ b12611. `deploy.sh` pulls once by itself; `--update` forces it.
- **Port in use by something else**: `./deploy.sh <key> --port <other>`.

### Qwen3.8 for a team

Not built yet. A dense 27B model with eight people on it needs real request
batching, which is vLLM's strength rather than llama.cpp's; the design
(vLLM with a 4-bit W4A16 checkpoint, same `deploy.sh` command) is in
[docs/superpowers/specs/2026-11-16-48g-multiuser-deploy-design.md](docs/superpowers/specs/2026-11-16-48g-multiuser-deploy-design.md).

## KV cache & context

[How much VRAM?](#how-much-vram) covers the sizes; this is the behaviour.

The 40B `deckard` stack has ~1.5× the layers of a 27B, hence its 131k default;
the `hauhau` MoE differs again — check `nvidia-smi` on first launch. Qwen3.8
also holds ~150 MiB of constant DeltaNet recurrent state that does not grow
with context.

- **Default is f16 at the full 262k context.** If it fits, there is no reason
  to trade precision for memory; shorten `--ctx` first if it does not.
- `--kv q8_0` is near-lossless and roughly halves the cache — the right lever
  when you want long context and cannot afford f16.
- `q4_0` is refused by `run.sh`: 4-bit KV measurably degrades code and
  structured output at long context (bad diffs, malformed JSON), even when
  perplexity looks fine.
- Context beyond 262k (up to ~1M) is possible via YaRN
  (`--rope-scaling yarn`), at some quality cost — not wired into `run.sh`;
  add the flags via `EXTRA_ARGS` if you want to experiment.

## Building llama.cpp

You need a CUDA build of `llama-server`. Some quants also need a minimum build
number (the `minbuild` field in the model table — e.g. NVFP4 GGUFs need
**build ≥ b9775**); preflight enforces it per model and tells you to rebuild.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release -j "$(nproc)" --target llama-server llama-cli
build/bin/llama-server --version
```

`CMAKE_CUDA_ARCHITECTURES=native` targets the card you build on. Pin it if you
need to — `120` for Blackwell (sm_120), `89` for Ada, `86` for Ampere.

Then tell the scripts where it is, unless it already sits somewhere
[env.sh](env.sh) probes (`$LLAMA_MAINLINE/llama.cpp`, `~/llama.cpp`,
`~/src/llama.cpp`, or `$PATH`):

```bash
export LLAMA_SERVER=/path/to/llama.cpp/build/bin/llama-server
```

CUDA note: **do not build with CUDA 13.2** — it has a known gibberish-output
bug. 13.3 is fine and preferred for Blackwell. If you have several toolkits
installed, pin the one you want:

```bash
cmake -B build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120
```

## Files

- [env.sh](env.sh) — shared config + model table (override any var by exporting it)
- [fetch-models.sh](fetch-models.sh) — HuggingFace downloader (`./fetch-models.sh` for the menu)
- [run.sh](run.sh) — server launcher (llama.cpp / GGUF; `--docker` for the container instead of a host build)
- [deploy.sh](deploy.sh) — fetch + serve in a container in one command, for a shared box; `stop`, `status`, `logs`, `smoke`
- [smoke.py](smoke.py) — endpoint check: a chat, a tool call, N parallel streams with tokens/s (`./deploy.sh smoke`)
- [run-sglang.sh](run-sglang.sh) — SGLang launcher (Docker / NVFP4 safetensors)
- [run-sglang-qwen4.sh](run-sglang-qwen4.sh) — the same, for Qwen4-35B-A3B at 1M context
- [preflight.sh](preflight.sh) — binary-or-image/build/model/VRAM/port checks (auto-run by run.sh; `SKIP_PREFLIGHT=1` to skip)
- `settings/` — per-model saved launch defaults (one line of run.sh flags per `<key>.conf`, of run-sglang.sh flags per `<key>.sglang.conf`; written by `--save-defaults`), and `api-key`, the key `deploy.sh` generates. Gitignored
- [tests/run-tests.sh](tests/run-tests.sh) — what the scripts compose, checked without a GPU, Docker or weights

## Configuration

Every value in [env.sh](env.sh) is an override — export it before running, or
edit the default:

| variable | default | what it does |
|---|---|---|
| `HF_CACHE` | `$HF_HOME`, else `~/.cache/huggingface` | HF cache root: models download and load from its `hub/`; bound into the SGLang container |
| `HF_HUB_CACHE` | `$HF_CACHE/hub` | the hub directory itself, if you need it apart from `HF_CACHE` |
| `LLAMA_SERVER` | probed | path to the `llama-server` binary |
| `LLAMA_MAINLINE` | `~/devspace` | directory *containing* your `llama.cpp` checkout |
| `PORT` | `8081` | listen port (or `--port` per launch) |
| `HOST` | `0.0.0.0` | listen address; `127.0.0.1` to keep it local |
| `EXTRA_ARGS` | — | raw flags appended to the llama-server argv |
| `SETTINGS_DIR` | `<repo>/settings` | directory `run.sh` reads/writes `settings/<key>.conf` from |
| `SKIP_PREFLIGHT` | `0` | `1` skips the pre-launch checks |
| `SGLANG_IMAGE` | `lmsysorg/sglang:qwen4` | image both SGLang scripts run |
| `SGLANG_PORT` | `30000` | port *inside* the container (`--port` changes the published one) |
| `SGLANG_CONTAINER` | `qwen38-sglang` | container name `run-sglang.sh` owns and replaces |
| `SGLANG_QWEN4_CONTAINER` | `qwen4-sglang` | container name `run-sglang-qwen4.sh` owns and replaces |
| `SGLANG_KERNEL_CACHE` | `~/.cache/sglang-docker` | host directory for the container's JIT kernels and FlashInfer autotune results (`run-sglang-qwen4.sh`) |
| `HF_TOKEN` | — | passed into the SGLang container when set (gated repos) |
| `DOCKER_ARGS` | — | raw flags appended to the `docker run` argv |
| `LLAMA_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda` | image `run.sh --docker` and `deploy.sh` run |
| `DEPLOY_CONTAINER` | `llm-serve` | container name they own and replace |
| `LLAMA_DOCKER` | `0` | `1` makes `run.sh` use the container without `--docker` |
| `API_KEY` | — | key `deploy.sh` requires from clients, instead of `settings/api-key` |
| `HF_VENV` | `<repo>/.venv` | where `fetch-models.sh` installs the `hf` CLI when none is on `PATH` |

`HOST` defaults to `0.0.0.0`, so the server is reachable from your network and
llama.cpp sets permissive CORS with no API key. On an untrusted network, set
`HOST=127.0.0.1`, or pass `--api-key`. `deploy.sh` is the exception: it
requires a key unless told `--no-auth`.

## License

These scripts have no license file yet — add one before you rely on them.

The models are separate: every repo linked in the table above is currently
listed as **Apache-2.0** on HuggingFace, base models and community finetunes
alike. Licenses can change, so check the model card before you depend on one.
