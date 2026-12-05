#!/usr/bin/env bash
# run-sglang-qwen4.sh — launch Qwen4-35B-A3B under SGLang in Docker, defaulted
# to the lmsys cookbook's verified RTX PRO 6000 / NVFP4 / MTP cell, at a 500k
# window and 8 concurrent requests.
#
#   ./run-sglang-qwen4.sh                    # the verified cell, 500k, 8 streams
#   ./run-sglang-qwen4.sh --ctx 1M           # the native 1,048,576-token window
#   ./run-sglang-qwen4.sh --effort low       # shallower thinking, server-wide
#   ./run-sglang-qwen4.sh --effort off       # no thinking, server-wide
#   ./run-sglang-qwen4.sh --concurrency 16   # more parallel requests
#   ./run-sglang-qwen4.sh --print            # show the docker argv, launch nothing
#
# The Qwen4 sibling of ./run-sglang.sh (Qwen3.8-27B): same container strategy —
# the prebuilt lmsys image, weights read from $HF_CACHE by repo id, one named
# container this script owns and replaces. The two scripts default to the same
# host port, and one GPU holds one of them at a time.
#
# Flag precedence (last one wins): CLI flags > settings/<key>.sglang.conf
# (written by --save-defaults) > the built-in defaults below.
#
# Defaults, all overridable:
#   image lmsysorg/sglang:qwen4 · RadixArk NVFP4 checkpoint (NVFP4 routed
#   experts, everything else BF16, FP8 PLE table) · PLE table kept on the GPU ·
#   FP8 QSA indexer cache · FlashInfer GDN prefill/decode · bfloat16 GDN state ·
#   mem-fraction 0.85 · 8192-token prefill chunks · NEXTN/MTP 3/1/4 · auto
#   reasoning + tool parsers · --context-length 500000 ·
#   --max-running-requests 8 · CPU multimodal feature transport
#
# Deviations from the cookbook panel (the docker side also binds a persistent
# kernel/autotune cache, $SGLANG_KERNEL_CACHE, which cuts a ~14 min boot to ~5):
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#                              required for 1M context under WSL2; see the
#                              comment at the docker run argv below.
#   --context-length 500000    the panel leaves it unset (= the native
#                              1,048,576). --ctx 1M restores that.
#   --max-running-requests 8   the panel leaves it unset (= 48 with spec on).
#   --mm-feature-transport cpu Qwen4 is vision-language, so the startup warmup
#                              sends an image, and CUDA IPC does not work under
#                              WSL2. See run-sglang.sh and the README.
#
# The panel offers NVFP4 as a source-build (python) recipe only; the Docker
# toggle is greyed out for it. lmsysorg/sglang:qwen4 was pushed 16 minutes after
# the Qwen4 support PR's single commit (sgl-project/sglang#55182), and NVFP4 is
# served from that image here.
#
# EXTRA_ARGS="..." is appended raw to the `sglang serve` argv (last, so it wins)
# and DOCKER_ARGS="..." to the `docker run` argv. Both are word-split: values
# containing spaces are not supported.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

MODEL_KEY=qwen4-nvfp4       # the env.sh table entry this script serves
CONF="$SETTINGS_DIR/$MODEL_KEY.sglang.conf"
MODEL_PATH="$(model_info "$MODEL_KEY" repo)"
NATIVE_CTX=1048576
DEFAULT_CTX=500k            # --ctx syntax; see ctx_tokens
DEFAULT_CONCURRENCY=8

usage() {
  cat <<USAGE
usage: ./run-sglang-qwen4.sh [flags]

Serves Qwen4-35B-A3B NVFP4 with SGLang in Docker ($SGLANG_IMAGE).

flags:
  --effort xhigh|high|low|off
                          reasoning_effort applied to every request that does
                          not set its own (default: unset, so the template's
                          own high stands). Sent as
                          --default-chat-template-kwargs
  --no-preserve-thinking  drop prior-turn reasoning from the template
                          (default: the template's own preserve_thinking, on)
  --ctx N|Nk|1M|native    --context-length (default $DEFAULT_CTX = 500,000).
                          k is x1000. 1M and native both mean the checkpoint's
                          native window, $NATIVE_CTX — not 1,000,000. Must
                          not exceed it
  --concurrency N|auto    --max-running-requests (default $DEFAULT_CONCURRENCY).
                          auto leaves it unset, and SGLang pins 48 with
                          speculative decoding on
  --mamba-ratio R         --mamba-full-memory-ratio (default: unset, SGLang's
                          own split between GDN state and KV)
  --ssm-dtype bfloat16|float32
                          --mamba-ssm-dtype (default bfloat16, the cookbook's
                          pin; the checkpoint declares float32)
  --kv-dtype auto|fp8_e4m3|bfloat16
                          --kv-cache-dtype (default: unset, SGLang's choice)
  --mem-fraction F        --mem-fraction-static (default 0.85)
  --prefill-chunk N       --chunked-prefill-size (default 8192)
  --spec nextn|none       speculative decoding (default nextn = the
                          in-checkpoint MTP head at 3 steps / topk 1 / 4 draft
                          tokens)
  --ple-offload           move the FP8 PLE embedding table to host RAM
                          (--ple-offload-embedding; ~19 GiB less VRAM, ~2%
                          slower). Default keeps it on the GPU
  --mm-transport cpu|cuda_ipc
                          how image/video features cross from the processor
                          process to the scheduler (default cpu — CUDA IPC
                          does not work under WSL2)
  --served-name NAME      --served-model-name, the id harnesses must send
                          (default: unset, so the id is the full repo path)
  --api-key KEY           --api-key (default: unset, unauthenticated)
  --port P                host port to publish (default $SGLANG_PORT)
  --name NAME             container name (default $SGLANG_QWEN4_CONTAINER)
  --print                 print the docker argv and exit without launching
  --save-defaults         persist the effective flags to
                          settings/$MODEL_KEY.sglang.conf (used automatically
                          next time)
  --reset-defaults        delete settings/$MODEL_KEY.sglang.conf and exit

env:
  HF_TOKEN                passed into the container when set (gated repos)
  HF_CACHE                host HuggingFace cache to bind (default $HF_CACHE)
  SGLANG_KERNEL_CACHE     host dir for JIT kernels + FlashInfer autotune
                          results (default $SGLANG_KERNEL_CACHE)
  SGLANG_IMAGE            image to run (default lmsysorg/sglang:qwen4, shared
                          with ./run-sglang.sh)
  SKIP_PREFLIGHT=1        skip the docker/GPU/port checks
  EXTRA_ARGS / DOCKER_ARGS  raw passthrough, appended last
USAGE
}

# ── Built-in defaults ────────────────────────────────────────────────────────
EFFORT=""              # empty = don't send reasoning_effort at all
PRESERVE=""            # empty = leave the template's own default (on)
CTX_ARG="$DEFAULT_CTX"
CONCURRENCY="$DEFAULT_CONCURRENCY"
MAMBA_RATIO=""
SSM_DTYPE=bfloat16
KV_DTYPE=""
MEM_FRACTION=0.85
PREFILL_CHUNK=8192
SPEC=nextn
PLE_OFFLOAD=0
MM_TRANSPORT=cpu
SERVED_NAME=""
API_KEY=""
PORT_BASE="$SGLANG_PORT"
SGPORT="$SGLANG_PORT"
NAME="$SGLANG_QWEN4_CONTAINER"
PRINT_ONLY=0
SAVE_DEFAULTS=0

# Saved settings are prepended to the CLI, so an explicit flag still wins.
if [[ -f "$CONF" ]]; then
  SAVED_LINE="$(head -n1 "$CONF")"
  if [[ -n "$SAVED_LINE" ]]; then
    read -r -a SAVED_FLAGS <<< "$SAVED_LINE"
    set -- "${SAVED_FLAGS[@]}" "$@"
    echo "defaults for $MODEL_KEY: $SAVED_LINE"
  fi
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --effort)  EFFORT="${2:?--effort needs a value}"; shift 2 ;;
    --no-preserve-thinking) PRESERVE=0; shift ;;
    --preserve-thinking)    PRESERVE=1; shift ;;
    --ctx)     CTX_ARG="${2:?--ctx needs a value}"; shift 2 ;;
    --concurrency) CONCURRENCY="${2:?--concurrency needs a value}"; shift 2 ;;
    --mamba-ratio) MAMBA_RATIO="${2:?--mamba-ratio needs a value}"; shift 2 ;;
    --ssm-dtype) SSM_DTYPE="${2:?--ssm-dtype needs a value}"; shift 2 ;;
    --kv-dtype)  KV_DTYPE="${2:?--kv-dtype needs a value}"; shift 2 ;;
    --mem-fraction) MEM_FRACTION="${2:?--mem-fraction needs a value}"; shift 2 ;;
    --prefill-chunk) PREFILL_CHUNK="${2:?--prefill-chunk needs a value}"; shift 2 ;;
    --spec)    SPEC="${2:?--spec needs a value}"; shift 2 ;;
    --ple-offload)    PLE_OFFLOAD=1; shift ;;
    --no-ple-offload) PLE_OFFLOAD=0; shift ;;
    --mm-transport) MM_TRANSPORT="${2:?--mm-transport needs a value}"; shift 2 ;;
    --served-name) SERVED_NAME="${2:?--served-name needs a value}"; shift 2 ;;
    --api-key) API_KEY="${2:?--api-key needs a value}"; shift 2 ;;
    --port)    SGPORT="${2:?--port needs a value}"; shift 2 ;;
    --name)    NAME="${2:?--name needs a value}"; shift 2 ;;
    --print|--dry-run) PRINT_ONLY=1; shift ;;
    --save-defaults) SAVE_DEFAULTS=1; shift ;;
    --reset-defaults)
      rm -f "$CONF"
      echo "reset: $MODEL_KEY back to the built-in SGLang defaults"
      exit 0 ;;
    -*) echo "unknown flag: $1" >&2; usage >&2; exit 1 ;;
    *)  echo "unexpected argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

# ── Validate ─────────────────────────────────────────────────────────────────
# The Qwen4 tokenizer raises on anything outside this set, and a bad value only
# surfaces as a 500 on the first request — reject it here instead. The API
# layer accepts aliases (max, medium, minimal, none), but this value goes into
# the template kwargs directly, which take only the four canonical names.
if [[ -n "$EFFORT" ]]; then
  case "$EFFORT" in
    xhigh|high|low|off) ;;
    max|ultra)    echo "--effort $EFFORT: the template takes xhigh." >&2; exit 1 ;;
    medium)       echo "--effort medium: the template takes high (its default)." >&2; exit 1 ;;
    minimal)      echo "--effort minimal: the template takes low." >&2; exit 1 ;;
    none)         echo "--effort none: the template takes off." >&2; exit 1 ;;
    *) echo "--effort must be xhigh, high, low, or off (got: $EFFORT)" >&2; exit 1 ;;
  esac
fi

# ctx_tokens <arg> — --ctx syntax to a token count: N, Nk (x1000), or 1M /
# native for the checkpoint's own window. 1M is an alias, not 1,000,000: the
# native window is 1,048,576, and "1M context" means that window.
ctx_tokens() {
  case "$1" in
    1M|1m|native) echo "$NATIVE_CTX" ;;
    *[0-9][kK])   [[ "${1%[kK]}" =~ ^[0-9]+$ ]] && echo $(( ${1%[kK]} * 1000 )) ;;
    *)            [[ "$1" =~ ^[0-9]+$ ]] && echo "$1" ;;
  esac
}
CTX="$(ctx_tokens "$CTX_ARG" || true)"
if [[ -z "$CTX" ]] || (( CTX < 1 )); then
  echo "--ctx must be N, Nk, 1M, or native (got: $CTX_ARG)" >&2; exit 1
fi
if (( CTX > NATIVE_CTX )); then
  echo "--ctx $CTX_ARG ($CTX) is past the native $NATIVE_CTX window; the checkpoint" >&2
  echo "has no rope scaling to extend it. Use --ctx 1M for the full window." >&2; exit 1
fi
[[ "$CONCURRENCY" == auto ]] && CONCURRENCY=""
if [[ -n "$CONCURRENCY" && ! "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
  echo "--concurrency must be a positive integer or auto (got: $CONCURRENCY)" >&2; exit 1
fi
if [[ -n "$MAMBA_RATIO" && ! "$MAMBA_RATIO" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "--mamba-ratio must be a non-negative number (got: $MAMBA_RATIO)" >&2; exit 1
fi
case "$SSM_DTYPE" in bfloat16|float32) ;; *)
  echo "--ssm-dtype must be bfloat16 or float32 (got: $SSM_DTYPE)" >&2; exit 1 ;;
esac
case "$KV_DTYPE" in ""|auto|fp8_e4m3|bfloat16) ;; *)
  echo "--kv-dtype must be auto, fp8_e4m3, or bfloat16 (got: $KV_DTYPE)" >&2; exit 1 ;;
esac
case "$SPEC" in nextn|none) ;; *)
  echo "--spec must be nextn or none (got: $SPEC)" >&2; exit 1 ;;
esac
case "$MM_TRANSPORT" in cpu|cuda_ipc) ;; *)
  echo "--mm-transport must be cpu or cuda_ipc (got: $MM_TRANSPORT)" >&2; exit 1 ;;
esac

# ── Save defaults ────────────────────────────────────────────────────────────
# Reconstructed from the effective state, not the raw CLI, so the file carries
# everything non-built-in even when this launch only changed one flag.
if (( SAVE_DEFAULTS )); then
  SAVED=()
  [[ -n "$EFFORT" ]]                 && SAVED+=(--effort "$EFFORT")
  [[ "$PRESERVE" == 0 ]]             && SAVED+=(--no-preserve-thinking)
  [[ "$CTX" != "$(ctx_tokens "$DEFAULT_CTX")" ]] && SAVED+=(--ctx "$CTX_ARG")
  [[ "$CONCURRENCY" != "$DEFAULT_CONCURRENCY" ]] && SAVED+=(--concurrency "${CONCURRENCY:-auto}")
  [[ -n "$MAMBA_RATIO" ]]            && SAVED+=(--mamba-ratio "$MAMBA_RATIO")
  [[ "$SSM_DTYPE" != bfloat16 ]]     && SAVED+=(--ssm-dtype "$SSM_DTYPE")
  [[ -n "$KV_DTYPE" ]]               && SAVED+=(--kv-dtype "$KV_DTYPE")
  [[ "$MEM_FRACTION" != 0.85 ]]      && SAVED+=(--mem-fraction "$MEM_FRACTION")
  [[ "$PREFILL_CHUNK" != 8192 ]]     && SAVED+=(--prefill-chunk "$PREFILL_CHUNK")
  [[ "$SPEC" != nextn ]]             && SAVED+=(--spec "$SPEC")
  (( PLE_OFFLOAD ))                  && SAVED+=(--ple-offload)
  [[ "$MM_TRANSPORT" != cpu ]]       && SAVED+=(--mm-transport "$MM_TRANSPORT")
  [[ -n "$SERVED_NAME" ]]            && SAVED+=(--served-name "$SERVED_NAME")
  [[ "$SGPORT" != "$PORT_BASE" ]]    && SAVED+=(--port "$SGPORT")
  [[ "$NAME" != "$SGLANG_QWEN4_CONTAINER" ]] && SAVED+=(--name "$NAME")
  mkdir -p "$SETTINGS_DIR"
  printf '%s\n' "${SAVED[*]-}" > "$CONF"
  echo "saved defaults for $MODEL_KEY: ${SAVED[*]-(none)}"
fi

# ── Compose the sglang serve command ─────────────────────────────────────────
# Same order as the cookbook cell, so the two diff cleanly.
SERVE=(
  sglang serve
  --model-path "$MODEL_PATH"
  --trust-remote-code
  --tp 1
  --qsa-indexer-dtype fp8_e4m3
  --linear-attn-prefill-backend flashinfer
  --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype "$SSM_DTYPE"
)
if (( PLE_OFFLOAD )); then
  SERVE+=(--ple-offload-embedding)
else
  SERVE+=(--no-ple-offload-embedding)
fi
SERVE+=(
  --mem-fraction-static "$MEM_FRACTION"
  --chunked-prefill-size "$PREFILL_CHUNK"
)
if [[ "$SPEC" == nextn ]]; then
  SERVE+=(--speculative-algorithm NEXTN
          --speculative-num-steps 3
          --speculative-eagle-topk 1
          --speculative-num-draft-tokens 4)
fi
SERVE+=(
  --reasoning-parser auto
  --tool-call-parser auto
  --host 0.0.0.0
  --port "$SGLANG_PORT"
  --context-length "$CTX"
  --mm-feature-transport "$MM_TRANSPORT"
)

[[ -n "$KV_DTYPE" ]]    && SERVE+=(--kv-cache-dtype "$KV_DTYPE")
[[ -n "$MAMBA_RATIO" ]] && SERVE+=(--mamba-full-memory-ratio "$MAMBA_RATIO")
[[ -n "$CONCURRENCY" ]] && SERVE+=(--max-running-requests "$CONCURRENCY")
[[ -n "$SERVED_NAME" ]] && SERVE+=(--served-model-name "$SERVED_NAME")
[[ -n "$API_KEY" ]]     && SERVE+=(--api-key "$API_KEY")

# Thinking depth, as in run-sglang.sh: the server-wide default is a
# chat-template kwarg, applied to every request that does not carry its own
# chat_template_kwargs / reasoning_effort.
TEMPLATE_KWARGS=()
[[ -n "$EFFORT" ]]     && TEMPLATE_KWARGS+=("\"reasoning_effort\":\"$EFFORT\"")
[[ "$PRESERVE" == 0 ]] && TEMPLATE_KWARGS+=("\"preserve_thinking\":false")
[[ "$PRESERVE" == 1 ]] && TEMPLATE_KWARGS+=("\"preserve_thinking\":true")
if (( ${#TEMPLATE_KWARGS[@]} )); then
  KWARGS_JSON="{$(IFS=,; echo "${TEMPLATE_KWARGS[*]}")}"
  SERVE+=(--default-chat-template-kwargs "$KWARGS_JSON")
fi

# Raw passthrough for anything this script doesn't wrap. Appended last so it
# overrides the composed flags. Word-split: no values containing spaces.
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARGV <<< "$EXTRA_ARGS"
  SERVE+=("${EXTRA_ARGV[@]}")
fi

# ── Compose the docker run command ───────────────────────────────────────────
DOCKER=(
  docker run --rm --name "$NAME"
  --gpus all
  --shm-size 32g
  --ipc=host
  -p "$SGPORT:$SGLANG_PORT"
  -v "$HF_CACHE:/root/.cache/huggingface"
  -v "$SGLANG_KERNEL_CACHE:/root/.cache/sglang"
  # Without this, 1M context does not work on WSL2. The QSA indexer's prefill
  # scores into an fp32 [chunk, prefix/4] buffer that grows with every chunk.
  # The caching allocator keeps each outgrown block, and WSL's driver spills
  # to system RAM before torch ever sees an OOM, so the cache is never
  # released. Measured: prefill fell from ~20k to ~40 tok/s past ~300k tokens
  # at 0.85 (and past ~450k even at 0.70). With expandable segments, a
  # 1,040,120-token prompt prefilled in 63 s, peaking at 91 GB.
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
)
[[ -n "${HF_TOKEN:-}" ]] && DOCKER+=(--env "HF_TOKEN=$HF_TOKEN")
(( PRINT_ONLY )) || DOCKER+=(-it)
if [[ -n "${DOCKER_ARGS:-}" ]]; then
  read -r -a DOCKER_ARGV <<< "$DOCKER_ARGS"
  DOCKER+=("${DOCKER_ARGV[@]}")
fi
DOCKER+=("$SGLANG_IMAGE" "${SERVE[@]}")

if (( PRINT_ONLY )); then
  printf '%q' "${DOCKER[0]}"; printf ' %q' "${DOCKER[@]:1}"; echo
  exit 0
fi

# ── Preflight ────────────────────────────────────────────────────────────────
if [[ "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  fail=0
  note() { printf '  %s %s\n' "$1" "$2"; }
  echo "Preflight for SGLang: $MODEL_KEY"

  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    note "OK" "docker daemon reachable"
  else
    note "!!" "docker is missing or the daemon is not reachable"
    fail=1
  fi

  if docker image inspect "$SGLANG_IMAGE" >/dev/null 2>&1; then
    note "OK" "image: $SGLANG_IMAGE"
  else
    note "!!" "image not pulled: $SGLANG_IMAGE"
    echo "     docker pull $SGLANG_IMAGE"
    fail=1
  fi

  if model_downloaded "$MODEL_KEY"; then
    note "OK" "weights: $MODEL_PATH in $HF_HUB_CACHE"
  else
    note "--" "weights not in $HF_HUB_CACHE — the container will pull ~47 GB"
    mkdir -p "$HF_CACHE"
  fi
  mkdir -p "$SGLANG_KERNEL_CACHE"
  if [[ -n "$(ls -A "$SGLANG_KERNEL_CACHE" 2>/dev/null)" ]]; then
    note "OK" "kernel cache: $SGLANG_KERNEL_CACHE"
  else
    note "--" "kernel cache $SGLANG_KERNEL_CACHE is empty — first boot autotunes (~8 min)"
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    IFS=',' read -r gname gfree gtotal < <(nvidia-smi \
        --query-gpu=name,memory.free,memory.total --format=csv,noheader,nounits | head -n1)
    gname="${gname#"${gname%%[![:space:]]*}"}"
    gfree="${gfree//[[:space:]]/}"; gtotal="${gtotal//[[:space:]]/}"
    note "OK" "GPU: $gname  (${gfree} MiB free / ${gtotal} MiB)"
    NEED_MIB="$(awk -v t="${gtotal:-0}" -v f="$MEM_FRACTION" \
                    'BEGIN { printf "%d", t * f }')"
    if [[ "${gfree:-0}" -lt "$NEED_MIB" ]]; then
      note "--" "--mem-fraction-static $MEM_FRACTION wants ~${NEED_MIB} MiB free"
      echo "     Stop the other server first (llama.cpp, or ./run-sglang.sh), or lower --mem-fraction."
    fi
  else
    note "--" "nvidia-smi not found — cannot verify GPU/VRAM"
  fi

  if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":$SGPORT "; then
    note "--" "port $SGPORT is already in use"
  else
    note "OK" "port $SGPORT is free"
  fi

  echo
  if (( fail )); then
    echo "Preflight FAILED — fix the !! items above."
    exit 1
  fi
fi

# Replace a container this script left running. Matched on the exact name it
# owns, so an unrelated container is never touched.
if [[ -n "$(docker ps -aq --filter "name=^${NAME}$" 2>/dev/null)" ]]; then
  echo "removing existing container: $NAME"
  docker rm -f "$NAME" >/dev/null
fi

echo
echo "Launching [$MODEL_KEY]  $MODEL_PATH"
echo "  ctx=$CTX  concurrency=${CONCURRENCY:-auto}  state=$SSM_DTYPE  kv=${KV_DTYPE:-sglang default}  spec=$SPEC  ple=$( (( PLE_OFFLOAD )) && echo host || echo gpu)"
echo "  mm-transport=$MM_TRANSPORT"
echo "  thinking=$([[ -n "$EFFORT" ]] && echo "effort=$EFFORT" || echo "effort=template default (high)")$([[ "$PRESERVE" == 0 ]] && echo ", preserve=off")"
echo "  endpoint=http://localhost:$SGPORT/v1  (Anthropic-compatible: http://localhost:$SGPORT)"
echo "  After boot, check max_total_num_tokens in the log: it must be >= $CTX"
echo "  for one request to use the whole window."
printf '  %q' "${DOCKER[@]}"; echo
echo
exec "${DOCKER[@]}"
