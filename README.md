# RDNA4 16 GB Local LLM Inference Stack (`Qwen 3.8 27B` + `Inkling 2 Mini Unbound v3`)

Reproducible, 128k-context local LLM serving recipes tuned for an **AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM) + 16 GB DDR5 RAM** on Linux — using a clean **two-binary, zero-custom-patch** architecture behind one unified `switch-model` command:

- **Qwen 3.8 27B (`IQ3_S` + MTP1 + n-gram)** on `llama-frankenstein` (`rdna-boosts v18-r359` + `J1–J7`) → **80–108 tok/s** short decode, **1,642 tok/s** prefill.
- **Inkling 2 Mini Unbound v3 (`IQ3_M` + DSpark + n-gram, `-ncmoe 1 -ub 128 --spec-draft-n-ubatch 16`)** on clean **upstream `llama.cpp` `master`** (PR #33060 fused ops + PR #33053/#33063 compact indexed-bias FA, **zero patches**) → **72.9 tok/s** median decode (`75+` peak, even with thinking enabled; Prime anti-overthinking baked in), **15.33 GiB** VRAM (**0.59 GiB free**), **4.0 s** cold start, **7/7 needles** at **119k tokens**, and optional runtime LoRA support via `INKLING_LORA`.

---

## Benchmark Summary (RX 9070 XT 16 GB + 16 GB RAM)

All hill-climb decode numbers are medians over a fixed 6-prompt panel (Python LRU cache, TCP congestion control, 600-word story, B-tree vs LSM table, bash backup script, 1929 crash) at `temperature=0.6` with thinking off (`enable_thinking: false` for Qwen; `reasoning_effort: "none"` for Inkling), measured from server `usage` token counts.

| Metric | Qwen 3.8 27B Baseline (stock, no spec) | **Qwen 3.8 27B Tuned (`qwen38-27b`)** | Inkling 2 Mini Baseline (old fork, no spec) | **Inkling 2 Mini (`inkling2-mini`, upstream)** |
|---|---:|---:|---:|---:|
| **Engine** | stock llama.cpp | `llama-frankenstein` (`r359 + J1–J7`) | old fork (no PR #33060) | **upstream `llama.cpp` `b80ec40`** (0 patches) |
| **Short decode median** | 34.12 tok/s | **80.5 – 82.5 tok/s** (peaks **108.7**) | 35.66 tok/s | **72.9 tok/s** (`Unbound-v3-IQ3_M`, `-ncmoe 1`, peaks **75+**) · 74.1 (`inkling-fast`) · 82.0 (`GSQ-RCO-IQ3_S`, `-ncmoe 0`) |
| **Long-ctx decode (100k–119k)** | 11.61 tok/s | **42.5 – 61.4 tok/s** (@100k) | — | **41.3 – 42.9 tok/s** (@119k, `Unbound-v3-IQ3_M`) |
| **Prefill @ ~4k / ~32k / ~100k+** | 1132 / 1087 / 701 | **1642 / 1401 / 946 tok/s** | 674 / 465 / 270 | **1097 / 924 / 635 tok/s** (`-ub 256`) · **1699 / 1303** (`-ub 512`, no DSpark) |
| **Long-ctx TTFT (cold / warm)** | 132 s / — | **105.6 s cold / 3.0 s warm** (@100k) | 441.4 s / 1.4 s | **187.3 s cold / 0.9–1.1 s warm** (@119k) |
| **Needle retrieval (100k–119k)** | 3/3 | **3/3** (7/7 across 3 reps @100k) | 3/3 | **7/7** across all 3 reps (@118,955 tok = 91% of 128k) |
| **Peak VRAM (of 15.92 GiB)** | 14.80 GiB | **14.35 GiB** (`1.57 GiB` free) | 14.14 GiB | **15.33 GiB** (`0.59 GiB` free, `-ncmoe 1 -ub 128 -ubd 16`) · `13.73 GiB` (`inkling-fast`) |
| **Cold startup (`-lm dio`)** | 8.2 s | **6.0 – 6.6 s** | 5.2 s | **4.5 – 5.1 s** |
| **Context window** | 131,072 | **131,072** (`65,536` VRAM + pinned spill) | 131,072 | **131,072** (100% VRAM-resident KV) |

### Which Model Should You Run?
- **Qwen 3.8 27B (`switch-model qwen`, port `8081`)**: Fastest overall (80–108 tok/s decode, 1,642 tok/s prefill), lower factual hallucination, heavily accelerated by `rdna-boosts` + `llama-Frankenstein`.
- **Inkling 2 Mini Unbound v3 (`switch-model inkling`, port `8082`)**: Uncensored `IQ3_M` with Prime anti-overthinking baked in (`-ncmoe 1 -ub 128 --spec-draft-n-ubatch 16`, **72.9 tok/s** median / 75+ peak, `15.33 GiB` VRAM), 100% VRAM-resident 128k KV cache on clean upstream `llama.cpp`.
- **Inkling 2 Mini Full-GPU (`switch-model inkling-fast`, port `8083`)**: `GSQ-RCO-IQ3_S` + `Unbound-v2.1-LoRA-r16` (`33 MiB`) at **100% GPU (`-ncmoe 0 -ub 256 --spec-draft-n-ubatch 16`)** → **74.1 tok/s** decode, **13.73 GiB** VRAM (**2.19 GiB free**). *(Set `INKLING_FAST_LORA=none` for base safeguarded `GSQ-RCO-IQ3_S` at **82.0 tok/s**.)*

---

## Requirements

- **GPU:** AMD Radeon RDNA4 (`gfx1201`, e.g., RX 9070 XT 16 GB). Other GPUs can override `AMDGPU_TARGETS=...`.
- **RAM:** ≥ 16 GB system RAM (all configs are hardened for 16 GB RAM Linux desktops).
- **OS & Toolchain (Linux):**
  - ROCm / HIP SDK with `hipBLASLt` (Arch/CachyOS: `sudo pacman -S rocm-hip-sdk rocm-cmake hipblaslt cmake git python`)
  - `curl`, `ss` (`iproute2`), `flock` (`util-linux`), `python3` (stdlib only)

---

## Setup Guide

### 1. Clone This Repository
```bash
git clone https://github.com/Not4Eric/rdna4-16gb-local-llm.git ~/git/rdna4-16gb-local-llm
cd ~/git/rdna4-16gb-local-llm
```

### 2. Build the Two Inference Engines
Each model gets its own purpose-built binary (no patch conflicts, zero custom patches to maintain):

```bash
# 1. Qwen 3.8 27B engine: pinned llama.cpp 919794500 + rdna-boosts v18-r359 + llama-cpp-overdoing J1-J7
./scripts/build-qwen-engine.sh

# 2. Inkling 2 Mini engine: clean upstream llama.cpp (PR #33060 fused ops + PR #33053/#33063 compact-bias FA)
./scripts/build-inkling-engine.sh
```

These create `bin/llama-server-qwen` and `bin/llama-server-inkling`. *(Lower `JOBS=2` if compiling on 16 GB RAM swaps.)*

### 3. Download Models into `models/`
```bash
mkdir -p models
```

#### Qwen 3.8 27B (`IQ3_S`, 12.1 GB)
1. Download `Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp.gguf` from `jegreene/Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-GGUF` into `models/`.
2. *(Recommended, +3–4% decode, 100% lossless)* Transplant the 15 self-distilled `blk.64.*` MTP1 tensors from `Safasfly/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-P2-MTP1-GGUF`:
   ```bash
   python3 scripts/transplant-mtp1.py \
     --base models/Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp.gguf \
     --donor /path/to/Safasfly-P2-MTP1.gguf \
     --out models/Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp1.gguf
   ```

#### Inkling 2 Mini Unbound v3 (`IQ3_M`, 12.35 GiB + 404 MB DSpark drafter)
```bash
hf download nokeepai/Inkling-2-Mini-Unbound-GGUF \
  Inkling-2-Mini-Unbound-v3-IQ3_M.gguf --local-dir models

hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF \
  dspark-Inkling-2-Mini-Q8_0-ista.gguf --local-dir models
```
*(Tuned default uses `-ncmoe 1 -ub 128 --spec-draft-n-ubatch 16` + DSpark `n_max=2` + `ngram-mod` at `15.33 GiB` VRAM / `0.59 GiB` free, keeping the entire recurrent loop on GPU for **72.9 tok/s**.)*

#### Inkling 2 Mini Full-GPU (`GSQ-RCO-IQ3_S`, 10.64 GiB + 33 MB Unbound v2.1 LoRA)
```bash
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF \
  Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --local-dir models

hf download nokeepai/Inkling-2-Mini-Unbound-GGUF \
  Inkling-2-Mini-Unbound-v2.1-LoRA-r16.gguf --local-dir models
```
*(Shares `dspark-Inkling-2-Mini-Q8_0-ista.gguf` above; runs at `-ncmoe 0 -ub 256 --spec-draft-n-ubatch 16` for **74.1 tok/s** at `13.73 GiB` VRAM / `2.19 GiB` free.)*

### 4. Put `switch-model` on Your `PATH` (Optional)
```bash
mkdir -p ~/.local/bin
ln -sfn ~/git/rdna4-16gb-local-llm/scripts/switch-model.sh ~/.local/bin/switch-model
```

---

## Running & Switching Models

Only one 16 GB model occupies the GPU at a time. `switch-model` drains/stops any active server, waits for VRAM to clear, and launches the target model:

```bash
switch-model qwen          # Start Qwen 3.8 27B on http://127.0.0.1:8081
switch-model inkling       # Start Inkling 2 Mini Unbound v3 on http://127.0.0.1:8082
switch-model inkling-fast  # Start Inkling 2 Mini Full-GPU (GSQ-RCO-IQ3_S + Unbound v2.1 LoRA) on http://127.0.0.1:8083
switch-model status        # Show active model, ports, and VRAM usage
switch-model stop          # Stop server and free GPU VRAM
```

---

## OpenCode Configuration

Merge [`configs/opencode.example.json`](configs/opencode.example.json) into `~/.config/opencode/opencode.json`:
- **`llamacpp/qwen38-27b`** → `http://127.0.0.1:8081/v1`
- **`inkling2/inkling2-mini`** → `http://127.0.0.1:8082/v1`
- **`inkling2-fast/inkling2-mini-fast`** → `http://127.0.0.1:8083/v1`

---

## Verifying & Benchmarking

```bash
./bench/qualify.sh qwen
./bench/qualify.sh inkling
./bench/qualify.sh inkling-fast

python3 bench/bench.py --base-url http://127.0.0.1:8081 --model qwen38-27b --mode qwen
python3 bench/bench.py --base-url http://127.0.0.1:8082 --model inkling2-mini --mode inkling
python3 bench/bench.py --base-url http://127.0.0.1:8083 --model inkling2-mini-fast --mode inkling
```

---

## Critical Gotchas (Already Baked Into `configs/`)

1. **`-lm dio` (O_DIRECT loading) is mandatory on 16 GB RAM Linux.** Default `mmap` page-faults a 12 GB GGUF through a ~10 GB desktop page cache and collapses to ~25 MB/s thrashing. `-lm dio` gives **4–6 s cold startup** every time.
2. **`--cache-ram 1024 --ctx-checkpoints 8` (and `FRANK_SERVER_*_PINNED=0` on Qwen) are mandatory on 16 GB RAM.** Without them, `llama-server` defaults to an 8 GiB prompt cache + 32 checkpoints, triggering the Linux OOM killer in long sessions.
3. **`HSA_USERPTR_FOR_PAGED_MEM=0` on Linux ROCm.** Prevents 5–440 ms tail-latency stalls under Linux memory pressure.
4. **Qwen 3.8 27B (`configs/qwen38-27b.*`):**
   - Keep `--spec-ngram-mod-n-max 15` (not 16 — `K=17 > 16` trips `gated_delta_net.cu`).
   - `--kv-window 65536` + `LLAMA_SERVER_SPEC_CKPT_DEVICE=0` keep **1.57 GiB free VRAM** for multi-hour 128k sessions. *(If Qwen ever still hits a rare HSA `SIGABRT`, set `FRANK_STEP_LOOP=0`.)*
5. **Inkling 2 Mini Unbound v3 (`configs/inkling2-mini.*`):**
   - `-ncmoe 1 -ub 128 --spec-draft-n-ubatch 16` + DSpark `n_max=2` + `ngram-mod` keeps the entire recurrent loop on GPU (only offloading non-looped `blk.0` MoE to CPU), jumping from `50.6` → **`72.9 tok/s`** (+44%!) at `15.33 GiB` VRAM (`0.59 GiB` free).
   - If you run heavy GPU desktop apps alongside it, bump `-ncmoe 1` → `-ncmoe 2` (`15.10 GiB`) or `-ncmoe 3` (`14.69 GiB`).
   - Optional runtime LoRAs can be passed via `INKLING_LORA=lora1.gguf,lora2.gguf` (comma-separated).
6. **Never run `-np 2` at 128k context** on a 16 GB card.

---

## Repository Layout

```text
├── configs/                  # Single source of truth: launch args, env vars, OpenCode example
├── scripts/                  # build-qwen-engine.sh, build-inkling-engine.sh, switch-model.sh, serve/stop, transplant-mtp1.py
├── bench/                    # 6-prompt panel bench.py, longtest.py, equiv.py, qualify.sh, stats.py
└── docs/                     # Experiment logs (PLAN.md, THEORY.md, ledger.jsonl)
```

## License

MIT — see [LICENSE](LICENSE).
