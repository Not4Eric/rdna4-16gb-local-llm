# RDNA4 16 GB Local LLM Inference Stack (`Qwen 3.8 27B` + `Inkling 2 Mini Unbound v3`)

Reproducible, 128k-context local LLM serving recipes tuned for an **AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM) + 16 GB DDR5 RAM** on Linux — using a clean **two-binary, zero-custom-patch** architecture behind one unified `switch-model` command:

- **Qwen 3.8 27B (`IQ3_S` + MTP1 + n-gram, `--kv-window 32768 -ub 256`)** on `llama-frankenstein` (`rdna-boosts v18-r359` + `J1–J7`) → **80–110 tok/s** short decode, **1,642 tok/s** prefill, **13.64 GiB** VRAM (**2.28 GiB free**).
- **Inkling 2 Mini Unbound v3 (`IQ3_M` + DSpark + n-gram, `--kv-window 81920`, coda-first `8L` offload + `MOE_EXPERT_CACHE_MIB=2048`, `-ub 256`)** on **`stew675/llama.cpp` `rdna-boosts`** (`79f62679b`, with native `q4_0-q4_0` FA + PR #33060 fused ops + PR #33053/#33063 compact FA + RDNA4 MoE/LFRU/WMMA/KV-window kernels) → **66.1–75.7 tok/s** decode (even with thinking enabled; Prime anti-overthinking baked in), **662–779 tok/s** prefill, **37–50 tok/s** decode @ 75k–115k, **13.06 GiB** steady / **13.70 GiB** peak VRAM delta (**2.22–2.86 GiB free** on 15.92 GiB), **5.0 s** cold start, **3/3 needles** at **115k tokens**.

---

## Benchmark Summary (RX 9070 XT 16 GB + 16 GB RAM)

All hill-climb decode numbers are medians over a fixed 6-prompt panel (Python LRU cache, TCP congestion control, 600-word story, B-tree vs LSM table, bash backup script, 1929 crash) at `temperature=0.6` with thinking off (`enable_thinking: false` for Qwen; `reasoning_effort: "none"` for Inkling), measured from server `usage` token counts.

| Metric | Qwen 3.8 27B Baseline (stock, no spec) | **Qwen 3.8 27B Tuned (`qwen38-27b`)** | Inkling 2 Mini Baseline (old fork, no spec) | **Inkling 2 Mini (`inkling2-mini`, `r403`)** |
|---|---:|---:|---:|---:|
| **Engine** | stock llama.cpp | `llama-frankenstein` (`r359 + J1–J7`) | old fork (no PR #33060) | **`stew675/llama.cpp` `rdna-boosts`** (`79f62679b`) |
| **Short decode median** | 34.12 tok/s | **80.5 – 98.4 tok/s** (peaks **110.8**) | 35.66 tok/s | **66.1 tok/s** (thinking, peaks **75.7**, `2.22–2.86 GiB` free) · **77.8 tok/s** (`-ncmoe 0`, `0.52 GiB` free) |
| **Long-ctx decode (75k–115k)** | 11.61 tok/s | **42.5 – 61.4 tok/s** (@100k) | — | **39.5 – 50.5 tok/s** (@75k–78k) · **32.6 – 37.1 tok/s** (@115k) |
| **Prefill @ ~40k / ~75k / ~115k** | 1132 / 1087 / 701 | **1642 / 1401 / 946 tok/s** (@4k/32k/100k) | 674 / 465 / 270 | **779 / 564–662 / 429 tok/s** (native `q4_0-q4_0` FA, `-ub 256`) |
| **Long-ctx TTFT (cold / warm)** | 132 s / — | **105.6 s cold / 3.0 s warm** (@100k) | 441.4 s / 1.4 s | **117 s cold / 4.5 s warm** (@75k) · **8.4 s warm** (@115k) |
| **Needle retrieval (100k–115k)** | 3/3 | **3/3** (7/7 across 3 reps @100k) | 3/3 | **3/3 + offset** (@115,461 tok multi-turn) |
| **VRAM (of 15.92 GiB)** | 14.80 GiB | **13.64 GiB** (`2.28 GiB` free) | 14.14 GiB | **13.06 GiB** steady / **13.70 GiB** peak delta (`2.22–2.86 GiB` free) |
| **Cold startup (`-lm dio`)** | 8.2 s | **6.0 – 6.6 s** | 5.2 s | **5.0 s** |
| **Context window** | 131,072 | **131,072** (`32,768` VRAM + host spill) | 131,072 | **131,072** (`81,920` VRAM resident + host spill past 80k) |

### Which Model Should You Run?
- **Qwen 3.8 27B (`switch-model qwen`, port `8081`)**: Fastest overall (80–110 tok/s decode, `13.64 GiB` VRAM / `2.28 GiB` free), lower factual hallucination, heavily accelerated by `rdna-boosts` + `llama-Frankenstein`.
- **Inkling 2 Mini Unbound v3 (`switch-model inkling`, port `8082`)**: Uncensored `IQ3_M` with Prime anti-overthinking baked in (**66.1–75.7 tok/s** short, **37–50 tok/s** @ 75k–115k, **13.06 GiB** steady / **13.70 GiB** peak VRAM delta = **`2.22–2.86 GiB` free**) on `rdna-boosts` (`79f62679b`) with `--kv-window 81920`, coda-first 8-layer offload, and `MOE_EXPERT_CACHE_MIB=2048`.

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

# 2. Inkling 2 Mini engine: stew675/llama.cpp rdna-boosts r403 (upstream 81a22ceb7 + 19 RDNA4 kernel blocks)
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
*(Tuned default uses `--kv-window 81920` (zero KV spill up to 80k) + offloads 8 non-looped layers coda-first (`blk.0,1,18..23`, where `IQ4_NL` coda layers are 40.6 MiB smaller each) backed by `rdna-boosts`'s native 2048 MiB LFRU GPU expert cache (`MOE_EXPERT_CACHE_MIB=2048`, ~86% hit rate), keeping the entire 3× recurrent loop (`blk.6..17`), `output.weight`, and DSpark on GPU → **66.1–75.7 tok/s** short, **37–50 tok/s** @ 75k–115k at **`13.06 GiB` steady / `13.70 GiB` peak VRAM delta** = **`2.22–2.86 GiB` free**.)*

### 4. Put `switch-model` on Your `PATH` (Optional)
```bash
mkdir -p ~/.local/bin
ln -sfn ~/git/rdna4-16gb-local-llm/scripts/switch-model.sh ~/.local/bin/switch-model
```

---

## Running & Switching Models

Only one 16 GB model occupies the GPU at a time. `switch-model` drains/stops any active server, waits for VRAM to clear, and launches the target model:

```bash
switch-model qwen      # Start Qwen 3.8 27B on http://127.0.0.1:8081
switch-model inkling   # Start Inkling 2 Mini Unbound v3 on http://127.0.0.1:8082
switch-model status    # Show active model, ports, and VRAM usage
switch-model stop      # Stop server and free GPU VRAM
```

---

## OpenCode Configuration

Merge [`configs/opencode.example.json`](configs/opencode.example.json) into `~/.config/opencode/opencode.json`:
- **`llamacpp/qwen38-27b`** → `http://127.0.0.1:8081/v1`
- **`inkling2/inkling2-mini`** → `http://127.0.0.1:8082/v1`

---

## Verifying & Benchmarking

```bash
./bench/qualify.sh qwen
./bench/qualify.sh inkling

python3 bench/bench.py --base-url http://127.0.0.1:8081 --model qwen38-27b --mode qwen
python3 bench/bench.py --base-url http://127.0.0.1:8082 --model inkling2-mini --mode inkling
```

---

## Critical Gotchas (Already Baked Into `configs/`)

1. **`-lm dio` (O_DIRECT loading) is mandatory on 16 GB RAM Linux.** Default `mmap` page-faults a 12 GB GGUF through a ~10 GB desktop page cache and collapses to ~25 MB/s thrashing. `-lm dio` gives **4–6 s cold startup** every time.
2. **`--cache-ram 1024 --ctx-checkpoints 8` (and `FRANK_SERVER_*_PINNED=0` on Qwen) are mandatory on 16 GB RAM.** Without them, `llama-server` defaults to an 8 GiB prompt cache + 32 checkpoints, triggering the Linux OOM killer in long sessions.
3. **`HSA_USERPTR_FOR_PAGED_MEM=0` on Linux ROCm.** Prevents 5–440 ms tail-latency stalls under Linux memory pressure.
4. **Qwen 3.8 27B (`configs/qwen38-27b.*`):**
   - Keep `--spec-ngram-mod-n-max 15` (not 16 — `K=17 > 16` trips `gated_delta_net.cu`).
   - `--kv-window 32768 -ub 256` + `LLAMA_SERVER_SPEC_CKPT_DEVICE=0` keep **2.28 GiB free VRAM** (`13.64 / 15.92 GiB`) with zero short-context speed loss (0–32k stays in VRAM, 32k–128k spills cleanly to host RAM). *(Never offload `output.weight=CPU` — MTP1 hits it 4×/step and drops speed to ~15 tok/s.)*
5. **Inkling 2 Mini Unbound v3 (`configs/inkling2-mini.*`):**
   - **Never combine `--moe-cache-mib` with `rdna-boosts`'s default `MOE_EXPERT_CACHE_MIB=auto`.** Both expert caches allocate separately (the second lazily on the first large prefill), spiking VRAM by `+1.8 GiB` and triggering an `amdgpu` TTM 10 GiB VRAM→RAM eviction OOM on 16 GB hosts. Always pick one explicitly: our tuned config disables the slab (`GGML_CUDA_SLAB=0`), omits `--moe-cache-mib`, and uses `MOE_EXPERT_CACHE_MIB=2048` on 8 coda-first non-looped layers (`blk.0,1,18..23`) + `--kv-window 81920` + `-ub 256 --spec-draft-n-ubatch 256` + `LLAMA_SERVER_SPEC_CKPT_DEVICE=0` → **66.1–75.7 tok/s** short, **662–779 tok/s** prefill, **37–50 tok/s** @ 75k–115k, **`13.06 GiB` steady / `13.70 GiB` peak VRAM delta (`2.22–2.86 GiB` free)** with zero spikes through 115k multi-turn sessions.
   - **Compile with `q4_0-q4_0` in `GGML_CUDA_FA_QUANTS`** (baked into `scripts/build-inkling-engine.sh`). Without it, `q4_0` KV dequantizes to F16 on every prefill chunk, wasting ~678 MiB VRAM and halving long-context prefill speed. *(Avoid `iq4_nl` KV on Inkling 2 — short decode drops to ~28 tok/s.)*
   - *(Want maximum speed with ~2.0 GiB headroom instead of ~2.5 GiB? Drop `blk.1` from `-ot` so only 7 coda-first layers `blk.0,18..23` offload → **67.9 / 77.1 tok/s** short, **50.0 / 54.9 tok/s** @ 75k at `13.95 GiB` peak delta.)*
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
