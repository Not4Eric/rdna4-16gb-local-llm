# RDNA4 16 GB Local LLM Inference Stack (`Qwen 3.8 27B` + `Inkling 2 Mini Unbound v3`)

Reproducible, 128k-context local LLM serving recipes tuned for an **AMD Radeon RX 9070 XT (`gfx1201`, 16 GB VRAM) + 16 GB DDR5 RAM** on Linux — using a clean **two-binary, zero-custom-patch** architecture behind one unified `switch-model` command:

- **Qwen 3.8 27B (`IQ3_S` + MTP1 + n-gram, `--kv-window 32768 -ub 256`)** on `llama-frankenstein` (`rdna-boosts v18-r359` + `J1–J7`) → **80–110 tok/s** short decode, **1,642 tok/s** prefill, **13.64 GiB** VRAM (**2.28 GiB free**).
- **Inkling 2 Mini Unbound v3 (`IQ3_M` + DSpark + n-gram, `--kv-window 32768` + `blk.0..3` `--moe-cache-mib 1024`)** on **`stew675/llama.cpp` `rdna-boosts r403`** (`22658f1`, rebased on upstream `81a22ceb7` with PR #33060 fused ops + PR #33053/#33063 compact FA + RDNA4 MoE/WMMA/KV-window kernels) → **69.7–75.2 tok/s** decode (even with thinking enabled; Prime anti-overthinking baked in), **13.75 GiB** active VRAM (**2.17 GiB free**), **4.5 s** cold start, **3/3 needles** at **119k tokens**.

---

## Benchmark Summary (RX 9070 XT 16 GB + 16 GB RAM)

All hill-climb decode numbers are medians over a fixed 6-prompt panel (Python LRU cache, TCP congestion control, 600-word story, B-tree vs LSM table, bash backup script, 1929 crash) at `temperature=0.6` with thinking off (`enable_thinking: false` for Qwen; `reasoning_effort: "none"` for Inkling), measured from server `usage` token counts.

| Metric | Qwen 3.8 27B Baseline (stock, no spec) | **Qwen 3.8 27B Tuned (`qwen38-27b`)** | Inkling 2 Mini Baseline (old fork, no spec) | **Inkling 2 Mini (`inkling2-mini`, `r403`)** |
|---|---:|---:|---:|---:|
| **Engine** | stock llama.cpp | `llama-frankenstein` (`r359 + J1–J7`) | old fork (no PR #33060) | **`stew675/llama.cpp` `rdna-boosts r403`** (`22658f1`) |
| **Short decode median** | 34.12 tok/s | **80.5 – 98.4 tok/s** (peaks **110.8**) | 35.66 tok/s | **69.7 tok/s** (thinking, peaks **75.2**, `2.17 GiB` active free) · **77.8 tok/s** (`-ncmoe 0`, `0.52 GiB` free) |
| **Long-ctx decode (100k–119k)** | 11.61 tok/s | **42.5 – 61.4 tok/s** (@100k) | — | **33.6 tok/s** (@119k w/ `--kv-window 32768`) |
| **Prefill @ ~4k / ~32k / ~100k+** | 1132 / 1087 / 701 | **1642 / 1401 / 946 tok/s** | 674 / 465 / 270 | **1097 / 924 / 635 tok/s** (upstream `q4_0` FA) |
| **Long-ctx TTFT (cold / warm)** | 132 s / — | **105.6 s cold / 3.0 s warm** (@100k) | 441.4 s / 1.4 s | **252.5 s cold** (@119k, compile w/ `q4_0-q4_0` FA to speed up) |
| **Needle retrieval (100k–119k)** | 3/3 | **3/3** (7/7 across 3 reps @100k) | 3/3 | **3/3** (@118,955 tok = 91% of 128k) |
| **VRAM (of 15.92 GiB)** | 14.80 GiB | **13.64 GiB** (`2.28 GiB` free) | 14.14 GiB | **13.75 GiB** active (`2.17 GiB` free; `14.48 GiB` startup peak) |
| **Cold startup (`-lm dio`)** | 8.2 s | **6.0 – 6.6 s** | 5.2 s | **4.0 – 4.5 s** |
| **Context window** | 131,072 | **131,072** (`32,768` VRAM + host spill) | 131,072 | **131,072** (`32,768` VRAM + host spill, main & draft) |

### Which Model Should You Run?
- **Qwen 3.8 27B (`switch-model qwen`, port `8081`)**: Fastest overall (80–110 tok/s decode, `13.64 GiB` VRAM / `2.28 GiB` free), lower factual hallucination, heavily accelerated by `rdna-boosts` + `llama-Frankenstein`.
- **Inkling 2 Mini Unbound v3 (`switch-model inkling`, port `8082`)**: Uncensored `IQ3_M` with Prime anti-overthinking baked in (**69.7–75.2 tok/s**, `13.75 GiB` active VRAM / `2.17 GiB` free) on `rdna-boosts r403` with `--kv-window 32768` + `--moe-cache-mib 1024`.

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
*(Tuned default uses `--kv-window 32768` + offloads only the 4 non-looped prelude layers `blk.0..3` with a 1024 MiB dynamic GPU MoE expert cache (`--moe-cache-mib 1024`), keeping the entire 3× recurrent loop (`blk.6..17`), coda (`blk.18..23`), `output.weight`, and DSpark on GPU → **69.7–75.2 tok/s** at **`13.75 GiB` active VRAM / `2.17 GiB` free**.)*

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
   - Selective `-ot token_embd\.weight=CPU,blk\.([0-5]|18|19|2[0-3])\.ffn_down_exps\.weight=CPU` + `-ncmoe 0 -ub 128 --spec-draft-n-ubatch 16` offloads only fast-on-CPU `Q5_0`/`IQ4_NL` `ffn_down_exps` on the 12 non-looped prelude/coda layers while keeping the entire 3× recurrent loop (`blk.6..17`), all slow-on-CPU `IQ3_S` `gate_up_exps`, `output.weight`, DSpark, and 128k KV on GPU → **59.8–62.3 tok/s** at **`13.89 GiB` VRAM (`2.03 GiB` free — zero OOMs)**.
   - *(Want max speed with less desktop headroom? Change `-ot` to `token_embd.weight=CPU` and `-ncmoe 1` for **72.9 tok/s** at `15.33 GiB` VRAM / `0.59 GiB` free.)*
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
