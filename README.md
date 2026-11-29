# Running a 27B dense hybrid model on a 12 GB laptop GPU: a measured optimization log

This repository documents an end-to-end, measurement-driven attempt to make **Qwen3.8-27B (GGUF, ~4.5 bpw)** generate text as fast as possible on a gaming laptop whose GPU cannot hold the whole model. The work is done with stock `llama.cpp` on Windows. No custom kernels were written: every gain comes from finding the actual bottleneck and changing configuration accordingly.

**Headline results (same harness, same prompts, greedy decoding):**

| Stage | Decode speed | vs. start |
|---|---|---|
| `llama-bench`, naive offload (45 layers) | 6.82 tok/s | — |
| `llama-bench`, tuned (48 layers, fallback off, 12 pinned threads, poll) | 8.84 tok/s | +30% |
| `llama-server`, real translation workload, no speculation (44 layers) | 7.30 tok/s | — |
| `llama-server` + MTP speculative decoding, k=2 | 12.48 tok/s | +71% |
| `llama-server` + MTP k=3, LM head on GPU, `-ub 128` (42 layers) | 12.80 tok/s | +75% |

The two harnesses are **not** comparable with each other (see [Measurement notes](#measurement-notes)). The rows in this table come from different sessions, and session-to-session drift was measured at up to ~6%. Every claim in the sections below is made against an in-session control.

The most transferable finding is about speculative decoding under CPU offload: **the optimal draft length depends on where the most expensive draft-time operator lives.** With the 1 GB LM head in system RAM, each extra drafted token costs ~49 ms and k=2 is optimal. With the LM head moved to VRAM, the marginal draft costs ~4 ms and k=3 becomes optimal ([details](#8-what-a-drafted-token-actually-costs)).

---

## Contents

1. [Hardware and software](#1-hardware-and-software)
2. [The model, as the inference engine sees it](#2-the-model-as-the-inference-engine-sees-it)
3. [Roofline: what is the speed limit?](#3-roofline-what-is-the-speed-limit)
4. [Round 1–3: layer offload and the sysmem-fallback trap](#4-round-13-layer-offload-and-the-sysmem-fallback-trap)
5. [Round 4–5: what actually limits the last layers](#5-round-45-what-actually-limits-the-last-layers)
6. [MTP speculative decoding](#6-mtp-speculative-decoding)
7. [Combining tricks: LM head on GPU + smaller ubatch](#7-combining-tricks-lm-head-on-gpu--smaller-ubatch)
8. [What a drafted token actually costs](#8-what-a-drafted-token-actually-costs)
9. [CPU thread placement](#9-cpu-thread-placement)
10. [Recommended configuration](#10-recommended-configuration)
11. [Open questions](#11-open-questions)
12. [Things that did not help, or were not worth testing](#12-things-that-did-not-help-or-were-not-worth-testing)
13. [Future work](#13-future-work)
14. [Measurement notes](#measurement-notes)
15. [Reproducing](#reproducing)

---

## 1. Hardware and software

| Component | Detail |
|---|---|
| CPU | AMD Ryzen 9 8940HX: 16 cores / 32 threads, Zen 4, **two CCDs** |
| RAM | 64 GB DDR5-5200, dual channel: 5200 MT/s × 8 B × 2 = **83.2 GB/s theoretical** |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, **12 GB** (12199 MiB reported), compute capability 12.0 (Blackwell) |
| Storage | NVMe SSD (model loaded via mmap) |
| OS | Windows 11 |
| Inference | `llama.cpp` prebuilt Windows CUDA release, build `918fe468d (12843)`, CPU backend `ggml-cpu-zen4` |
| Power | AC power, OEM performance mode, background apps closed |

## 2. The model, as the inference engine sees it

Model: **Qwen3.8-27B**, GGUF quantized as `UD-DW-Q4_K_S` (15.62 GB / 14.54 GiB, 27.32 B params, `general.name = Qwen3.8-27B`, `general.architecture = qwen35` — which is why `llama-bench` prints `qwen35 27B`). The measured file is a community GGUF build of the official weights, with the same architecture, tensor shapes and quantization layout as other Qwen3.8-27B Q4_K_S builds. Speed depends only on these, so the results should transfer to any Qwen3.8-27B GGUF of similar size, including [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) `UD-Q4_K_S` (15.4 GB). Layer counts may shift by one or two because the file sizes differ slightly.

Read directly from the GGUF header with [`tools/gguf_inspect.py`](tools/gguf_inspect.py):

| Property | Value | Why it matters |
|---|---|---|
| `block_count` | 65 = **64 decoder blocks + 1 MTP (`nextn`) block** | The MTP block is only used for speculative decoding |
| `full_attention_interval` | 4 → **16 full-attention layers, 48 Gated DeltaNet (linear attention) layers** | KV cache grows only for 16 layers; the other 48 carry a fixed-size recurrent state |
| `embedding_length` | 5120 | Hidden state passed between devices is ~20 KB per token |
| Attention heads / KV heads | 24 / 4 | Small KV cache per token |
| Context length | 262,144 | |

Per-tensor sizes on disk, which equal the bytes read per decoded token:

| Tensor group | Size |
|---|---|
| `output.weight` (LM head, ~6.5 bpw, consistent with Q6_K) | **1.043 GB** |
| `token_embd.weight` | 0.546 GB (row lookup only, cheap) |
| One decoder block | 0.17–0.26 GB |
| MTP block (`blk.64`) | 0.351 GB |

`llama.cpp` offloads the **last** N blocks to the GPU. The LM head goes to the GPU only when every block does. So in every partial-offload configuration below, **the 1 GB LM head is read from system RAM on every token.**

## 3. Roofline: what is the speed limit?

Decoding one token at batch size 1 is a chain of matrix-vector products. Each weight is read once and used for one multiply-add. At ~4.5 bits per weight that is about **3.5 FLOP/byte**, far below the ridge point of either the CPU or the GPU. Decode is therefore memory-bandwidth bound:

```
t_token ≈ bytes_on_CPU / BW_DRAM + bytes_on_GPU / BW_VRAM   (the two parts run sequentially)
```

The two parts exchange only a ~20 KB hidden-state vector over PCIe per token, which is negligible.

For the best `llama-bench` configuration (`-ngl 48`: 47 decoder blocks on GPU; `blk.64` is counted in `block_count = 65` but ignored when speculation is off):

| Part | Bytes / token | Bandwidth | Time |
|---|---|---|---|
| CPU: blocks 0–16 (17 blocks) + LM head | 3.28 + 1.04 = **4.32 GB** | 83.2 GB/s (theoretical) | 52 ms |
| GPU: blocks 17–63 (47 decoder blocks) | **10.39 GB** | ~670 GB/s (spec-sheet value, not measured) | ~15.5 ms |
| **Hard ceiling** | | | **~68 ms → ~14.7 tok/s** |
| Realistic ceiling (~75% achievable DRAM bandwidth) | | | ~85–90 ms → **~11–12 tok/s** |

The measured 8.4–8.8 tok/s is **~58–60% of the hard ceiling** and ~75% of the realistic one. The remaining gap comes from intra-CPU thread-pool barriers across two CCDs (17 CPU blocks × ~8–10 ops per block, whereas the CPU↔GPU handoff itself happens only twice per token), recurrent-state updates in the DeltaNet layers, GPU kernel launch overheads, and real-world DDR5 efficiency below 75%. Only a small share of this—such as thread placement and polling in [Section 9](#9-cpu-thread-placement)—can be recovered through configuration alone.

Prefill (`pp`) processes many tokens per weight read (matrix-matrix products), so it is compute bound and an order of magnitude faster. In a translation-style workload almost all wall-clock time is decode.

## 4. Round 1–3: layer offload and the sysmem-fallback trap

**Round 1: sweep GPU layers** (`llama-bench -fa 1 -p 512 -n 128 -r 3`, default threads)

| `-ngl` | pp512 (tok/s) | tg128 (tok/s) |
|---|---|---|
| 30 | 440 | 4.60 |
| 40 | 502 | 5.47 |
| **45** | **548** | **6.82** |
| 50 | 64 | 5.86 |
| 55 | 61 | 2.77 |
| 60 | 72 | 2.12 |
| 99 (all) | 69 | 1.65 |

Above 45 layers nothing reports out-of-memory, yet prefill collapses 8× and decode keeps falling. The cause is the **NVIDIA driver's CUDA System Memory Fallback**, enabled by default on Windows. When VRAM runs out, allocations silently spill into system RAM and the **GPU** reads them over PCIe. PCIe bandwidth (low tens of GB/s on a laptop) is several times lower than the CPU's own DRAM bandwidth. A layer "on the GPU" but physically in system RAM is therefore **slower than the same layer on the CPU**. Every additional layer makes things worse, which is why `-ngl 99` is the slowest configuration of all.

**Round 2: fine sweep 45–49 × threads 8/12/16.** Results were non-monotonic: 46 layers spilled while 48 did not. GPU memory use does not depend on CPU thread count, so the spill boundary was being moved by **other processes' fluctuating VRAM use**. Near the boundary, sysmem fallback makes results non-reproducible.

**Fix for benchmarking:** NVIDIA Control Panel → Manage 3D settings → Program settings → add `llama-bench.exe` and `llama-server.exe` → *CUDA – Sysmem Fallback Policy* = **Prefer No Sysmem Fallback**. Running out of VRAM then fails loudly instead of silently slowing down.

**Round 3: same sweep with fallback disabled, 5 repetitions**

| `-ngl` | 8 threads | 10 threads | 12 threads |
|---|---|---|---|
| 46 | 7.78 | 7.97 | 8.11 ± 0.06 |
| 47 | 7.27 | 7.78 | 7.92 |
| **48** | 7.81 | 8.05 | **8.22 ± 0.15** |
| 49 | OOM | OOM | OOM |

Run-to-run noise dropped from ±1.1 tok/s to ±0.06–0.15. 48 layers with 12 threads became the reference configuration.

## 5. Round 4–5: what actually limits the last layers

**Hypothesis (round 4):** the 0.35 GB MTP block is the last block, so it is offloaded first and wastes VRAM in non-speculative runs. Forcing it to CPU (`-ot "blk\.64\.=CPU"`) should free room for 1–2 more real layers.

**Result:** 49, 50 and 51 layers all failed with the *same* error as before: allocating a **525 MiB compute buffer** after the weights had loaded. The hypothesis was wrong. `llama-server` logs later confirmed it: in non-speculative mode `llama.cpp` reports `model has unused tensor blk.64.nextn.* -- ignoring`. The MTP tensors were never occupying VRAM.

**What was actually binding** was the prefill compute buffer, whose size is set by the micro-batch (`-ub`):

| `-ub` | Compute buffer |
|---|---|
| 512 (default) | 525.00 MiB |
| 256 | 262.50 MiB |
| 128 | 131.25 MiB |

The buffer is exactly linear in micro-batch size, at 1.025 MiB per token.

**Round 5** traded ubatch for layers (12 threads, 5 reps, in-session control):

| Config | pp512 | tg128 |
|---|---|---|
| 48 layers, ub 512 (control) | 439 | 8.45 ± 0.10 |
| 49 layers, ub 256 | 270 | 8.52 ± 0.25 |
| **50 layers, ub 128** | 205 | **8.81 ± 0.10** (+4.3%) |
| 50/ub256, 51/ub128 | OOM | |

The decode gain of +4.3% for two extra layers matches the roofline model of ~0.2 GB less CPU traffic per layer. It costs half the prefill speed. For workloads where input and output have similar lengths this is roughly a wash.

## 6. MTP speculative decoding

Qwen3.8 ships a multi-token-prediction head, and this `llama.cpp` build supports it via `--spec-type draft-mtp`. The MTP head drafts k tokens, and the main model verifies all k+1 tokens in one batched forward pass, amortizing the main model's weight reads across the batch (though on CPU, verifying a small batch is still noticeably slower than batch size 1; see [Section 8](#8-what-a-drafted-token-actually-costs)). Under a memory-bound regime this is the lever that can **exceed the non-speculative ceiling**.

`llama-bench` cannot measure speculative decoding, so [`scripts/bench_spec.py`](scripts/bench_spec.py) drives `llama-server`:

- 5 original English passages (narrative, dialogue, technical instructions, casual, literary scene) translated to Simplified Chinese ([`scripts/prompts.json`](scripts/prompts.json)), ~110–130 output tokens each.
  The 5th passage in the published file is not the one used in the recorded runs. It is a different original literary passage of similar length and register, so per-passage numbers for prompt index 4 in `results/` refer to the original, unpublished text (and its text in `outputs.json` is replaced with an omission placeholder). Aggregate conclusions do not depend on that one passage.
- `temperature=0`, thinking disabled, `-c 8192 -np 1 -t 12 -fa on`
- Per-request `timings` from the server: decode speed, drafted tokens, accepted tokens
- Output text of every configuration is compared to the control as a correctness check

**Run 1 was invalid.** Fallback had only been disabled for `llama-bench.exe`. `llama-server` with an 8K context silently spilled: prefill fell to ~50 tok/s in the spec configurations and in `base_ngl48`. The lesson is that the fallback policy is per executable. It still showed the shape of the curve, with k=2 best and k=6 worse than no speculation.

**A startup OOM worth knowing about:** launching `llama-server` without `-np 1` failed while allocating a **412.82 MiB "rs cache"**. That is the recurrent-state cache of the 48 DeltaNet layers. It is **independent of context length but multiplied by the number of parallel slots**. For hybrid models, `-np 1` is not optional on a 12 GB card.

**Run 2 (clean, no spill: all prefill 138–160 tok/s):**

| Config | Decode (tok/s) | Draft acceptance | vs. same-layer baseline |
|---|---|---|---|
| base, 42 layers | 7.14 | — | — |
| MTP k=2, 42 layers | 11.80 | 65.5% | +65% |
| MTP k=3, 42 layers | 10.82 | 56.4% | +52% |
| base, 44 layers | 7.30 | — | — |
| **MTP k=2, 44 layers** | **12.21** | 65.9% | **+67%** |
| MTP k=3, 44 layers | 11.19 | 55.7% | +53% |
| base, LM head on GPU, 38 layers | 6.20 | — | — |
| MTP k=2, LM head on GPU, 38 layers | 10.26 | 65.9% | +65% |
| MTP k=3, LM head on GPU, 38 layers | 11.72 | 56.4% | **+89%** |

**Correctness:** under greedy decoding, speculative output should match non-speculative output exactly. In practice, every speculative configuration in run 1 matched its same-split control on 4 of 5 passages and diverged on the *same* passage. Non-speculative configurations also disagree with each other: in run 2, base 44 layers matched base 42 layers on only 2 of 5 passages. Changing the layer split, or verifying several tokens in one batch, changes floating-point reduction order between CPU and GPU kernels. That can flip a near-tie argmax and send greedy decoding down a different path. The pattern points to that cause rather than a correctness bug, but a token-level logit comparison at the divergence point would be needed to prove it.

## 7. Combining tricks: LM head on GPU + smaller ubatch

Run 3 combined both VRAM-freeing ideas, with an in-session control:

| Config | Prefill | Decode | Acceptance |
|---|---|---|---|
| MTP k=2, 44 layers (control) | 141 | 12.48 | 65.9% |
| MTP k=2, 46 layers, ub 128 | 99 | 11.34 | 66.6% |
| MTP k=2, 47 layers, ub 128 | OOM | | |
| MTP k=3, LM head on GPU, 40 layers, ub 128 | 109 | 11.52 | 56.5% |
| MTP k=4, LM head on GPU, 40 layers, ub 128 | 102 | 8.95 | 46.4% |
| MTP k=3, LM head on GPU, 41 layers, ub 128 | 117 | 11.95 | 56.0% |
| MTP k=4, LM head on GPU, 41 layers, ub 128 | 118 | 11.28 | 46.4% |
| **MTP k=3, LM head on GPU, 42 layers, ub 128** | 123 | **12.80** | 56.5% |
| MTP k=4, LM head on GPU, 42 layers, ub 128 | 117 | 11.28 | 46.2% |

The best configuration beats the control by **+2.6%**. The gain is consistent: it was faster on 4 of 5 passages and tied on 1, with output identical on 5 of 5. It costs 13% of prefill speed. For practical use the two are equivalent, and the simpler k=2 / 44-layer setup is recommended. k=4 was never better than k=3.

## 8. What a drafted token actually costs

A simple cycle model separates drafting from verification. Let `T1` be the non-speculative time per token at the same layer split. Each speculative cycle drafts k tokens and emits (accepted + 1) tokens, so

```
tokens_per_cycle = 1 + accepted / (drafted / k)
cycle_time       = tokens_per_cycle / measured_tok_per_s
overhead         = cycle_time − T1          (drafting + extra cost of verifying k+1 tokens)
```

| LM head location | T1 | k=2 overhead | k=3 overhead | Marginal cost of the 3rd draft |
|---|---|---|---|---|
| System RAM (44 layers) | 137.0 ms | 52.8 ms | 101.7 ms | **+48.9 ms** |
| VRAM (38 layers) | 161.3 ms | 64.6 ms | 68.4 ms | **+3.8 ms** |

Every drafted token passes through the 1 GB LM head. When that head lives in system RAM, each extra draft costs another ~1 GB DRAM read plus an extra logit row during verification, and k=2 is optimal. With the head in VRAM the marginal 3rd draft is nearly free and k=3 wins. With a 12 GB card, putting the head in VRAM costs ~5 decoder blocks of VRAM, which lowers T1. The two effects nearly cancel here (12.80 vs 12.48 tok/s).

Looking closer at the cycle times in runs 2 and 3 reveals two nonlinearities beyond LM-head placement:

- **Small-batch CPU verification is not free.** At k=2 (verify batch N=3), total cycle time is ~1.40× T1 regardless of where the LM head sits — and the overhead at 38 layers with the LM head in VRAM (+64.6 ms) is actually larger than at 44 layers with the LM head in RAM (+52.8 ms), because more decoder blocks run on CPU.
- **k=3 → k=4 hits a sharp step even with the LM head in VRAM.** In run 3, moving from k=3 (N=4) to k=4 (N=5) increased emitted tokens per cycle by +5.6% (2.70 → 2.85), which would have beaten k=3 if the marginal cost had stayed near +3.8 ms. Instead, cycle time jumped by **+28.8 ms** at 41 layers (224 → 253 ms, consistently across all 5 passages) and **+41.8 ms** at 42 layers (211 → 253 ms).

A direct `llama-bench` small-batch sweep (`-p 1,2,3,4,5,6,8 -n 0 -r 5`, [`results/llama-bench/round7_batch_step.txt`](results/llama-bench/round7_batch_step.txt)) confirms this is a **4-token CPU matmul microkernel tile boundary** (forward-pass latency `= N / (t/s) × 1000`):

| Batch `N` | `ngl 44` (RAM LM head) | `ngl 38` (VRAM LM head) | Pattern |
|---:|---:|---:|---|
| **1** | **138.3 ms** (7.23 t/s) | **170.9 ms** (5.85 t/s) | `N=1` GEMV path |
| 2 | 176.2 ms (11.35 t/s) | 235.6 ms (8.49 t/s) | Tile 1 plateau (`N ∈ {2,3,4}`) |
| 3 | 198.0 ms (15.15 t/s) | 246.3 ms (12.18 t/s) | Tile 1 plateau |
| **4** | **196.5 ms** (20.36 ± 0.85 t/s) | **238.1 ms** (16.80 ± 0.65 t/s) | **Faster & lower-variance than `N=3`** |
| **5** | **237.9 ms** (+41.4 ms) | **299.6 ms** (+61.5 ms) | **Spills to Tile 2 (`N ∈ {5,6,8}`)** |
| 6 | 254.6 ms (23.57 t/s) | 305.8 ms (19.62 t/s) | Tile 2 plateau |
| **8** | **239.5 ms** (33.40 ± 0.59 t/s) | **288.3 ms** (27.75 ± 1.10 t/s) | **Faster than both `N=5` and `N=6`** |

`N=4` (which is `k=3` verification) fills one 4-column CPU tile cleanly, explaining why `k=2 → k=3` was nearly free (+3.8 ms) with the LM head in VRAM while `k=3 → k=4` (`N=4 → 5`) jumped by +29–42 ms.

**Generalization:** in offloaded speculative decoding, the draft-length sweep should be done *per placement* (and checked against CPU batch-size thresholds). A k tuned on one split does not transfer to another.

Model caveats: the formula assumes every cycle drafts exactly k tokens (which holds in runs 2–3, where `gen_n − accepted − (drafted / k)` is exactly 1 per passage, i.e., no early stopping triggered). It lumps "drafting" and "extra verification cost" together.

## 9. CPU thread placement

`llama-bench`, 48 layers, 5 reps. The control was run at the start and end of the session (8.42 / 8.55, mean 8.49) to bound drift.

| Config | tg128 | vs. control |
|---|---|---|
| 12 threads, no pinning (control) | 8.49 | — |
| 8 threads pinned to CCD0 physical cores (`-C 0x5555`) | 7.84 | −7.6% |
| 12 threads pinned to physical cores, 8 on CCD0 + 4 on CCD1 (`-C 0x555555`) | 8.77 | +3.4% |
| 16 threads, all physical cores (`-C 0x55555555`) | 8.50 | 0% |
| 16 threads, CCD0 physical + SMT siblings (`-C 0xFFFF`) | 7.79 | −8.2% |
| 12 threads, `--prio 2` | 8.49 | 0% |
| **12 pinned physical threads + `--poll 100`** | **8.84** | **+4.2%** |

Masks assume Windows' usual numbering, where logical CPUs 2n and 2n+1 are the SMT pair of core n, and CCD0 = cores 0–7.

The initial hypothesis was that keeping all threads on one CCD would avoid cross-CCD barrier latency and help. **The opposite happened:** both single-CCD configurations were the slowest, with or without SMT. A plausible explanation is that each Zen 4 CCD reaches memory through its own Infinity Fabric link, and one link may not sustain the full dual-channel DDR5 bandwidth. For a bandwidth-bound workload, spreading across both CCDs matters more than barrier latency. This is a hypothesis: DRAM bandwidth per CCD was not measured directly.

## 10. Recommended configuration

For interactive EN→ZH translation on this machine:

```powershell
llama-server.exe -m <Qwen3.8-27B-Q4_K_S.gguf> `
  -ngl 44 -t 12 -fa on -c 16384 -ctk q8_0 -ctv q8_0 -np 1 --jinja `
  --spec-type draft-mtp --spec-draft-n-max 2
```

- `-ctk/-ctv q8_0` keeps a 16K context at roughly the VRAM footprint of the 8K f16 context used in the benchmarks. Drop to `-ngl 42` if it OOMs.
- **Why `-C 0x555555 --cpu-strict 1 --poll 100` is omitted here:** although it gained +4.2% in short `llama-bench` runs (Section 9, OEM performance mode), a follow-up `llama-server + MTP` test under Windows Balanced mode dropped from 12.76 to 11.67 tok/s (−8.5%), because `--poll 100` busy-spinning accelerated laptop thermal throttling after ~10 s. For sustained interactive use on a laptop, omit `--poll 100`, and only add `-C 0x555555 --cpu-strict 1` (specific to a 16-core dual-CCD Zen 4 Windows layout) after verifying it helps on your own power profile.
- Disable sysmem fallback for `llama-server.exe`, or VRAM pressure from other apps will silently degrade performance instead of erroring.

## 11. Open questions

These were observed but not explained. Contributions and hypotheses are welcome.

1. **Prefill dropped after disabling sysmem fallback.** With fallback enabled, non-spilling configurations reached 500–700 tok/s pp512. With fallback disabled, the same layer counts gave ~310 tok/s, and one 577 tok/s outlier. One hypothesis is that some prefill-path buffers, such as staging for CPU-resident weights during large-batch GPU compute, were previously able to live in system memory. This has not been verified.
2. **`-ub 128` at `ngl 46` made speculative decode slower (partially resolved).** MTP k=2 with 46 layers and `-ub 128` was 9% slower than 44 layers with the default ubatch on all 5 passages. A follow-up isolation test at fixed `-ngl 44` (`mtp2_ngl44_ub128` vs `mtp2_ngl44_ctrl`) matched or beat the default ubatch on passages 0–2 (176.5–176.9 ms/cycle vs 180.5–182.8 ms/cycle), ruling out `-ub 128` itself as inherently slower and pointing instead to VRAM-edge pressure near the `ngl 47` OOM boundary.
3. **Single-CCD slowdown.** Is the per-CCD memory bandwidth limit hypothesis correct? A per-CCD STREAM-style measurement would settle it.
4. **Prefix caching for hybrid models (confirmed for short prefixes).** `llama-server` logs confirmed that this build already reuses the system-prompt prefix across requests via recurrent-state checkpointing (`selected slot by LCP similarity, f_sim_best = 0.157, f_keep = 0.089`). Speedup and VRAM cost on multi-KB glossary prefixes remain to be measured.

## 12. Things that did not help, or were not worth testing

- **Moving the MTP block to CPU:** no effect, because it is never offloaded when speculation is off.
- **Higher process priority:** no effect.
- **SMT:** neutral to harmful.
- **Larger draft lengths (k ≥ 4):** acceptance falls to ~46% (adding only ~5.6% more tokens per cycle over k=3), while cycle time jumps sharply (+29–42 ms from k=3 to k=4 even with the LM head in VRAM).
- **Chunked prefill:** `llama.cpp` already processes prefill in `-ub`-sized chunks. With a single user and partial offload, *larger* chunks are faster because each DRAM pass over CPU-resident weights is amortized over more tokens (higher arithmetic intensity on CPU GEMM; CPU-resident weights are computed on the CPU rather than uploaded to the GPU). Chunking only pays off for multi-request serving.
- **KV-cache quantization for speed:** only 16 layers have a KV cache, so at the ~300-token prompts measured here it is tiny. Quantization is mainly useful for fitting longer contexts (at 16K+ tokens, it can also cut DRAM traffic for the few full-attention layers that remain on CPU).
- **Disabling `mmap` (`-lm none` / `--no-mmap`):** an initial `mmap → none` check looked faster only because of cold Windows page-cache faults; an ABA test (`mmap → none → mmap`: 189 → 278 → 299 tok/s pp512, 7.29 → 7.93 → 8.09 tok/s tg32) showed warm `mmap` slightly beats `--no-mmap`.
- **Aggressive draft early stopping (`--spec-draft-p-min 0.75` at k=3):** raised acceptance from 65.4% to 81.1% and cut average drafts to 1.39/cycle (−14.4 ms/cycle, ~24 ms saved per skipped draft), but lowered tokens/cycle (2.31 → 2.13) enough that net decode speed was unchanged.
- **Custom kernels:** the run is at ~75% of the realistic ceiling, and the remaining gap is mostly synchronization and scheduling, not kernel efficiency.

## 13. Future work

1. **Device-aware mixed quantization.** Bandwidth is the bottleneck only for CPU-resident tensors, so spend bits where they are cheap:
   - requantize the LM head from ~Q6_K to Q4_K, saving ~0.33 GB per token *and per drafted token*;
   - requantize the CPU-resident blocks to ~IQ3, saving ~0.8 GB per token;
   - keep GPU-resident blocks at Q4 or higher;
   - quantize from a high-precision source (Q8_0 / BF16) rather than re-quantizing Q4, and measure quality with `llama-perplexity --kl-divergence`.

   Expected decode gain is +10–20%.
2. **MoE comparison on the same hardware.** Qwen3.6-35B-A3B reads ~2 GB of weights per token instead of ~15 GB. It is expected to be 2–3× faster, with a quality trade-off to quantify on the same prompts.
3. **Cross-hardware sensitivity.** Test a server with a 24 GB GPU and multi-channel DDR5 to separate conclusions tied to laptop DRAM bandwidth from those tied to the method.
4. **Direct bandwidth measurement.** Replace the spec-sheet VRAM figure and the theoretical DRAM figure with measured values, and attribute the remaining ~40% gap more precisely, e.g. with Nsight Systems timelines.
5. **Acceptance on other text domains.** Draft acceptance, and hence the optimal k, is content-dependent.

## Measurement notes

- **Always include an in-session control.** The same configuration measured hours apart differed by up to 6% (8.22 vs 8.71 tok/s), most likely due to ambient temperature. Every table compares against a control from the same session.
- **The two harnesses differ.** `llama-bench` uses a tiny 640-token context and synthetic tokens. `llama-server` uses an 8K context, chat templating, real text and sampling overhead. Non-speculative decode was ~7.3 tok/s in `llama-server` vs ~8.2–8.8 in `llama-bench`. Do not mix numbers across them.
- **Watch prefill as a spill detector.** A sudden prefill collapse to ~50–70 tok/s was a reliable sign of sysmem fallback even when decode numbers looked plausible.
- **Sample size is small:** 5 passages and ~600 generated tokens per server configuration, single machine, greedy decoding. Treat differences under ~3% in the server runs as indicative rather than conclusive.
- **Windows PowerShell 5.1** shows native stderr as red `NativeCommandError` records when using `2>&1`, which is harmless. `Tee-Object` writes UTF-16, which is why the raw logs in `results/` were converted to UTF-8.

## Reproducing

```
scripts/
  rounds_llama_bench.ps1   # rounds 1–5 (llama-bench sweeps), one block per round
  pin.ps1                  # round 6, CPU thread placement
  bench_spec.py            # llama-server speculative-decoding harness (edit CONFIGS)
  bench_followup_llama.ps1 # follow-up llama-bench probes (batch_step, mmap_repack, layer_type, vram_headroom)
  bench_followup_spec.py   # follow-up llama-server ablations (ub128 isolation, pinned+MTP, p-min, no-mmap)
  prompts.json             # the 5 test passages
tools/
  gguf_inspect.py          # GGUF header + per-block tensor sizes, no dependencies
results/
  llama-bench/             # raw llama-bench output, rounds 1–7 (UTF-8)
  spec/run1, run2, run3    # results.csv + outputs.json per speculative run
```

1. Download a `llama.cpp` CUDA release and unzip it with the matching `cudart` package into one folder.
2. Disable **CUDA Sysmem Fallback** for `llama-bench.exe` and `llama-server.exe` (see [Round 1–3](#4-round-13-layer-offload-and-the-sysmem-fallback-trap)).
3. Edit the `llama.cpp` and model paths at the top of each script, close other GPU apps, plug in AC power.
4. Run `powershell -ExecutionPolicy Bypass -File scripts\rounds_llama_bench.ps1`, then `scripts\pin.ps1`, then `python scripts\bench_spec.py` (Python 3, standard library only).
5. Inspect any GGUF with `python tools/gguf_inspect.py <file.gguf>`.

The layer counts here are specific to a 12 GB card with a few hundred MB used by the desktop. Re-run the layer sweep on your machine first.
