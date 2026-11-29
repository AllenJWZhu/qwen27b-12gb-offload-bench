<#
Follow-up llama-bench probes for Qwen3.8-27B on 12 GB VRAM.
Run all default probes or pick specific ones:
  powershell -ExecutionPolicy Bypass -File scripts\bench_followup_llama.ps1
  powershell -ExecutionPolicy Bypass -File scripts\bench_followup_llama.ps1 -Tests batch_step,mmap_repack
  powershell -ExecutionPolicy Bypass -File scripts\bench_followup_llama.ps1 -Tests long_ctx
#>
param(
    [string[]]$Tests = @("batch_step", "mmap_repack", "layer_type", "vram_headroom"),
    [string]$Bench = "F:\llama.cpp\llama-bench.exe",               # edit or pass -Bench
    [string]$Model = "F:\path\to\Qwen3.8-27B-Q4_K_S.gguf",         # edit or pass -Model
    [string]$Out   = ".\bench_out\followup_llama"
)

$ErrorActionPreference = "Continue"
$Tests = @($Tests | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$bench = $Bench
$m     = $Model
$out   = $Out
New-Item -ItemType Directory -Force $out | Out-Null

# 16-core dual-CCD Zen 4 Windows mask (8 phys on CCD0 + 4 phys on CCD1).
# Set $pin = @('-t','12') on other CPU topologies.
$pin = @('-t', '12', '-C', '0x555555', '--cpu-strict', '1', '--poll', '100')

# Qwen3.8 / qwen35 (full_attention_interval = 4):
#   full-attention blocks (16): 3, 7, 11, ..., 63
#   first 17 Gated DeltaNet blocks: 0,1,2, 4,5,6, 8,9,10, 12,13,14, 16,17,18, 20,21
# Use -ngl 65 (= block_count) so all blocks are eligible for GPU while output.weight stays on CPU
# (using -ngl 99 forces GPU logits allocation and inflates the CUDA compute buffer from 525 to 1520 MiB).
$fullAttnRegex = '^blk\.(3|7|11|15|19|23|27|31|35|39|43|47|51|55|59|63)\.=CPU'
$delta17Regex  = '^blk\.(0|1|2|4|5|6|8|9|10|12|13|14|16|17|18|20|21)\.=CPU'
$delta21Regex  = '^blk\.(0|1|2|4|5|6|8|9|10|12|13|14|16|17|18|20|21|22|24|25|26)\.=CPU'

function Run-Bench {
    param([string]$Label, [string]$LogFile, [string[]]$BenchArgs)
    "=== $Label ===" | Tee-Object -Append -FilePath $LogFile
    & $bench @BenchArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append -FilePath $LogFile
}

# 1. Isolate CPU batch-size staircase (N = 1, 2, 3, 4, 5, 6, 8)
#    In llama-bench, ppN runs a single forward pass of N tokens -> ms_per_pass = N / (t/s) * 1000.
if ($Tests -contains "batch_step") {
    $log = Join-Path $out "batch_step.txt"
    Run-Bench "ngl44_ram_head_p1_to_8" $log (@('-m', $m, '-ngl', '44', '-fa', '1', '-p', '1,2,3,4,5,6,8', '-n', '0', '-r', '5') + $pin)
    Run-Bench "ngl38_vram_head_p1_to_8" $log (@('-m', $m, '-ngl', '38', '-ot', 'output\.weight=CUDA0', '-fa', '1', '-p', '1,2,3,4,5,6,8', '-n', '0', '-r', '5') + $pin)
}

# 2. Check whether disabling mmap unlocks / changes CPU_REPACK behavior on Windows (ABA order avoids cold page-cache bias)
if ($Tests -contains "mmap_repack") {
    $log = Join-Path $out "mmap_repack.txt"
    $help = (& $bench --help 2>&1 | Out-String)
    if ($help -match '(?m)\s-mmp\b|--mmap\b') {
        Run-Bench "mmap_1_0_1_aba" $log (@('-m', $m, '-ngl', '48', '-mmp', '1,0,1', '-fa', '1', '-p', '512', '-n', '128', '-r', '5') + $pin)
    } elseif ($help -match '(?m)\s-lm\b|--load-mode\b') {
        Run-Bench "load_mode_mmap_none_mmap_aba" $log (@('-m', $m, '-ngl', '48', '-lm', 'mmap,none,mmap', '-fa', '1', '-p', '512', '-n', '128', '-r', '5') + $pin)
    } else {
        "Could not detect -mmp or -lm flag in llama-bench --help; run llama-bench --help to check." | Tee-Object -Append -FilePath $log
    }
}

# 3. Compare contiguous CPU offload vs keeping all 16 full-attention layers on CPU vs all on GPU
if ($Tests -contains "layer_type") {
    $log = Join-Path $out "layer_type.txt"
    Run-Bench "ctrl_contiguous_ngl48" $log (@('-m', $m, '-ngl', '48', '-fa', '1', '-p', '512', '-n', '128', '-r', '5') + $pin)
    Run-Bench "all16_full_attn_on_cpu" $log (@('-m', $m, '-ngl', '65', '-ot', $fullAttnRegex, '-fa', '1', '-p', '512', '-n', '128', '-r', '5') + $pin)
    Run-Bench "deltanet17_on_cpu_all_full_attn_on_gpu" $log (@('-m', $m, '-ngl', '65', '-ot', $delta17Regex, '-fa', '1', '-p', '512', '-n', '128', '-r', '5') + $pin)
    Run-Bench "ctrl_contiguous_ngl48_end" $log (@('-m', $m, '-ngl', '48', '-fa', '1', '-p', '512', '-n', '128', '-r', '5') + $pin)
}

# 4. Probe extra VRAM headroom (e.g. after switching laptop display/DWM to integrated Radeon iGPU)
if ($Tests -contains "vram_headroom") {
    $log = Join-Path $out "vram_headroom.txt"
    foreach ($n in 48,49,50,51,52,53) {
        Run-Bench "ngl_${n}_ub512" $log (@('-m', $m, '-ngl', "$n", '-fa', '1', '-p', '512', '-n', '128', '-r', '5') + $pin)
    }
}

# 5. Optional opt-in probe: long-context decode (depth 8192) comparing contiguous vs full-attention on GPU
if ($Tests -contains "long_ctx") {
    $log = Join-Path $out "long_ctx_d8192.txt"
    Run-Bench "ctrl_contiguous_ngl44_d8192_q8kv" $log (@('-m', $m, '-ngl', '44', '-ctk', 'q8_0', '-ctv', 'q8_0', '-fa', '1', '-d', '8192', '-p', '0', '-n', '64', '-r', '3') + $pin)
    Run-Bench "all_full_attn_on_gpu_d8192_q8kv" $log (@('-m', $m, '-ngl', '65', '-ot', $delta21Regex, '-ctk', 'q8_0', '-ctv', 'q8_0', '-fa', '1', '-d', '8192', '-p', '0', '-n', '64', '-r', '3') + $pin)
}

"done (logs saved under $out)"
