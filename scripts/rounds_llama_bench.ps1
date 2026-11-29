# llama-bench sweeps from rounds 1-5. Edit $bench and $m below for your machine.
# Disable "CUDA - Sysmem Fallback Policy" for llama-bench.exe before rounds 3-5 (see README).
$ErrorActionPreference = "Continue"
$bench = "F:\llama.cpp\llama-bench.exe"   # edit
$m     = "F:\path\to\Qwen3.8-27B-Q4_K_S.gguf"   # edit
$out   = ".\bench_out"
New-Item -ItemType Directory -Force $out | Out-Null

# Round 1: GPU layer sweep (default threads)
foreach ($n in 30,40,45,50,55,60,99) {
  "=== ngl $n ===" | Tee-Object -Append "$out\round1.txt"
  & $bench -m $m -ngl $n -fa 1 -p 512 -n 128 -r 3 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$out\round1.txt"
}

# Round 2/3: fine layer sweep x threads (round 3 = same with sysmem fallback disabled, -r 5)
& $bench -m $m -ngl 46,47,48,49 -t 8,10,12 -fa 1 -p 512 -n 128 -r 5 2>&1 | ForEach-Object { "$_" } | Tee-Object "$out\round3.txt"

# Round 4: force the MTP block (blk.64) to CPU and try more layers
foreach ($n in 49,50,51) {
  "=== ngl $n ot blk.64=CPU ===" | Tee-Object -Append "$out\round4.txt"
  & $bench -m $m -ngl $n -t 12 -ot "blk\.64\.=CPU" -fa 1 -p 512 -n 128 -r 5 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$out\round4.txt"
}

# Round 5: trade micro-batch size for GPU layers
$runs = @(@{ngl=48; ub=512}, @{ngl=49; ub=256}, @{ngl=50; ub=256}, @{ngl=50; ub=128}, @{ngl=51; ub=128})
foreach ($r in $runs) {
  "=== ngl $($r.ngl) ub $($r.ub) ===" | Tee-Object -Append "$out\round5.txt"
  & $bench -m $m -ngl $r.ngl -ub $r.ub -t 12 -fa 1 -p 512 -n 128 -r 5 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append "$out\round5.txt"
}
