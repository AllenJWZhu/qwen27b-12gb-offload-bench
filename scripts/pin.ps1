$ErrorActionPreference = "Continue"
Set-Location F:\llama.cpp   # edit: your llama.cpp folder
$m = "F:\path\to\Qwen3.8-27B-Q4_K_S.gguf"   # edit
$log = ".\round6_pin.txt"
"cpu: " + ((Get-CimInstance Win32_Processor | Select-Object -First 1 | ForEach-Object { "$($_.Name) cores=$($_.NumberOfCores) logical=$($_.NumberOfLogicalProcessors)" })) | Out-File $log -Encoding utf8
$runs = @(
  @{name="A_t12_default";            a=@('-t','12')},
  @{name="B_t8_ccd0_phys";           a=@('-t','8','-C','0x5555','--cpu-strict','1')},
  @{name="C_t12_phys_8+4";           a=@('-t','12','-C','0x555555','--cpu-strict','1')},
  @{name="D_t16_phys_all";           a=@('-t','16','-C','0x55555555','--cpu-strict','1')},
  @{name="E_t16_ccd0_smt";           a=@('-t','16','-C','0xFFFF','--cpu-strict','1')},
  @{name="F_t12_prio2";              a=@('-t','12','--prio','2')},
  @{name="G_t12_phys_8+4_poll100";   a=@('-t','12','-C','0x555555','--cpu-strict','1','--poll','100')},
  @{name="A2_t12_default_again";     a=@('-t','12')}
)
foreach ($r in $runs) {
  "=== $($r.name) ===" | Tee-Object -Append -FilePath $log
  $args2 = @('-m',$m,'-ngl','48','-fa','1','-p','512','-n','128','-r','5') + $r.a
  & .\llama-bench.exe @args2 2>&1 | ForEach-Object { "$_" } | Tee-Object -Append -FilePath $log
}
"done" | Tee-Object -Append -FilePath $log
