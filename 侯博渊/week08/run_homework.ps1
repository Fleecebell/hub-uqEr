# 作业一键复现：三条实验臂（AFQMC 基线 / LCQMC / BQ）+ 汇总
#
# 用法（在 code/ 下执行）：
#   .\week08\run_homework.ps1                           # 三臂并行（CPU 上约 30 分钟）
#   .\week08\run_homework.ps1 -Arms lcqmc                # 只跑一条
#   .\week08\run_homework.ps1 -LimitTrain 1000           # 缩预算快速验证流程
#
# 实现说明：用 .NET Process 而不是 Start-Process —— 后者在 -RedirectStandardOutput 时
# 拿不到 ExitCode（PowerShell 的已知行为），会让脚本把成功误判成失败。
# 这里不重定向：每个训练进程自己会把 stdout/stderr tee 到 outputs/logs/homework_<src>_console.log。
param(
    [string[]]$Arms = @("afqmc", "lcqmc", "bq"),
    [int]$LimitTrain = 6000,
    [int]$DevLimit = 2000,
    [int]$Epochs = 1,
    [int]$BatchSize = 32,
    [int]$MaxLength = 32,
    [int]$Threads = 3
)

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$logDir = Join-Path $root "outputs\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$master = Join-Path $logDir "_homework_master.log"

function Write-Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $master -Value $line -Encoding UTF8
    Write-Output $line
}

Write-Log ("================ 作业训练开始: " + ($Arms -join ", ") + " ================")
Write-Log ("预算: limit_train=$LimitTrain dev_limit=$DevLimit epochs=$Epochs batch=$BatchSize max_len=$MaxLength threads=$Threads")

$started = @()
foreach ($arm in $Arms) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "python"
    $psi.UseShellExecute = $false
    # 用 Arguments 字符串而不是 ArgumentList：后者只在 .NET Core/PS7 有，
    # 学生若在 Windows PowerShell 5.1 里执行会缺这个属性
    $psi.Arguments = "-u week08/train_transfer.py --src $arm --limit_train $LimitTrain " +
                     "--dev_limit $DevLimit --epochs $Epochs --batch_size $BatchSize " +
                     "--max_length $MaxLength --torch_threads $Threads"
    Write-Log "启动 $arm"
    $proc = [System.Diagnostics.Process]::Start($psi)
    $started += [pscustomobject]@{ Arm = $arm; Proc = $proc; Start = (Get-Date) }
}

foreach ($item in $started) {
    $item.Proc.WaitForExit()
    $secs = [int]((Get-Date) - $item.Start).TotalSeconds
    $code = $item.Proc.ExitCode
    Write-Log ("结束 " + $item.Arm + " : exit=" + $code + " 用时 " + $secs + "s")
}

Write-Log "================ 汇总 ================"
python week08/report.py
Write-Log "================ 全部结束 ================"
