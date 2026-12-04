# pr_demo.ps1 —— D10 的「PR 阻断演示」一键脚本
#
# 用法
#   .\pr_demo.ps1              造 PR（会 push）
#   .\pr_demo.ps1 -Cleanup     截完图、网页上 Close 之后清理
#
# 编码说明（踩过的坑）
#   本文件必须是「UTF-8 带 BOM + CRLF」：
#     · Windows PowerShell 5.1 见到 BOM 才按 UTF-8 读，否则按 GBK 读 → 中文乱码 → 解析失败
#     · here-string 在 LF-only 文件里会解析异常
#   python 代码已外置到 _demo_patch.py，本脚本里没有多行内嵌代码。

param(
    [switch]$Cleanup,
    [string]$Repo = "D:\Python\hanc-test",
    [string]$Branch = "demo/break-generation",
    [string]$Base = "master"
)

$ErrorActionPreference = "Stop"
Set-Location $Repo

function Say($m) { Write-Host "" ; Write-Host "=== $m ===" -ForegroundColor Cyan }
function Ok($m)  { Write-Host "  OK  $m" -ForegroundColor Green }
function Warn($m){ Write-Host "  !!  $m" -ForegroundColor Yellow }
function Die($m) { Write-Host "  XX  $m" -ForegroundColor Red; exit 1 }

# ---------------------------------------------------------------- 清理阶段
if ($Cleanup) {
    Say "清理 demo 分支"
    if ((git branch --show-current) -eq $Branch) { git checkout $Base }
    if (git branch --list $Branch) {
        git branch -D $Branch
        Ok "已删本地分支 $Branch"
    } else {
        Ok "本地分支已不在"
    }
    git push origin --delete $Branch 2>$null
    if ($LASTEXITCODE -eq 0) { Ok "已删远端分支 $Branch" }
    else { Warn "远端分支可能已不存在" }
    Write-Host ""
    Write-Host "如果 PR 还开着，去 GitHub 点「Close pull request」。" -ForegroundColor Yellow
    exit 0
}

# ---------------------------------------------------------------- 1. 前置检查
Say "1/4 前置检查"

$cur = git branch --show-current
if ($cur -ne $Base) { Die "当前在 $cur，请先切到 $Base" }
Ok "在 $Base 分支"

if (-not (Test-Path ".github/workflows/eval.yml")) { Die "缺少 .github/workflows/eval.yml" }
Ok "CI workflow 已就位"

if (-not (Test-Path "experiments/rag/rag.py")) { Die "缺少 experiments/rag/rag.py" }
Ok "找到 rag.py"

if (-not (Test-Path "_demo_patch.py")) { Die "缺少 _demo_patch.py（补丁脚本要一起拷过来）" }
Ok "找到补丁脚本"

$remote = git remote get-url origin 2>$null
if (-not $remote) { Die "没有 origin 远端" }
Ok "远端：$remote"

# ---------------------------------------------------------------- 2. 提交并推送
Say "2/4 提交并推送 $Base"

git add -A
$staged = git diff --cached --name-only
if ($staged) {
    git commit -m "chore: 补提交 D3-D6 遗留文件" | Out-Null
    Ok "已提交待跟踪文件"
} else {
    Ok "没有需要提交的内容"
}

git push -u origin $Base
if ($LASTEXITCODE -ne 0) { Die "push 失败：检查凭据或远端权限" }
Ok "已推送 $Base"

# ---------------------------------------------------------------- 3. 注入退化
Say "3/4 建分支并注入故障"

git checkout -B $Branch
Ok "已切到 $Branch"

uv run python _demo_patch.py
if ($LASTEXITCODE -ne 0) { Die "补丁失败" }
Ok "已注入截断"

git add experiments/rag/rag.py
git commit -m "demo: 把回答截断到 20 字，验证门禁能拦住生成退化" | Out-Null
Ok "已提交退化"

git push -u origin $Branch
if ($LASTEXITCODE -ne 0) { Die "push 失败" }
Ok "已推送 $Branch"

# ---------------------------------------------------------------- 4. 打印 PR 链接
Say "4/4 去开 PR（本机没装 gh，用网页）"

$slug = ($remote -replace "^https://github\.com/", "" -replace "\.git$", "")
$url  = "https://github.com/$slug/compare/$Base...$Branch?expand=1"

Write-Host ""
Write-Host "  打开这个链接，点「Create pull request」：" -ForegroundColor White
Write-Host "  $url" -ForegroundColor Cyan
Write-Host ""
Write-Host "  等 1-2 分钟，eval / quick 应该变红。" -ForegroundColor White
Write-Host ""
Write-Host "  === 要截的三张图 ===" -ForegroundColor Yellow
Write-Host "    1. PR 页面顶部的红叉（eval / quick 失败）"
Write-Host "    2. Actions 日志里 gate_check 的输出表"
Write-Host "    3. 页面底部 Artifacts，能下载 eval-pr-<sha>"
Write-Host ""
Write-Host "  预期日志片段：" -ForegroundColor Yellow
Write-Host "    | 通过条数（score >= 4） | 3 | 16 | x | 3/20 = 15% |"
Write-Host "    判定：阻断（触发硬门禁）"
Write-Host ""
Write-Host "  截完图后：" -ForegroundColor Yellow
Write-Host "    1) 网页上点 Close pull request（不要 merge）"
Write-Host "    2) .\pr_demo.ps1 -Cleanup"
