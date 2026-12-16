# 予稿 PDF を生成（upLaTeX + dvipdfmx）
param(
    [string]$Main = "manuscript.tex"
)

$TexBin = "C:\texlive\2026\bin\windows"
if (-not (Test-Path "$TexBin\latexmk.exe")) {
    Write-Error "latexmk が見つかりません: $TexBin （TeX Live のパスを要確認）"
    exit 1
}

$env:Path = "$TexBin;" + $env:Path
Set-Location $PSScriptRoot

latexmk -cd @args $Main