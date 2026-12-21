# 専攻科特別研究講演予稿（LaTeX）

`outline-ac.sty` と大学配布の `template-TeX.tex` に合わせた執筆環境です。

## ファイル

| ファイル | 用途 |
|---|---|
| `manuscript.tex` | **執筆用メイン**（最終発表予稿の草案。数値は `R8/analyze_code/out_mid_fast_0805`） |
| `template-TeX.tex` | 配布テンプレート＋書き方サンプル（参照用） |
| `outline-ac.sty` | 体裁スタイル（変更しない） |
| `figures/` | 図（PNG/PDF など） |
| `.latexmkrc` | `latexmk` 設定（upLaTeX → dvipdfmx → PDF） |
| `.build/` | ビルド中間ファイル（自動生成） |

## ビルド

TeX Live 2026（`C:\texlive\2026\bin\windows`）を想定しています。

```powershell
cd tex
.\build.ps1              # 1回ビルド
### 無理な場合
powershell -ExecutionPolicy Bypass -File .\build.ps1
.\build.ps1 -pvc         # 保存のたびに再ビルド
```

または:

```powershell
cd tex
latexmk manuscript.tex
```

成果物: `.build/manuscript.pdf`（`latexmk` の `-view=pdf` またはエクスプローラで開く）

## VS Code / Cursor（LaTeX Workshop）

ワークスペースの `.vscode/settings.json` で `tex/` をルートにして `manuscript.tex` をメインに設定しています。  
拡張機能 **LaTeX Workshop** を入れたうえで、ビルドレシピ「専攻科予稿 (uplatex)」を選ぶか、保存時ビルドを有効にしてください。

## 提出前チェック（テンプレートより）

- ページ数（学年どおり 2 / 4 or 6 ページ）
- マージン・2段組はスタイル任せ（手動変更は非推奨）
- `\program{...}` にプログラム No.
- PDF ファイル名: `AcMe専攻太郎.pdf` 形式

## 研究メモとの対応

実験・図の元データは主に `R8/` 以下（例: `R8/subjective_eval/results/`、`R8/docs/`）です。