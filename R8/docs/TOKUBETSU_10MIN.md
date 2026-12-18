# 特別研究 10分発表スライド（正本）

## 正本ファイル

- **`R8/特別研究発表_10min.pptx`** が正本。レイアウト・文言は手直し済みの状態を維持する。
- 再生成スクリプトは **図 PNG の差し替えのみ**（既定）。スライド全体の組み直しは行わない。

## スライド15（主観・条件）

- 強度 **4 / 8 / 12**（読取実験と同じ。16は発表では使わない）
- 60 Hz ディスプレイ、視聴距離は読取時と同様
- 評価尺度 ITU-R BT.500（スライド右側）

## スライド16（主観と復号）

- **タイトル**: 主観評価と復号の比較
- **条件行**: 4画像・RGB埋め込み・強度 4/8/12
- **列見出し**: 主観評価 60 Hz／復号成功率（45–90 Hz・露光 1/125 s）
- **左図**: 4画像プール MOS（`mos_pooled_rgb_slide16.png`）
- **右図**: 4画像プール復号率・4手法いずれか（`decode_pooled_rgb_slide16.png`）

### 指標定義（スライド16・右図）

| 項目 | 定義 |
|---|---|
| プール | 画像4種を合算 |
| 強度 | 4 / 8 / 12 |
| 復号 | pair / accum / lockin / fourier の **いずれかで成功**（採用行ベース） |
| 母数 | 色×強度ごと **n=24**（4画像 × 45/60/90 Hz × 蛍光灯2、露光 1/125） |
| 主観 | 60 Hz、色×強度ごと **n=52**（4画像プール）、95% CI |

### 強度12の参考値（プール）

| ch | 成功数 |
|---|---|
| R | 13/24 |
| G | 18/24 |
| B | 13/24 |

## 図だけ更新する

集計や PNG をやり直したあと、正本 pptx の **16枚目の2枚の図だけ** 差し替える:

```powershell
python R8/subjective_eval/aggregate.py
python R8/subjective_eval/export_mos_pooled_fig.py
python R8/subjective_eval/export_decode_pooled_fig.py
python R8/subjective_eval/patch_tokubetsu_slide16.py
```

スクリプトは **スライド16の2枚の図だけ** を差し替える。文言・レイアウトは触らない。

## 関連スクリプト

| ファイル | 用途 |
|---|---|
| `R8/subjective_eval/export_mos_pooled_fig.py` | 左図 PNG |
| `R8/subjective_eval/export_decode_pooled_fig.py` | 右図 PNG |
| `R8/subjective_eval/patch_tokubetsu_slide16.py` | 正本への図貼り付け（16枚目・2図のみ） |