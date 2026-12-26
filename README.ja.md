[English](README.md) | **日本語**

# tatara

![tatara — Rust で鍛える将棋 NNUE](docs/tatara-hero.jpg)

**将棋の NNUE 評価関数を高速に学習する、Rust 製の学習器。**

tatara は、将棋の NNUE (Efficiently Updatable Neural Network) 評価関数を NVIDIA の GPU で学習する。学習器の本体、
データの読み込み、GPU を呼び出す処理は Rust で書かれている。GPU の kernel は、複数の処理を手作業で 1 つにまとめた
CUDA C++ で、NVCC でコンパイルして実行ファイルに埋め込む。

初めて使うときは、[セットアップ](docs/setup.ja.md)、[学習 Quickstart](docs/training-quickstart.ja.md) の順に進む。

*tatara (踏鞴) は、砂鉄から玉鋼を作る日本の伝統的な炉。データという原料から net を鍛え上げることになぞらえた。*

> **NVIDIA の GPU 専用。** どちらの GPU backend も NVIDIA CUDA を対象とし、ROCm / AMD には対応しない。AMD の GPU で
> 同様の将棋 NNUE を学習したいときは、CUDA と HIP の両方の backend を持つ上流の
> [bullet-shogi](https://github.com/SH11235/bullet-shogi) を参照。

## 学習の速さ

GPU の kernel を手作業でまとめることで、学習を**大幅に高速化**している。次の数値は、cuda-oxide backend を、上流の
CUDA C++ の学習器 [bullet-shogi](https://github.com/SH11235/bullet-shogi) と比べたものである。既定の backend も、
同じように kernel をまとめた設計を使っている ([GPU backend](#gpu-backend) を参照)。

**cuda-oxide と bullet-shogi の比較 (RTX 3080 Ti で実測)**: LayerStack では、計算結果が bit 単位で変わらない既定の経路でも
**+37%**、FP16 を使う option を加えると最大で **約 2.1 倍**になる。Simple (HalfKP `512x2-8-64`) では、既定の経路で約
**+20%**、`--all-optim` (FP16/TF32) で約 **+55%** になる。

**学習速度** (`--batch-size 65536`、単位は pos/s。fp32 → `--all-optim` (fp16/tf32))。`--all-optim` の効果は、メモリ帯域が
速さを決めやすい古い世代の GPU や、大きい net ほど大きい。

| arch / 構成 (feature) | RTX 5090 | RTX 3080 Ti |
|---|---|---|
| LayerStack `--ft-out 1536` (`halfka-hm-merged`) | 2.45M → 3.13M (+28%) | 0.99M → 1.59M (+61%) |
| LayerStack `--ft-out 768` (`halfka-hm-merged`) | 4.24M → 5.10M (+20%) | 2.05M → 2.97M (+45%) |
| Simple `256x2-32-32` (`halfkp`) | 11.29M → 13.37M (+18%) | 7.30M → 10.10M (+38%) |

`--all-optim` は数値の精度を下げる (FP16 / TF32) ため、棋力が変わることがあり、既定では無効になっている。LayerStack には
このほかに、`--gpu-fast-paths` をはじめとする、GPU の速い計算経路を使うための option がある。それぞれの option で何が
変わるかと、どれから試すとよいかは、[学習の高速化](docs/training-speed.ja.md)を参照。

計測に使ったコマンドは次のとおり。教師データと `progress.bin` のパスは環境に合わせて変え、`--all-optim` の有無で pos/s を
比べる。

```sh
# LayerStack (halfka-hm-merged, progress.bin が必要)
cargo run --release --bin nnue-train -- \
  --data /path/to/teacher.psv --progress-coeff /path/to/progress.bin \
  --feature-set halfka-hm-merged --batch-size 65536 --superbatches 8 [--all-optim] \
  layerstack --layerstack-head split-skip --ft-out {1536|768} --l1 {16|8} --l2 32

# HalfKP (simple, progress.bin は不要。simple では --win-rate-model が必須)
cargo run --release --bin nnue-train -- \
  --data /path/to/teacher.psv \
  --feature-set halfkp --batch-size 65536 --superbatches 8 [--all-optim] \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  simple --arch 256x2-32-32
```

simple の学習器で使える loss は win-rate-model だけである。通常の sigmoid loss では net の出力が centipawn の大きさに
収束し、int8 の出力層では表せないためである。上の `--wrm-*` の値を使うと、WRM は通常の sigmoid と同じになる。そのため、
`--scale`、各 `--wrm-*-scaling`、`--wrm-nnue2score` に同じ値を指定している。

### simple の net の `fv_scale`

`fv_scale` は書き出す net に記録する値で、エンジンが net の出力を centipawn に換算するときに使う。次の順で決まる。

1. `simple --fv-scale <N>` で指定した値
2. `--resume` の checkpoint (v9 以降) に保存された値
3. `--init-from` に渡した net の値
4. `round(127 × QB / --scale)`

`--fv-scale` を省略するときは、重みを読み込むかどうかにかかわらず、`--scale` と `--wrm-nnue2score` を同じ値にする必要が
ある。v9 以降の checkpoint には値が保存されるので、再開するときに `--fv-scale` を指定し直さなくてよい。v8 以前の
checkpoint から再開するときは指定し直す。指定しないと、`--scale` から計算した値に戻る。

`--scale` から計算した値は、学習のラベルを基準にした名目上の値で、対局で最も強くなる値とは限らない。対局で最適な値を
調べ、`--fv-scale` で net に書き込むか、エンジン側の option で指定する。

## 学習できる NNUE

ネットワークの構造を決める**アーキテクチャ** (サブコマンド) と、盤面を入力ベクトルに変換する方法を決める
**入力 feature set** (`--feature-set`) を、それぞれ独立に選ぶ。

### アーキテクチャ

| アーキテクチャ | サブコマンド | 構造 |
|---|---|---|
| **LayerStack** | `layerstack` | 局面を bucket に分け、bucket ごとに別の出力層を使う。Stockfish の LayerStacks と同じ考え方。FT 出力 `--ft-out` (既定 1536) → `--l1` (既定 16) → `--l2` (既定 32) |
| **Simple** | `simple` | bucket に分けない NNUE (FT → 隠れ層 2 つ → 1 つの出力)。層の次元は `--arch <l1>x2-<l2>-<l3>` で指定する (`l1` は FT 出力、`l2` と `l3` は隠れ層。既定は `256x2-32-32`)。活性化関数は crelu / screlu / pairwise |

LayerStack で局面の bucket を選ぶ方法は、`--bucket-mode` で指定する。

| `--bucket-mode` | bucket の選び方 | bucket 数 |
|---|---|---|
| `progresskpabs` (既定) | `progress.bin` の係数で推定した局面の進行度 | 1〜64 (既定 8) |
| `progresskpabsq16` | 同じ規則を Q16 の整数演算で計算する | 1〜64 (既定 8) |
| `kingrank9` | YaneuraOu の KingRank9。進行度の係数は使わない | 9 |
| `spec` | `--bucket-spec` で指定した玉の段と持ち駒の大駒。進行度の係数は使わない | 指定によって決まる (最大 64) |

### 入力 feature set

`--feature-set` で 5 種類から選ぶ (既定は `halfka-hm-merged`)。違いは、玉を特徴にどう含めるかである。

| `--feature-set` | 玉の扱い |
|---|---|
| `halfkp` | 玉を駒の特徴に含めない |
| `halfka-split` | 玉も含める。自玉と敵玉に別々の特徴を割り当てる |
| `halfka-merged` | 玉も含める。自玉と敵玉で同じ特徴を共有する |
| `halfka-hm-split` | `halfka-split` に加えて、玉が常に盤の片側に来るように左右を反転し、玉のマスを 81 から 45 に減らす |
| `halfka-hm-merged` (既定) | `halfka-merged` に、同じ左右反転を加える |

既定の `halfka-hm-merged` は、Stockfish の **HalfKAv2_hm** と同じ設計 (玉のマスの左右反転と、自玉・敵玉の特徴の共有) を
将棋に当てはめたもの。

LayerStack では、`--threat-profile` で Threat の特徴 (ある駒が別の駒に利きを付けている関係) を加えたり、`--effect-bucket`
で各特徴を EffectBucket ごとに分けたりできる。この 2 つは同時に使えない。

### 進行度の係数

LayerStack の bucket に使う進行度の係数 `progress.bin` は、別の実行ファイル `progress-kpabs-train` で作る
([用意のしかた](docs/progress-bin.ja.md))。局面の進行度を学習して出力の bucket に割り当てる手法は、
[nodchip 氏の記事](https://nodchip.hatenablog.com/entry/2026/02/04/000000)のアイデアに基づく。

## セットアップ

- **OS**: Linux に正式に対応している。Windows では WSL2 を使う。native Windows でも実験的に動く。macOS では GPU を使う
  crate をビルドできない
- **NVIDIA GPU**: [対応 GPU の一覧](docs/setup.ja.md#対応-gpu-の一覧)を参照
- **CUDA Toolkit 12.x** (NVCC を含む。12.9 で動作確認)
- **Rust nightly**: `rust-toolchain.toml` で固定していて、rustup が自動でインストールする

OS ごとのインストール、ビルド、動作確認は[セットアップ](docs/setup.ja.md)を、学習の始め方は
[学習 Quickstart](docs/training-quickstart.ja.md) を参照。

### GPU backend

| Cargo の feature | backend | 用途 |
|---|---|---|
| `native` (既定) | NVCC でビルドする CUDA C++ の kernel と、Rust の host runtime | 学習 |
| `oxide` | Rust から PTX を生成する [cuda-oxide](https://github.com/NVlabs/cuda-oxide) の backend | 既定の backend の数値と速さを確かめるための比較対象 |
| `oxide-parity` | 両方 | 1 つの実行ファイルで両者を比べる |

既定以外を使うときは `--no-default-features --features <名前>` を付ける。`oxide` と `oxide-parity` には、LLVM 21 以上、
Clang、`cargo-oxide` と、`bash scripts/build-kernels.sh` でビルドした kernel も必要になる。
[cuda-oxide のセットアップ](docs/setup.ja.md#任意-cuda-oxide-backend)と
[CUDA C++ backend のベンチマーク](docs/native-cuda-benchmark.ja.md) を参照。

## ドキュメント

**はじめに**

- [セットアップ](docs/setup.ja.md): OS ごとのインストール、ビルド、対応 GPU、CUDA Toolkit の探し方
- [学習 Quickstart](docs/training-quickstart.ja.md): アーキテクチャごとの学習例、主な option、停止と再開

**データの準備**

- [`progress.bin` の用意](docs/progress-bin.ja.md): LayerStack の bucket に使う進行度の係数の学習と、bucket の分布の確認
- [圧縮した PSV 教師](docs/compressed-teacher.ja.md): `psv-zstd` で PSV を `.psv.zst` に変換し、ディスクに展開せずに学習に使う

**学習の option**

- [学習の高速化](docs/training-speed.ja.md): 学習時間を短くする option と、試す順番、それぞれで変わること
- [学習スケジュール](docs/training-schedule.ja.md): 学習中の学習率 (`--lr-schedule`) と WDL lambda
  (`--wdl` / `--start-wdl` / `--end-wdl`) の変え方
- [WRM loss のチューニング](docs/wrm-loss-tuning.ja.md): `--win-rate-model` で使う勝率への変換と、その option
- [held-out validation](docs/held-out-validation.ja.md): `test_loss` / `test_acc` の有効化、検証用の局面の選び方、指標の読み方
- [Threat の部分幅](docs/partial-threat-width.ja.md): 駒の FT の幅を保ったまま Threat の重みだけを狭くする設定と、出力の形式
- [Dense QAT](docs/dense-qat.ja.md): LayerStack の全結合層を、推論のときと同じ整数の計算を通して学習する方法 (`--qat dense`)
- [FT の精度の診断](docs/precision-diagnostics.ja.md): 指定した step での、optimizer の moment を FP16 で保存したときの誤差と、
  FT の重みの変化の測定

**net の利用と変換**

- [tatara の net を YaneuraOu 形式に変換する](docs/net-to-yaneuraou.ja.md): `net_to_yo` の使い方、対応するアーキテクチャ、ファイルの構成
- [YaneuraOu の net を tatara 形式に変換する](docs/net-from-yaneuraou.ja.md): `net_from_yo` の使い方と、変換できない入力
- [Arch string](docs/arch-string.ja.md): 量子化した `.bin` のヘッダーにある、アーキテクチャを表す文字列と、読み込み時の照合

**ベンチマークと資料**

- [実データを使う学習速度のベンチマーク](docs/bench-pos.ja.md): `bench-pos` で、データの読み込みを含む学習速度を測る
- [CUDA C++ backend のベンチマーク](docs/native-cuda-benchmark.ja.md): `native-bench` で、メモリ上の固定データを使って GPU の速さを測る
- [学習器のビルド情報](docs/trainer-build-provenance.ja.md): どの commit とビルド設定で学習したかの確かめ方
- [Fused kernel catalog](docs/kernels/fused-pattern-catalog.md): GPU の各 kernel の役割 (日本語のみ)

## 学習した net の使い方

tatara が出力する量子化した `.bin` は、[rshogi](https://github.com/SH11235/rshogi) エンジンで読み込むための形式である。
`.bin` のヘッダーと、SCReLU / Pairwise の活性化関数はこのプロジェクト独自のものなので、YaneuraOu などほかの将棋エンジンで
そのまま読めるとは限らない。アーキテクチャによっては、エンジンの推論部に実装を加えないと読み込めない。

対応する LayerStack の net は、[`net_to_yo`](docs/net-to-yaneuraou.ja.md) で YaneuraOu 形式に、
[`net_from_yo`](docs/net-from-yaneuraou.ja.md) で tatara 形式に変換できる。

学習済みの参考 net は [GitHub Releases](https://github.com/SH11235/tatara/releases) に添付している。自分で net を学習するときは
[セットアップ](docs/setup.ja.md)を参照。

## 用語集

| 略語 | 意味 |
|---|---|
| **QAT** | Quantization-aware training。forward で量子化を行いながら学習し、量子化の影響を学習に反映させる方法 |
| **STE** | Straight-through estimator。丸めの処理を、代わりの勾配を使って逆伝播する方法 |
| **NNUE** | Efficiently Updatable Neural Network。将棋やチェスのエンジンで使われる軽量な評価関数 |
| **FT** | Feature Transformer。NNUE の疎な入力を密なベクトルに変換する層 |
| **LayerStack shared parameters** | bucket に依存しない共有の重み。`l1_shared_weight` と `l1_shared_bias` は L1 の共有項で、`--init-l1-shared` で初期化する。`--stack-shared-delta` を付けると、学習中の L2/L3 にも、0 で初期化した共有項を加える |
| **PSV** | PackedSfenValue。bullet-shogi に由来する学習データの形式 (1 局面 + score + WDL) |
| **DL** | Deep learning。dual-label の PSV で、探索による元の score と一緒に保存する、モデルから得た score のラベルを指す |
| **zstd / `.psv.zst`** | Zstandard 圧縮。`.psv.zst` の教師は、PSV を Zstandard の seekable format で保存したもの ([docs/compressed-teacher.ja.md](docs/compressed-teacher.ja.md)) |
| **XXH64** | 64 bit の xxHash。暗号用途ではない高速なチェックサム。`psv-zstd` が、圧縮した教師を元の PSV と照合するのに使う |
| **HCPE** | HuffmanCodedPosAndEval。局面、score、指し手、対局結果を 38 bytes に収めた、Apery / dlshogi の形式 |
| **KP / KP-abs** | 玉と駒の関係を表す King-Piece 相対特徴と、その絶対値版 (進行度・入玉の判定に使う) |
| **Q16** | 65536 倍 (小数部 16 bit) の固定小数点。`--bucket-mode progresskpabsq16` は、進行度の係数と bucket の境界をこの形で量子化する |
| **bucket** | 局面の分類。局面の段階や進行度などで分け、bucket ごとに別の出力層の重みを使う |
| **PSQT** | Piece-Square Table。駒の種類とマスの組ごとに値を持つ線形の評価テーブル。LayerStack の `--psqt` を付けると、bucket ごとの PSQT の出力を net の出力に加える。dense 層は駒の価値以外の要素を学習すればよくなる |
| **EffectBucket** | 元の各特徴を `base_index * NB + effect_bucket` に対応付けて増やす、feature set の拡張。arch string の `EffectBucket=<config>` に、bucket 数と、玉の特徴も分けるかどうかを記録する |
| **FT factorizer** | 玉の位置によらず共有する仮想の FT の行を、学習中だけ加える仕組み (LayerStack では**既定で有効**。`--no-ft-factorize` で無効にする)。仮想の各行は、1 種類の駒の配置について、玉の位置によらない成分を学習する。書き出すときに実際の行に足し込むので、`.bin` の形と推論は変わらない。nnue-pytorch の feature factorizer と同じ考え方で、同プロジェクトの既定の feature set `HalfKAv2_hm^` も factorizer を使っている。`--psqt` とも併用でき、PSQT にも同じ仮想の行が加わる。量子化した `.bin` には仮想の行が無いため、`--init-from` を使うと自動で無効になり、ログに表示される |
| **CReLU / SCReLU / Pairwise** | NNUE の活性化関数。CReLU は Clipped ReLU、SCReLU は Squared Clipped ReLU。Pairwise は前半と後半の要素ごとの積で、入力の次元が半分になる。`simple` では `--activation` で選ぶ |
| **RAdam / Ranger** | Rectified Adam / Ranger optimizer (Ranger は RAdam に lookahead を加えたもの) |
| **WRM** | Win-rate model loss (bullet の `--win-rate-model` に由来) |
| **WSD** | Warmup-stable-decay。学習率を最初に上げ、最大値で保ち、最後に下げるスケジュール (`--lr-schedule wsd`)。[docs/training-schedule.ja.md](docs/training-schedule.ja.md#warmup-stable-decaywsd) を参照 |
| **QA / QB / FV_SCALE** | 量子化に使う倍率。QA は FT の重みと bias の倍率 (`simple` では活性化関数で決まり、CReLU / Pairwise は 127、SCReLU は 255。LayerStack では既定が 127 で、`--ft-qa` で 255 にできる)。QB は dense 層の重みの倍率 (64)。FV_SCALE は net の出力を centipawn の評価値に戻すための値。`simple` では活性化後の出力が常に 127 倍なので、既定値は `round(127 × QB / 学習の scale)` になる。`--fv-scale` で上書きでき、省略したときは、v9 以降の resume 用 checkpoint、`--init-from` の net の順に値を引き継ぐ |
| **WDL** | Win/Draw/Loss。対局結果の目標値 (1.0 / 0.5 / 0.0)。WDL lambda の割合で教師の score と混ぜる。[docs/training-schedule.ja.md](docs/training-schedule.ja.md) を参照 |
| **WLD** | Win/Loss/Draw。`--wld-skip` で、学習の目標とする score と照らし合わせる対局結果 |
| **FNV-1a** | Fowler–Noll–Vo hash の 1a 版。暗号用途ではない単純なハッシュ。学習器は、resume 用の checkpoint に保存する、学習設定を識別する値に 64 bit 版を使う |
| **SHA-256** | 256 bit の値を出す SHA-2 のハッシュ。学習器は、進行度の係数ファイルの SHA-256 を `*.loader.json` に保存する。bucket ごとに局面を間引く学習を再開するとき、係数ファイルが変わっていないかを確かめるのに使う |
| **CV** | Coefficient of variation (変動係数)。標本標準偏差を平均で割った値。ベンチマークで run ごとのばらつきを % で表すのに使う |
| **SPRT** | Sequential Probability Ratio Test。2 つの net を対局させながら、棋力差を逐次検定する方法。学習した net の強さを確かめるのに使う |
| **superbatch** | bullet の用語。複数の batch をまとめた単位で、学習率と WDL のスケジュールはこの単位で進む |
| **PTX** | Parallel Thread Execution。NVIDIA GPU 向けの仮想の命令セット。CUDA C++ や Rust から PTX (`.ptx` のテキスト) を作り、CUDA driver が実行時に SASS (GPU の機械語) へコンパイルする。新しい世代の GPU でも動く (sm_80 向けの PTX は sm_86/89/90 でも動く)。[対応 GPU の一覧](docs/setup.ja.md#対応-gpu-の一覧)を参照 |
| **SASS** | NVIDIA GPU の世代ごとの機械語。CUDA driver が PTX から生成する。このリポジトリで直接扱うことはない |
| **sm_XX** | NVIDIA GPU の compute capability (例: sm_75 は Turing、sm_86 は Ampere の RTX 30xx)。PTX を生成するときの対象の指定に使う (`CUDA_OXIDE_TARGET=sm_86` など) |

## 関連リポジトリ

- [rshogi](https://github.com/SH11235/rshogi): ここで学習した NNUE を読み込んで対局する将棋エンジン
- [bullet](https://github.com/jw1912/bullet): 上流の NNUE 学習フレームワーク
- [bullet-shogi](https://github.com/SH11235/bullet-shogi): bullet の将棋向け fork
- [cuda-oxide](https://github.com/NVlabs/cuda-oxide): Rust から PTX を生成する rustc backend

## 開発の支援

[GitHub Sponsors](https://github.com/sponsors/SH11235) で開発を支援できる。「レシピ」の段で支援すると、評価関数の学習条件と対局結果をまとめた非公開リポジトリと、
NNUE Lab の[スポンサー向け実験記録](https://nnue-lab.sh11235.com/sponsor) (学習曲線と対局結果) を閲覧できる。

## ライセンス

MIT ([LICENSE](LICENSE) を参照)。bullet-shogi / bullet / cuda-oxide から取り込んだ範囲と、ライセンスの互換性は
[ATTRIBUTION.md](ATTRIBUTION.md) を参照。
