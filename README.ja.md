[English](README.md) | **日本語**

# tatara

![tatara — Rust で鍛える将棋 NNUE](docs/tatara-hero.jpg)

**将棋の NNUE 評価関数を高速に学習できる、Rust 製の学習器です。**

tatara は、NVIDIA の GPU を使って将棋の NNUE (Efficiently Updatable Neural Network) 評価関数を学習します。学習器の本体、データの読み込み、GPU を呼び出す処理は Rust で書かれています。GPU の kernel は CUDA C++ で書かれており、複数の処理を手作業で 1 つにまとめたうえで、NVCC でコンパイルして実行ファイルに埋め込みます。

初めて使う場合は、[セットアップ](docs/setup.ja.md)、[学習 Quickstart](docs/training-quickstart.ja.md) の順に進めてください。

*tatara (踏鞴) は、砂鉄から玉鋼を作る日本の伝統的な炉のことです。データという原料から net を鍛え上げる姿になぞらえています。*

> **NVIDIA の GPU 専用です。** どちらの GPU backend も NVIDIA CUDA を対象としており、ROCm / AMD には対応していません。AMD の GPU で同様に将棋 NNUE を学習したい場合は、CUDA と HIP の両方の backend を備えた上流の [bullet-shogi](https://github.com/SH11235/bullet-shogi) を参照してください。

## 学習速度

GPU の kernel を手作業でまとめることで、学習を**大幅に高速化**しています。以下は、cuda-oxide backend と上流の CUDA C++ 製学習器 [bullet-shogi](https://github.com/SH11235/bullet-shogi) を比較した結果です。既定の backend でも、同様に kernel をまとめた設計を採用しています ([GPU backend](#gpu-backend) を参照してください)。

**cuda-oxide と bullet-shogi の比較 (RTX 3080 Ti で実測)**: LayerStack では、計算結果が bit 単位で変わらない既定の経路でも **+37%** 速くなり、FP16 を使う option を加えると最大で **約 2.1 倍**になります。Simple (HalfKP `512x2-8-64`) では、既定の経路で約 **+20%**、`--all-optim` (FP16/TF32) を有効にすると約 **+55%** 速くなります。

以下は `--batch-size 65536` で計測した学習速度です (単位は pos/s、表記は fp32 → `--all-optim` (fp16/tf32))。`--all-optim` の効果は、メモリ帯域がボトルネックになりやすい古い世代の GPU や、規模の大きい net ほど大きくなります。

| arch / 構成 (feature) | RTX 5090 | RTX 3080 Ti |
|---|---|---|
| LayerStack `--ft-out 1536` (`halfka-hm-merged`) | 2.45M → 3.13M (+28%) | 0.99M → 1.59M (+61%) |
| LayerStack `--ft-out 768` (`halfka-hm-merged`) | 4.24M → 5.10M (+20%) | 2.05M → 2.97M (+45%) |
| Simple `256x2-32-32` (`halfkp`) | 11.29M → 13.37M (+18%) | 7.30M → 10.10M (+38%) |

`--all-optim` は数値の精度を下げる (FP16 / TF32) ため、棋力が変わることがあります。そのため、既定では無効になっています。LayerStack にはこのほかにも、`--gpu-fast-paths` をはじめとして GPU の高速な計算経路を使うための option が用意されています。各 option で何が変わるかや、どれから試すとよいかについては、[学習の高速化](docs/training-speed.ja.md)を参照してください。

計測に使ったコマンドは次のとおりです。教師データと `progress.bin` のパスは環境に合わせて書き換え、`--all-optim` の有無で pos/s を比べます。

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

simple の学習器で使える loss は win-rate-model だけです。通常の sigmoid loss を使うと net の出力が centipawn 相当の大きさに収束してしまい、int8 の出力層では表現できないためです。上記の `--wrm-*` の値を指定すると、WRM は通常の sigmoid と同じになります。そのため、`--scale`、各 `--wrm-*-scaling`、`--wrm-nnue2score` に同じ値を指定しています。

### simple 用 net の `fv_scale`

`fv_scale` は書き出す net に記録される値で、エンジンが net の出力を centipawn に換算するときに使います。値は次の順で決まります。

1. `simple --fv-scale <N>` で指定した値
2. `--resume` の checkpoint (v9 以降) に保存された値
3. `--init-from` に渡した net の値
4. `round(127 × QB / --scale)`

`--fv-scale` を省略する場合は、重みを読み込むかどうかにかかわらず、`--scale` と `--wrm-nnue2score` に同じ値を指定する必要があります。v9 以降の checkpoint にはこの値が保存されているため、学習を再開するときに `--fv-scale` を指定し直す必要はありません。一方、v8 以前の checkpoint から再開する場合は再度指定してください。指定しないと、`--scale` から計算した値に戻ります。

`--scale` から計算した値は学習ラベルを基準にした名目上の値であり、対局で最も強くなる値とは限りません。対局で最適な値を調べたうえで、`--fv-scale` で net に書き込むか、エンジン側の option で指定してください。

## 学習できる NNUE

ネットワーク構造を決める**アーキテクチャ** (サブコマンド) と、盤面を入力ベクトルに変換する方法を決める**入力 feature set** (`--feature-set`) は、それぞれ独立して選べます。

### アーキテクチャ

| アーキテクチャ | サブコマンド | 構造 |
|---|---|---|
| **LayerStack** | `layerstack` | 局面を bucket に分け、bucket ごとに別の出力層を使う構造 (Stockfish の LayerStacks と同じ考え方)。FT 出力 `--ft-out` (既定 1536) → `--l1` (既定 16) → `--l2` (既定 32) |
| **Simple** | `simple` | bucket に分けない NNUE (FT → 隠れ層 2 つ → 出力 1 つ)。層の次元は `--arch <l1>x2-<l2>-<l3>` で指定 (`l1` は FT 出力、`l2` と `l3` は隠れ層、既定は `256x2-32-32`)。活性化関数は crelu / screlu / pairwise |

LayerStack で局面の bucket を選ぶ方法は、`--bucket-mode` で指定します。

| `--bucket-mode` | bucket の選び方 | bucket 数 |
|---|---|---|
| `progresskpabs` (既定) | `progress.bin` の係数で推定した局面の進行度 | 1〜64 (既定 8) |
| `progresskpabsq16` | 同じ規則を Q16 の整数演算で計算 | 1〜64 (既定 8) |
| `kingrank9` | YaneuraOu の KingRank9 (進行度の係数は使わない) | 9 |
| `spec` | `--bucket-spec` で指定した玉の段と持ち駒の大駒 (進行度の係数は使わない) | 指定によって決まる (最大 64) |

### 入力 feature set

`--feature-set` では 5 種類の中から選択します (既定は `halfka-hm-merged`)。それぞれの違いは、玉を特徴にどう含めるかです。

| `--feature-set` | 玉の扱い |
|---|---|
| `halfkp` | 玉を駒の特徴に含めない |
| `halfka-split` | 玉も含め、自玉と敵玉に別々の特徴を割り当てる |
| `halfka-merged` | 玉も含め、自玉と敵玉で同じ特徴を共有する |
| `halfka-hm-split` | `halfka-split` に加え、玉が常に盤の片側に来るよう左右を反転し、玉のマスを 81 から 45 に減らす |
| `halfka-hm-merged` (既定) | `halfka-merged` に同じ左右反転を加える |

既定の `halfka-hm-merged` は、Stockfish の **HalfKAv2_hm** と同じ設計 (玉のマスの左右反転と、自玉・敵玉の特徴の共有) を将棋に当てはめたものです。

LayerStack では、`--threat-profile` で Threat の特徴 (ある駒が別の駒に利きを付けている関係) を加えたり、`--effect-bucket` で各特徴を EffectBucket ごとに分けたりできます。なお、この 2 つは同時に使えません。

### 進行度の係数

LayerStack の bucket に使う進行度の係数 `progress.bin` は、別の実行ファイル `progress-kpabs-train` で作成します (手順は [用意のしかた](docs/progress-bin.ja.md) を参照してください)。局面の進行度を学習して出力の bucket に割り当てる手法は、[nodchip 氏の記事](https://nodchip.hatenablog.com/entry/2026/02/04/000000)のアイデアに基づいています。

## セットアップ

- **OS**: Linux に正式対応しています。Windows では WSL2 を使います (native Windows でも実験的に動作します)。macOS では GPU を使う crate をビルドできません。
- **NVIDIA GPU**: [対応 GPU の一覧](docs/setup.ja.md#対応-gpu-の一覧)を参照してください。
- **CUDA Toolkit 12.x** (NVCC を含む。12.9 で動作確認済み)
- **Rust nightly**: `rust-toolchain.toml` でバージョンが固定されており、rustup が自動でインストールします。

OS ごとのインストール、ビルド、動作確認については[セットアップ](docs/setup.ja.md)を、学習の始め方については[学習 Quickstart](docs/training-quickstart.ja.md) を参照してください。

### GPU backend

| Cargo の feature | backend | 用途 |
|---|---|---|
| `native` (既定) | NVCC でビルドする CUDA C++ の kernel と Rust の host runtime | 学習 |
| `oxide` | Rust から PTX を生成する [cuda-oxide](https://github.com/NVlabs/cuda-oxide) の backend | 既定の backend の数値と速度を確認するための比較対象 |
| `oxide-parity` | 両方 | 1 つの実行ファイルで両者を比較 |

既定以外の backend を使う場合は、`--no-default-features --features <名前>` を指定します。なお、`oxide` と `oxide-parity` を使うには、LLVM 21 以上、Clang、`cargo-oxide` に加えて、`bash scripts/build-kernels.sh` でビルドした kernel も必要になります。詳しくは[cuda-oxide のセットアップ](docs/setup.ja.md#任意-cuda-oxide-backend)と[CUDA C++ backend のベンチマーク](docs/native-cuda-benchmark.ja.md)を参照してください。

## ドキュメント

**はじめに**

- [セットアップ](docs/setup.ja.md): OS ごとのインストールとビルド、対応 GPU、CUDA Toolkit の探し方
- [学習 Quickstart](docs/training-quickstart.ja.md): アーキテクチャごとの学習例、主なオプション、学習の停止と再開

**データの準備**

- [`progress.bin` の用意](docs/progress-bin.ja.md): LayerStack の bucket に使う進行度係数の学習と、bucket 分布の確認
- [圧縮した PSV 教師データ](docs/compressed-teacher.ja.md): `psv-zstd` で PSV を `.psv.zst` に変換し、ディスクに展開せず学習に使う方法

**学習オプション**

- [学習の高速化](docs/training-speed.ja.md): 学習時間を短縮するオプション、試す順番、それぞれで変わる点
- [学習スケジュール](docs/training-schedule.ja.md): 学習率 (`--lr-schedule`) と WDL lambda (`--wdl` / `--start-wdl` / `--end-wdl`) を学習中に変化させる方法
- [WRM loss のチューニング](docs/wrm-loss-tuning.ja.md): `--win-rate-model` で用いる勝率変換と関連オプション
- [held-out validation](docs/held-out-validation.ja.md): `test_loss` / `test_acc` の有効化、検証用局面の選び方、指標の読み方
- [Threat の部分幅](docs/partial-threat-width.ja.md): 駒の FT 幅を保ったまま Threat の重みだけを狭くする設定と出力形式
- [Dense QAT](docs/dense-qat.ja.md): LayerStack の全結合層を、推論時と同じ整数演算で学習する方法 (`--qat dense`)
- [FT の精度診断](docs/precision-diagnostics.ja.md): 指定した step において、optimizer の moment を FP16 で保存した際の誤差と FT の重みの変化を測定する方法

**net の利用と変換**

- [tatara の net を YaneuraOu 形式に変換する](docs/net-to-yaneuraou.ja.md): `net_to_yo` の使い方、対応アーキテクチャ、ファイル構成
- [YaneuraOu の net を tatara 形式に変換する](docs/net-from-yaneuraou.ja.md): `net_from_yo` の使い方と変換できない入力
- [Arch string](docs/arch-string.ja.md): 量子化済み `.bin` のヘッダーに含まれるアーキテクチャ文字列と、読み込み時の照合

**ベンチマークと資料**

- [実データによる学習速度ベンチマーク](docs/bench-pos.ja.md): `bench-pos` を使い、データ読み込みを含めた学習速度を計測する方法
- [CUDA C++ backend のベンチマーク](docs/native-cuda-benchmark.ja.md): `native-bench` を使い、メモリ上の固定データで GPU の処理速度を計測する方法
- [学習器のビルド情報](docs/trainer-build-provenance.ja.md): どの commit とビルド設定で学習したかを確認する方法
- [Fused kernel catalog](docs/kernels/fused-pattern-catalog.md): GPU の各 kernel の役割 (日本語のみ)

## 学習済み net の使い方

tatara が出力する量子化済みの `.bin` は、[rshogi](https://github.com/SH11235/rshogi) エンジンで読み込むための形式です。`.bin` のヘッダーや、SCReLU / Pairwise の活性化関数はこのプロジェクト独自の仕様のため、YaneuraOu など他の将棋エンジンでそのまま読み込めるとは限りません。アーキテクチャによっては、エンジン側の推論部に実装を追加しないと読み込めません。

対応する LayerStack の net は、[`net_to_yo`](docs/net-to-yaneuraou.ja.md) で YaneuraOu 形式に、[`net_from_yo`](docs/net-from-yaneuraou.ja.md) で tatara 形式に変換できます。

学習済みの参考 net は [GitHub Releases](https://github.com/SH11235/tatara/releases) に添付しています。自分で net を学習する場合は、[セットアップ](docs/setup.ja.md)を参照してください。

## 用語集

| 略語 | 意味 |
|---|---|
| **QAT** | Quantization-aware training。forward で量子化を行いながら学習し、量子化の影響を反映させる手法 |
| **STE** | Straight-through estimator。丸め処理の逆伝播を、代替の勾配を用いて行う手法 |
| **NNUE** | Efficiently Updatable Neural Network。将棋やチェスのエンジンで使われる軽量な評価関数 |
| **FT** | Feature Transformer。NNUE の疎な入力を密なベクトルに変換する層 |
| **LayerStack shared parameters** | bucket に依存しない共有パラメータです。`l1_shared_weight` と `l1_shared_bias` は L1 の共有項で、`--init-l1-shared` で初期化します。`--stack-shared-delta` を指定すると、学習中の L2/L3 にも 0 で初期化した共有項を加えます。 |
| **PSV** | PackedSfenValue。bullet-shogi に由来する学習データ形式 (1 局面 + score + WDL) |
| **DL** | Deep learning。dual-label の PSV において、探索による元の score と併せて保存する、モデルから得た score のラベルを指します。 |
| **zstd / `.psv.zst`** | Zstandard 圧縮。`.psv.zst` の教師データは、PSV を Zstandard の seekable format で保存したものです ([docs/compressed-teacher.ja.md](docs/compressed-teacher.ja.md))。 |
| **XXH64** | 64 bit の xxHash。暗号用途ではない高速なチェックサムで、`psv-zstd` が圧縮した教師データと元の PSV を照合するのに使います。 |
| **HCPE** | HuffmanCodedPosAndEval。局面、score、指し手、対局結果を 38 bytes に収めた Apery / dlshogi の形式 |
| **KP / KP-abs** | 玉と駒の関係を表す King-Piece 相対特徴と、その絶対値版 (進行度や入玉の判定に使用) |
| **Q16** | 65536 倍 (小数部 16 bit) の固定小数点です。`--bucket-mode progresskpabsq16` では、進行度の係数と bucket の境界をこの形式で量子化します。 |
| **bucket** | 局面の分類。段階や進行度などで局面を分け、bucket ごとに別の出力層の重みを使います。 |
| **PSQT** | Piece-Square Table。駒の種類とマスの組み合わせごとに値を持つ線形の評価テーブルです。LayerStack で `--psqt` を指定すると、bucket ごとの PSQT の出力を net の出力に加えるため、dense 層は駒の価値以外の要素を学習するだけでよくなります。 |
| **EffectBucket** | 元の各特徴を `base_index * NB + effect_bucket` に対応付けて増やす feature set の拡張です。arch string の `EffectBucket=<config>` に、bucket 数と、玉の特徴も分けるかどうかを記録します。 |
| **FT factorizer** | 玉の位置によらず共有する FT の仮想行を、学習中だけ加える仕組みです (LayerStack では**既定で有効**で、`--no-ft-factorize` で無効にできます)。各仮想行は、1 種類の駒の配置について玉の位置によらない成分を学習します。書き出し時に実際の行へ足し込むため、`.bin` の形式と推論は変わりません。nnue-pytorch の feature factorizer と同じ考え方で、同プロジェクトの既定 feature set `HalfKAv2_hm^` でも factorizer が使われています。`--psqt` とも併用でき、PSQT にも同じ仮想行が加わります。量子化済みの `.bin` には仮想行が無いため、`--init-from` を使うと自動で無効になり、その旨がログに表示されます。 |
| **CReLU / SCReLU / Pairwise** | NNUE の活性化関数です。CReLU は Clipped ReLU、SCReLU は Squared Clipped ReLU を指します。Pairwise は前半と後半の要素ごとの積をとる処理で、入力の次元が半分になります。`simple` では `--activation` で選択します。 |
| **RAdam / Ranger** | Rectified Adam / Ranger optimizer (Ranger は RAdam に lookahead を加えたもの) |
| **WRM** | Win-rate model loss (bullet の `--win-rate-model` に由来) |
| **WSD** | Warmup-stable-decay。学習率を最初に上げ、最大値で維持し、最後に下げるスケジュールです (`--lr-schedule wsd`)。詳しくは [docs/training-schedule.ja.md](docs/training-schedule.ja.md#warmup-stable-decaywsd) を参照してください。 |
| **QA / QB / FV_SCALE** | 量子化に使う倍率です。QA は FT の重みと bias の倍率です (`simple` では活性化関数によって決まり、CReLU / Pairwise は 127、SCReLU は 255。LayerStack では既定が 127 で、`--ft-qa` で 255 に変更できます)。QB は dense 層の重みの倍率 (64) です。FV_SCALE は net の出力を centipawn の評価値に戻すための値です。`simple` では活性化後の出力が常に 127 倍になるため、既定値は `round(127 × QB / 学習の scale)` になります。`--fv-scale` で上書きでき、省略した場合は、v9 以降の resume 用 checkpoint、`--init-from` の net の順に値を引き継ぎます。 |
| **WDL** | Win/Draw/Loss。対局結果の目標値 (1.0 / 0.5 / 0.0) です。WDL lambda の割合で教師の score と混ぜ合わせます。詳しくは [docs/training-schedule.ja.md](docs/training-schedule.ja.md) を参照してください。 |
| **WLD** | Win/Loss/Draw。`--wld-skip` で学習目標の score と照合する対局結果 |
| **FNV-1a** | Fowler–Noll–Vo hash の 1a 版で、暗号用途ではない単純なハッシュです。学習器では、resume 用 checkpoint に保存する学習設定の識別値として 64 bit 版を使います。 |
| **SHA-256** | 256 bit のハッシュ値を生成する SHA-2 のハッシュです。学習器は進行度係数ファイルの SHA-256 を `*.loader.json` に保存し、bucket ごとに局面を間引く学習を再開する際、係数ファイルが変更されていないかを確認するために使います。 |
| **CV** | Coefficient of variation (変動係数)。標本標準偏差を平均で割った値で、ベンチマークで run ごとのばらつきを % で表すのに使います。 |
| **SPRT** | Sequential Probability Ratio Test。2 つの net を対局させながら棋力差を逐次検定する手法で、学習した net の強さを確かめるのに使います。 |
| **superbatch** | bullet の用語。複数の batch をまとめた単位で、学習率と WDL のスケジュールはこの単位で進みます。 |
| **PTX** | Parallel Thread Execution。NVIDIA GPU 向けの仮想命令セットです。CUDA C++ や Rust から PTX (`.ptx` のテキスト) を生成し、実行時に CUDA driver が SASS (GPU の機械語) へコンパイルします。新しい世代の GPU でも動作します (sm_80 向けの PTX は sm_86/89/90 でも動作します)。詳しくは [対応 GPU の一覧](docs/setup.ja.md#対応-gpu-の一覧) を参照してください。 |
| **SASS** | NVIDIA GPU の世代ごとの機械語です。CUDA driver が PTX から生成します。このリポジトリで直接扱うことはありません。 |
| **sm_XX** | NVIDIA GPU の compute capability です (例: sm_75 は Turing、sm_86 は Ampere の RTX 30xx)。PTX を生成するときの対象指定に使います (`CUDA_OXIDE_TARGET=sm_86` など)。 |

## 関連リポジトリ

- [rshogi](https://github.com/SH11235/rshogi): tatara で学習した NNUE を読み込んで対局する将棋エンジン
- [bullet](https://github.com/jw1912/bullet): 上流の NNUE 学習フレームワーク
- [bullet-shogi](https://github.com/SH11235/bullet-shogi): bullet の将棋向け fork
- [cuda-oxide](https://github.com/NVlabs/cuda-oxide): Rust から PTX を生成する rustc backend

## 開発の支援

[GitHub Sponsors](https://github.com/sponsors/SH11235) から開発を支援できます。「レシピ」ティアで支援すると、評価関数の学習条件と対局結果をまとめた非公開リポジトリと、NNUE Lab の[スポンサー向け実験記録](https://nnue-lab.sh11235.com/sponsor) (学習曲線と対局結果) を閲覧できます。

## ライセンス

MIT ライセンスです ([LICENSE](LICENSE) を参照してください)。bullet-shogi / bullet / cuda-oxide から取り込んだ範囲とライセンスの互換性については、[ATTRIBUTION.md](ATTRIBUTION.md) を参照してください。
