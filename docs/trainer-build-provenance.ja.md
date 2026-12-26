[English](trainer-build-provenance.md) | **日本語**

# 学習器のビルド情報

`nnue-train` には、ビルドに使ったソースの commit とコンパイラの設定が埋め込まれている。ある学習をどのビルドで
実行したかを、後から確かめるためのものである。LayerStack と Simple のどちらの学習でも、この情報を
`experiment.json` に記録する。実行ファイル自体の情報なので、どのディレクトリから起動しても変わらない。

次のコマンドで、データの読み込みや CUDA の初期化をせずに表示できる。

```bash
target/release/nnue-train build-info
```

## 記録する項目

`build-info` で表示される内容は、`experiment.json` の `params.trainer_build` と同じである。

| 項目 | 意味 |
|---|---|
| `commit` | ソースの commit (省略しない形)。分からないときは `null` |
| `dirty` | ビルド時に調べて、commit していない変更があれば `true`、無ければ `false`。ignore の対象でない未追跡のファイルも変更に数える。Git の状態を読めなければ `null` |
| `backend` | ビルドに含めた GPU backend。`native`、`oxide`、`oxide-parity`、`cpu-only` のどれか |
| `rustc`、`target`、`profile`、`opt_level`、`debug` | コンパイラの版と Cargo のビルド設定 |

`experiment.json` には、関連する次の項目もある。

| 項目 | 意味 |
|---|---|
| 最上位の `commit` | 上と同じ commit。commit していない変更があったときは末尾に `-dirty` が付く。commit か変更の有無が分からないときは省略する |
| `params.trainer_backend` | 実際に使った backend。`oxide-parity` のビルドは実行時にどちらの backend も選べるので、`trainer_build.backend` とは異なることがある |
| `command`、`command_args` | 実行したコマンド。1 つの文字列と、引数の区切りを保った配列の両方で記録する |

学習用のスクリプトを別のリポジトリで管理しているときは、そのリポジトリの commit を自分で記録しておく。学習器は
検出しない。

`trainer_build` の無い `experiment.json` には、確かなビルド情報が無い。その `commit` は、学習器ではなく、学習を起動した
ディレクトリの commit を指していることがある。

## 情報が正しくない場合

- **`dirty` が古いままになることがある。** Git の状態は、Cargo がビルドスクリプトを実行したときに調べる。新しい
  commit、ブランチの切り替え、変更の stage があると Cargo はビルドスクリプトを実行し直す。しかし、stage していない
  変更、新しい未追跡のファイル、ignore の対象のファイルや外部の依存の変更では、実行し直さないことがある。ビルド中に
  ファイルを編集したときも、正しくない値になることがある。
- **ソースのアーカイブを展開してビルドすると、commit は不明になる。** 別の Git リポジトリの中に展開したときも同じ。
- **実行ファイルのハッシュではない。** リンカーのフラグ、依存の上書き、CUDA と cuBLAS のライブラリ、`oxide` のビルドが
  ディスクから読む kernel のファイルは、ビルド情報が同じでも異なることがある。まったく同じバイナリを再現したい
  ときは、実行ファイルと kernel のファイル、ビルドの手順を保管しておく。

後から確かめる必要がある学習では、変更をすべて commit した状態でビルドする。commit していない変更の後で情報を更新
するには、学習器のビルド結果を消し、必要な feature を付けてビルドし直す。

```bash
cargo clean -p nnue-trainer
cargo build -p nnue-trainer --release
```

## 教師のリスコアへの影響

`--rescore-input` は、短い形の commit (変更があったときは `-dirty` 付き) を完了の記録に書き、既にある出力を再利用
できるかの判断に使う。commit していない変更があるビルドや commit が不明なビルドでは、その出力が同じ実行ファイルで
作られたかを判断できない。そのため、完了したファイルを飛ばすことも、途中から再開することもせず、毎回最初から
計算する。時間のかかるリスコアには、変更をすべて commit した状態のビルドを使う。
