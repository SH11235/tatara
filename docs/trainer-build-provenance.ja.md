[English](trainer-build-provenance.md) | **日本語**

# 学習器のビルド情報

`nnue-train` には、ビルドに使ったソースの commit とコンパイラの設定が埋め込まれています。どのビルドで学習を実行したかを、後から確認するための情報です。LayerStack と Simple のどちらの学習でも、この情報が `experiment.json` に記録されます。実行ファイル自体に埋め込まれているため、どのディレクトリから起動しても内容は変わりません。

次のコマンドを実行すると、データの読み込みや CUDA の初期化を行わずにビルド情報を表示できます。

```bash
target/release/nnue-train build-info
```

## 記録される項目

`build-info` で表示される内容は、`experiment.json` の `params.trainer_build` と同じです。

| 項目 | 意味 |
|---|---|
| `commit` | ソースの commit (省略しない形式)。不明な場合は `null` |
| `dirty` | ビルド時点で未 commit の変更があれば `true`、なければ `false`。ignore 対象外の未追跡ファイルも変更に含まれます。Git の状態を読み取れない場合は `null` |
| `backend` | ビルドに含めた GPU backend。`native`、`oxide`、`oxide-parity`、`cpu-only` のいずれか |
| `rustc`、`target`、`profile`、`opt_level`、`debug` | コンパイラのバージョンと Cargo のビルド設定 |

`experiment.json` には、関連する次の項目も記録されます。

| 項目 | 意味 |
|---|---|
| 最上位の `commit` | 上記と同じ commit。未 commit の変更があった場合は末尾に `-dirty` が付きます。commit や変更の有無が不明な場合は省略されます |
| `params.trainer_backend` | 実際に使用した backend。`oxide-parity` のビルドでは実行時にどちらの backend も選べるため、`trainer_build.backend` と異なる場合があります |
| `command`、`command_args` | 実行したコマンド。1 つの文字列と、引数の区切りを保った配列の両方で記録されます |

学習用のスクリプトを別のリポジトリで管理している場合は、そのリポジトリの commit をご自身で記録しておいてください。学習器は検出しません。

`trainer_build` がない `experiment.json` には、確実なビルド情報がありません。その場合の `commit` は、学習器ではなく、学習を起動したディレクトリの commit を指していることがあります。

## 情報が不正確になる場合

- **`dirty` が古いままになることがあります。** Git の状態は、Cargo がビルドスクリプトを実行したタイミングで調べられます。新しい commit、ブランチの切り替え、変更の stage があると、Cargo はビルドスクリプトを再実行します。一方、stage していない変更、新しい未追跡ファイル、ignore 対象のファイルや外部依存の変更では、再実行されないことがあります。ビルド中にファイルを編集した場合も、正しくない値になることがあります。
- **ソースのアーカイブを展開してビルドすると、commit は不明になります。** 別の Git リポジトリの中に展開した場合も同様です。
- **実行ファイルのハッシュではありません。** ビルド情報が同じであっても、リンカーフラグ、依存関係の上書き、CUDA と cuBLAS のライブラリ、`oxide` のビルドがディスクから読み込む kernel ファイルは異なる場合があります。まったく同じバイナリを再現したい場合は、実行ファイル、kernel ファイル、ビルド手順を保管しておいてください。

後から確認する必要がある学習では、変更をすべて commit した状態でビルドしてください。未 commit の変更の後に情報を更新するには、学習器のビルド成果物を削除し、必要な feature を指定してビルドし直します。

```bash
cargo clean -p nnue-trainer --release
cargo build -p nnue-trainer --release
```

## 教師のリスコアへの影響

`--rescore-input` は、短縮形の commit (未 commit の変更があった場合は `-dirty` 付き) を完了記録に書き込み、既存の出力を再利用できるかどうかの判断に使います。未 commit の変更があるビルドや commit が不明なビルドでは、出力が同じ実行ファイルで作られたかどうかを判断できません。そのため、完了したファイルをスキップすることも、途中から再開することもせず、毎回最初から計算します。時間のかかるリスコアには、変更をすべて commit した状態のビルドを使用してください。
