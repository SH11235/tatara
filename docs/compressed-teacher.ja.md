[English](compressed-teacher.md) | **日本語**

# 圧縮した PSV 教師データ (`.psv.zst`)

`nnue-train` は、Zstandard で圧縮した PSV 教師データを、ディスクに展開せずそのまま読み込めます。ディスク使用量を抑えられる一方、学習中に展開のための CPU 時間がかかります。dataloader の処理速度が学習速度のボトルネックになっている場合は、非圧縮の PSV を使用してください。

## 容量を確認してから `.psvf` に変換する

各ブロックの手数・勝敗・フラグを可逆にまとめ、指し手欄が全てゼロなら省略します。盤面の32バイトはそのままです。通常は1局面36または38バイトで、収まらない値はブロック単位で39または40バイトに戻します。 変換後は `--data teacher.psvf` で直接読めます。各ブロックの復元時にチェックサムを確認します。これ以降の形式固有の説明は通常の `.zst` に関するものです。

```sh
cargo build --release --locked -p psv-zstd
target/release/psv-zstd estimate teacher.psv
target/release/psv-zstd estimate teacher.psv --frames 0
target/release/psv-zstd compress teacher.psv -o teacher.psvf
target/release/psv-zstd verify teacher.psvf --against teacher.psv
target/release/psv-zstd restore teacher.psvf | cmp - teacher.psv
```

`estimate` はファイルを作らず、既定で先頭8ブロックから索引を含む全体のサイズを推定します。`--frames 0` は全件を処理します。同一入力・同一設定で `exact=true` の場合に限り確定値です。入力の傾向が途中で変わると推定は外れます。

専用形式なので通常の `zstd -d` は使えません。対応する `psv-zstd restore` が元の PSV を標準出力に書きます。失敗時は途中の出力を破棄してください。変換は原本を変更せず、出力先に変換後のファイル1個分の空き容量が必要です。索引込みで原本より小さくなる場合だけ公開します。空きが少なければ既存の分割ファイルごとに変換してください。

## PSV の変換

```bash
cargo build --release -p psv-zstd
target/release/psv-zstd compress /path/to/teacher.psv            # /path/to/teacher.psv.zst ができる
target/release/psv-zstd compress /path/to/teacher.psv -o /other/dir/teacher.psv.zst --threads 8
```

| オプション | 既定値 | 説明 |
|---|---|---|
| `-o, --output` | 入力パス + `.zst` | 出力ファイル。ファイル名は `.zst` で終わる必要があり、既存ファイルは指定不可 |
| `--level` | 1 | Zstandard の圧縮レベル (-7〜22) |
| `--records-per-frame` | 65536 | 独立して圧縮する 1 frame あたりの局面数 (65536 局面は PSV で 2.5 MiB) |
| `--threads` | 4 | 圧縮および検証に使うスレッド数 (1〜256) |

入力に指定できるのは非圧縮の PSV のみで、HCPE を渡すとエラーになります。入力ファイルが変更・削除されることはありません。

変換では、生成したファイルを検証してから出力先に配置します。

1. 出力先と同じディレクトリに一時ファイルを書き出し、ディスクに同期します。
2. 一時ファイルを再展開し、局面数、frame ごとのチェックサム、内容全体の XXH64 を入力ファイルと照合します。
3. すべて一致した場合にのみ、出力ファイル名にリネームします。既存ファイルを上書きすることはありません。

変換に失敗した場合、一時ファイルは削除されます。処理の途中で強制終了すると、`.<出力の名前>.<乱数>.partial` (ファイル名が長すぎる場合は `.psv-zstd-<乱数>.partial`) が残ることがあります。ファイル名からは検証が済んでいるか判断できないため、残ったファイルは削除してから変換をやり直してください。

完了後、`file`、`records`、`frames`、`psv_bytes`、`compressed_bytes`、`compressed_ratio`、`content_xxh64` の各項目と、圧縮・検証にかかった時間が `key=value` 形式で出力されます。

既存のファイルは、次のコマンドで再検証できます。元の PSV との照合 (`--against`) は省略可能です。

```bash
target/release/psv-zstd verify /path/to/teacher.psv.zst --against /path/to/teacher.psv
```

## 圧縮した教師データでの学習

`nnue-train` に PSV の代わりに `.psv.zst` を渡します。拡張子が `.zst` であれば、圧縮ファイルとして読み込まれます。次のオプションとサブコマンドで使用できます。

- `--data` (複数ファイルを順番に連結して使う場合を含む。圧縮した PSV と非圧縮の PSV の混在も可能)
- `--mix-data`、`--test-data`、`--test-tail-positions`、サブコマンド `loader-digest`
- `--score-override` (mask を含む)、`--dual-label-psv` / `--mix-dual-label-psv`、`--tree-sample-eval-only`

次のオプションとコマンドには非圧縮の PSV が必要です。

- `--rescore-input`
- `progress-kpabs-train`、`progress-bucket-survey`

圧縮した HCPE には対応していません。

局面番号、サイズ、byte offset は常に非圧縮の PSV を基準に計算されます。そのため、`teacher.psv` 用に作成した score sidecar は `teacher.psv.zst` でもそのまま使用できます。局面の順序、間引き、教師データの混合、shuffle ウィンドウの挙動も、非圧縮のときと変わりません。

起動時に読み込むのは seek table のみです。学習中は frame ごとに展開後の長さを確認しますが、チェックサムの再計算は行いません。変換後に破損した疑いがあるファイルは、`psv-zstd verify` で検証してください。

### 学習の再開

`--resume` では、保存した位置を含む frame から読み込みを再開します。それより前の frame は展開しません。

再開する際は、checkpoint を保存した学習と同じ教師ファイルを使用してください。`teacher.psv` と `teacher.psv.zst` を入れ替えると別の教師ファイルとみなされ、エラーになります。それでも入れ替えたい場合は、`--resume-input restart` を指定して教師データを先頭から読み込み直してください。

## パフォーマンス

圧縮ファイル 1 つにつき、`--zstd-decode-threads` 本 (既定 2、1〜64) のスレッドが、先読み worker とは別に dataloader より先行して展開処理を行います。1 スレッドが保持する展開済みの frame は最大 4 個で、既定の frame サイズでは約 10 MiB になります。

圧縮した教師データの影響で学習が遅くなっている場合は、この値を増やしてください。毎秒 1,000 万局面を超えて学習するような小規模ネットワークがその例です。値を決める前に、同じ学習設定で非圧縮の PSV と速度を比較してください。

## ファイル形式

ファイル形式には Zstandard の [seekable format](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) を使用します。独立した zstd frame が連続して並び、その後ろに skippable frame 内に格納した seek table が続きます。1 つの frame には 40 bytes の PSV record が端数なく収められます。seek table には frame ごとの圧縮後サイズ、展開後サイズ、チェックサムが記録されており、本体データを読まなくても任意の局面がどの frame にあるかを特定できます。また、どの zstd decoder を使っても元の PSV に復元できます。

```bash
zstd -d teacher.psv.zst -o teacher.psv
```

`zstd teacher.psv` などで作成した通常の `zstd` ファイルには seek table が含まれないため読み込めません。非圧縮の PSV から `psv-zstd compress` で変換してください。
