[English](compressed-teacher.md) | **日本語**

# 圧縮した PSV 教師 (`.psv.zst`)

`nnue-train` は、Zstandard で圧縮した PSV 教師を、ディスクに展開せずにそのまま読める。ディスクの使用量は減るが、
学習中に展開のための CPU 時間がかかる。dataloader の速さが学習の速さを決めている場合は、非圧縮の PSV を使う。

## PSV の変換

```bash
cargo build --release -p psv-zstd
target/release/psv-zstd compress /path/to/teacher.psv            # /path/to/teacher.psv.zst ができる
target/release/psv-zstd compress /path/to/teacher.psv -o /other/dir/teacher.psv.zst --threads 8
```

| オプション | 既定値 | 意味 |
|---|---|---|
| `-o, --output` | 入力のパス + `.zst` | 出力ファイル。名前は `.zst` で終わる必要がある。既にあるファイルは指定できない |
| `--level` | 1 | Zstandard の圧縮レベル (-7〜22) |
| `--records-per-frame` | 65536 | 独立して圧縮する 1 frame に入れる局面数 (65536 局面は PSV で 2.5 MiB) |
| `--threads` | 4 | 圧縮と検証に使うスレッド数 (1〜256) |

入力は非圧縮の PSV に限る。HCPE はエラーになる。入力のファイルは変更も削除もしない。

変換では、できたファイルを検証してから出力先に置く。

1. 出力先と同じ場所に一時ファイルを書き、ディスクに同期する。
2. 一時ファイルを展開し直し、局面数、frame ごとのチェックサム、内容全体の XXH64 を入力と照合する。
3. すべて一致したときだけ、出力の名前に変える。既にあるファイルを置き換えることはない。

変換に失敗したときは、一時ファイルを消す。途中で強制終了すると、`.<出力の名前>.<乱数>.partial` (その名前が
長すぎるときは `.psv-zstd-<乱数>.partial`) が残ることがある。名前を見ても検証が済んだかどうかは分からないので、
消してから変換し直す。

最後に、`file`、`records`、`frames`、`psv_bytes`、`compressed_bytes`、`compressed_ratio`、`content_xxh64` と、
圧縮と検証にかかった時間を `key=value` の形で表示する。

既にあるファイルは、次のコマンドで検証し直せる。元の PSV との照合 (`--against`) は省略できる。

```bash
target/release/psv-zstd verify /path/to/teacher.psv.zst --against /path/to/teacher.psv
```

## 圧縮した教師での学習

`nnue-train` に、PSV の代わりに `.psv.zst` を渡す。拡張子が `.zst` なら圧縮されたファイルとして読む。次の
オプションとサブコマンドで使える。

- `--data`。複数のファイルを順につなげて使うときも含む。圧縮した PSV と非圧縮の PSV を混ぜてもよい
- `--mix-data`、`--test-data`、`--test-tail-positions`、サブコマンド `loader-digest`
- `--score-override` (mask も)、`--dual-label-psv` / `--mix-dual-label-psv`、`--tree-sample-eval-only`

次のものには非圧縮の PSV が必要になる。

- `--rescore-input`
- `progress-kpabs-train` と `progress-bucket-survey`

圧縮した HCPE には対応していない。

局面の番号、サイズ、byte offset は、常に非圧縮の PSV で数える。そのため、`teacher.psv` 用に作った score sidecar は
`teacher.psv.zst` でもそのまま使える。局面の順序、間引き、教師の混合、shuffle の窓も、非圧縮のときと変わらない。

起動時に読むのは seek table だけである。学習中は、frame ごとに展開後の長さを確かめるが、チェックサムは計算し直さない。
変換後に壊れた疑いがあるファイルは、`psv-zstd verify` で検証する。

### 学習の再開

`--resume` では、保存した位置を含む frame から読み直す。それより前の frame は展開しない。

再開するときは、checkpoint を保存した学習と同じ教師ファイルを使う。`teacher.psv` と `teacher.psv.zst` を入れ替えると
別の教師とみなされ、エラーになる。それでも入れ替えたいときは、`--resume-input restart` を付けて教師を先頭から
読み直す。

## 速さ

圧縮したファイル 1 つにつき、`--zstd-decode-threads` 本 (既定 2、1〜64) のスレッドが、先読みの worker とは別に、
dataloader より先に展開を進める。1 スレッドが持つ展開済みの frame は最大 4 個で、既定の frame の大きさでは
約 10 MiB になる。

圧縮した教師のせいで学習が遅くなっているときは、この値を上げる。毎秒 1,000 万局面を超えて学習する小さな
ネットワークがその例である。値を決める前に、同じ学習設定で非圧縮の PSV と速さを比べる。

## ファイル形式

Zstandard の
[seekable format](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
を使う。それぞれ独立した zstd の frame が並び、その後に、skippable frame に入れた seek table が続く。1 つの frame には、
40 bytes の PSV の record が端数なしで入る。seek table には、frame ごとの圧縮後のサイズ、展開後のサイズ、チェックサムが
入っている。これを使うと、データを読まなくても、ある局面がどの frame にあるかが分かる。どの zstd decoder でも元の PSV に
戻せる。

```bash
zstd -d teacher.psv.zst -o teacher.psv
```

`zstd teacher.psv` で作ったような普通の `zstd` のファイルには seek table が無いので、読めない。非圧縮の PSV から
`psv-zstd compress` で変換する。
