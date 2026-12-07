# 圧縮した PSV 教師 (`.psv.zst`)

`nnue-train --data` は Zstandard で圧縮した PSV 教師を、ディスクに展開せずにそのまま読む。
ディスクの使用量は減るが、学習中に展開の CPU 時間がかかる。データローダーが学習の速さを
決めている run では、非圧縮の PSV を使う。

## PSV を変換する

```bash
cargo build --release -p psv-zstd
target/release/psv-zstd compress /path/to/teacher.psv            # /path/to/teacher.psv.zst を書く
target/release/psv-zstd compress /path/to/teacher.psv -o /other/dir/teacher.psv.zst --threads 8
```

| オプション | 既定値 | 意味 |
|---|---|---|
| `-o, --output` | 入力の path + `.zst` | 出力ファイル。末尾は `.zst`、既に存在してはならない |
| `--level` | 1 | Zstandard の圧縮レベル |
| `--records-per-frame` | 65536 | 独立に圧縮する frame あたりの局面数 (65536 局面 = PSV で 2.5 MiB) |
| `--threads` | 4 | 圧縮と検証のスレッド数 |

変換は出力の隣の一時ファイル (`.<出力の名前>.<乱数>.partial`、その名前が長すぎるときは
`.psv-zstd-<乱数>.partial`) に書いて sync したあと、そのファイルを展開し直して入力と照合する
(局面数、frame ごとのチェックサム、内容全体の XXH64)。すべて一致したときだけ出力の名前に移し、既存の
ファイルを置き換えることはないので、変換が公開したファイルは必ず照合を通っている。失敗した変換は一時ファイルを
消す。強制終了した変換は一時ファイルを残すことがある。名前からは照合が済んだかが分からないので、消して変換し直す。入力は変更も削除もしない。
入力は PSV に限り、HCPE は拒否する。

最後に `key=value` の行を出す: `records`、`frames`、`psv_bytes`、`compressed_bytes`、
`compressed_ratio`、`content_xxh64`、圧縮と検証の時間。

既存のファイルを検査し直すとき (元の PSV との照合は任意):

```bash
target/release/psv-zstd verify /path/to/teacher.psv.zst --against /path/to/teacher.psv
```

## ファイル形式

Zstandard の
[seekable format](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
を使う。40 bytes の PSV record を整数個ずつ持つ独立した zstd frame の列のあとに、skippable
frame に入れた seek table が続く。seek table は frame ごとの圧縮後のサイズ・展開後のサイズ・
チェックサムを持つので、データを読まずに局面番号から frame が決まる。どの zstd decoder でも
元の PSV に戻せる:

```bash
zstd -d teacher.psv.zst -o teacher.psv
```

seek table の無い普通の `zstd` の stream (`zstd teacher.psv` の出力など) は読めない。
非圧縮の PSV から `psv-zstd compress` で変換する。

## 圧縮した教師で学習する

PSV を受け付ける場所ならどこでも `.psv.zst` を渡せる:

- `--data` (複数ファイルを順に連結する指定も含む)。圧縮と非圧縮の PSV を混ぜてもよい
- `--mix-data`、`--test-data`、`--test-tail-positions`、`loader-digest`
- `--score-override` (mask も)、`--dual-label-psv` / `--mix-dual-label-psv`、`--tree-sample-eval-only`

局面番号・サイズ・byte offset は常に非圧縮の PSV で数える。`teacher.psv` 用の score sidecar は
`teacher.psv.zst` にそのまま使え、順序・間引き・混合・shuffle window も非圧縮のときと同じになる。
`--resume` では、保存した位置を含む frame から読み直す。それより前の frame は展開しない。

`--resume` する run は、checkpoint を書いた run と同じ教師ファイルを使う。`teacher.psv` と
`teacher.psv.zst` を入れ替えると別の教師として扱う。

起動時に読むのは seek table だけ。学習中は frame ごとに展開後の長さを確かめるが、
チェックサムは計算し直さない。変換後に壊れた可能性のあるファイルは `psv-zstd verify` で検査する。

`--rescore-input` は非圧縮の PSV が必要。圧縮した HCPE には対応しない。

## 速さ

開いている圧縮ファイルごとに `--zstd-decode-threads` 本 (既定 2) のスレッドが、既存の先読みの
worker と並んでデータローダーより先に展開する。1 スレッドが持つ展開済みの frame は最大 4 個
(既定の frame の大きさで約 10 MiB)。圧縮した教師が学習の速さを決めているときは値を上げる
(毎秒 1,000 万局面を超えて学習する小さなネットワークなど)。選ぶ前に、同じレシピで非圧縮の
PSV と比べる。
