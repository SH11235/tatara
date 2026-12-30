//! Read-only fixed-width PSV feasibility probe. Never writes the teacher.
//! cargo run --release -p shogi-format --example psv_stride -- teacher.psv [max_records]
//! Default: scan the entire file. Only benchmark a bounded in-memory prefix.
use std::{
    fs::File,
    hint::black_box,
    io::{self, Read},
    time::Instant,
};

type Record = [u8; 40];
const RESULTS: [u8; 4] = [0, 1, 255, 128];

fn width(row: &Record) -> usize {
    if row[37] >= 16 || row[39] > 3 || !RESULTS.contains(&row[38]) {
        40
    } else if row[34..36] == [0, 0] {
        36
    } else {
        38
    }
}

fn encode<const N: usize>(r: &Record) -> [u8; N] {
    assert!(width(r) <= N);
    let mut a = [0; N];
    if N == 40 {
        a.copy_from_slice(r);
        return a;
    }
    a[..N - 2].copy_from_slice(&r[..N - 2]);
    a[N - 2] = r[36];
    a[N - 1] =
        r[37] | ((RESULTS.iter().position(|v| *v == r[38]).unwrap() as u8) << 4) | (r[39] << 6);
    a
}

fn decode<const N: usize>(a: &[u8; N]) -> Record {
    let mut r = [0; 40];
    if N == 40 {
        r.copy_from_slice(a);
        return r;
    }
    r[..N - 2].copy_from_slice(&a[..N - 2]);
    r[36] = a[N - 2];
    let hi = a[N - 1];
    r[37] = hi & 15;
    r[38] = RESULTS[usize::from(hi >> 4 & 3)];
    r[39] = hi >> 6;
    r
}

fn bench<const N: usize>(rows: &[Record], order: &[usize], round: usize) {
    let mut packed: Vec<_> = rows.iter().map(encode::<N>).collect();
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(decode(&packed[i]), *r);
    }
    let start = Instant::now();
    for &i in order {
        black_box(decode(&packed[i]));
    }
    let read = start.elapsed().as_nanos();
    let start = Instant::now();
    for &i in order {
        black_box(<[u8; 32]>::try_from(&packed[i][..32]).unwrap());
    }
    let key = start.elapsed().as_nanos();
    let start = Instant::now();
    let mut sum = 0i64;
    for &i in order {
        let a = &packed[i];
        let score = i16::from_le_bytes([a[32], a[33]]);
        let ply = if N == 40 {
            u16::from_le_bytes([a[36], a[37]])
        } else {
            u16::from_le_bytes([a[N - 2], a[N - 1] & 15])
        };
        sum += i64::from(score) + i64::from(ply);
    }
    let fields = start.elapsed().as_nanos();
    assert_eq!(
        sum,
        rows.iter()
            .map(|a| i64::from(i16::from_le_bytes([a[32], a[33]]))
                + i64::from(u16::from_le_bytes([a[36], a[37]])))
            .sum::<i64>()
    );
    let start = Instant::now();
    for &i in order {
        packed[i][32..34].copy_from_slice(&(i as i16).to_le_bytes());
    }
    let update = start.elapsed().as_nanos();
    for (i, r) in rows.iter().enumerate() {
        let mut expected = *r;
        expected[32..34].copy_from_slice(&(i as i16).to_le_bytes());
        assert_eq!(decode(&packed[i]), expected);
    }
    let ns = |x: u128| x as f64 / order.len() as f64;
    println!(
        "round={round} stride={N} random_read_ns={:.2} key_copy_ns={:.2} score_store_ns={:.2} score_ply_ns={:.2}",
        ns(read),
        ns(key),
        ns(update),
        ns(fields)
    );
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut f = File::open(args.next().expect("expected plain PSV path"))?;
    let size = f.metadata()?.len();
    if size == 0 || !size.is_multiple_of(40) {
        return Err(io::Error::other("expected nonempty plain PSV"));
    }
    let limit = args
        .next()
        .map(|s| s.parse::<u64>().expect("record limit"))
        .unwrap_or(u64::MAX)
        .min(size / 40);
    if limit == 0 {
        return Err(io::Error::other("zero records"));
    }
    let mut rows = Vec::new();
    let mut buf = vec![0u8; 40 * 16384];
    let mut counts = [0u64; 3];
    let mut left = limit;
    while left > 0 {
        let take = left.min(16384);
        let chunk = &mut buf[..take as usize * 40];
        f.read_exact(chunk)?;
        for r in chunk.as_chunks::<40>().0 {
            counts[(width(r) - 36) / 2] += 1;
            if rows.len() < 262144 {
                rows.push(*r);
            }
        }
        left -= take;
    }
    let n = if counts[2] > 0 {
        40
    } else if counts[1] > 0 {
        38
    } else {
        36
    };
    println!(
        "scanned={limit} full={} require_36_38_40={counts:?} stride={n} payload_bytes={} bench_rows={}",
        limit == size / 40,
        limit * n,
        rows.len()
    );
    let mut order: Vec<_> = (0..rows.len()).collect();
    let mut seed = 173u64;
    for i in (1..order.len()).rev() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        order.swap(i, (seed >> 16) as usize % (i + 1));
    }
    for round in 0..10 {
        if round % 2 == 0 {
            bench::<40>(&rows, &order, round);
        }
        if n <= 38 {
            bench::<38>(&rows, &order, round);
        }
        if n == 36 {
            bench::<36>(&rows, &order, round);
        }
        if round % 2 == 1 {
            bench::<40>(&rows, &order, round);
        }
    }
    Ok(())
}

#[test]
fn flags_and_boundaries() {
    let mut r = [0; 40];
    for result in RESULTS {
        for flag in 0..4 {
            r[36..].copy_from_slice(&[255, 15, result, flag]);
            assert_eq!(decode(&encode::<36>(&r)), r);
            r[34..36].copy_from_slice(&[255, 128]);
            assert_eq!(width(&r), 38);
            assert_eq!(decode(&encode::<38>(&r)), r);
            r[34..36].fill(0);
        }
    }
    for suffix in [[0, 16, 0, 0], [0, 0, 2, 0], [0, 0, 0, 4]] {
        r[36..].copy_from_slice(&suffix);
        assert_eq!(width(&r), 40);
    }
}
