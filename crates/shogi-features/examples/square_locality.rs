//! Input-row LRU model for the square reduction. No training data required.
//! Fully associative cache of whole FP32 rows, including write allocation.
//! Shuffle task windows as a sensitivity check, not a GPU scheduler model.
//! Counts only input misses. Ignores other traffic and cache sector effects.
use shogi_features::{
    ThreatProfile,
    threat::{ThreatSquareFactors, square_reduction_tasks},
};
use std::collections::VecDeque;

fn misses(trace: &[usize], rows: usize, capacity: usize) -> usize {
    let mut last = vec![usize::MAX; rows];
    let mut queue = VecDeque::new();
    let (mut used, mut count) = (0, 0);
    for (time, &r) in trace.iter().enumerate() {
        if last[r] == usize::MAX {
            count += 1;
            used += 1;
        }
        last[r] = time;
        queue.push_back((time, r));
        while used > capacity {
            let (stamp, old) = queue.pop_front().unwrap();
            if last[old] == stamp {
                last[old] = usize::MAX;
                used -= 1;
            }
        }
    }
    count
}

fn main() {
    let factors = ThreatSquareFactors::shared(ThreatProfile::Full);
    let (offsets, members) = factors.members();
    let rows = factors.partners.len();
    println!("shuffle_window,width,active_percent,cache_mib,accesses,original_misses,local_misses");
    for window in [1, 512, 4096] {
        for percent in [25, 50, 100] {
            let traces = [false, true].map(|local| {
                let mut trace = Vec::new();
                let mut sums = vec![None; factors.rows()];
                let mut tasks = square_reduction_tasks(&offsets, &members, local);
                let mut state = 17_u32;
                for chunk in tasks.chunks_mut(window) {
                    for i in (1..chunk.len()).rev() {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        chunk.swap(i, state as usize % (i + 1));
                    }
                }
                for [group, begin, end] in tasks {
                    let mut sum = 0.0_f32;
                    for &f in &members[begin as usize..end as usize] {
                        if f.wrapping_mul(2654435761) % 100 < percent {
                            trace.push(f as usize);
                            sum += [1e8_f32, 0.25, -1e8, -1.0, 0.125][f as usize % 5];
                        }
                    }
                    trace.push(rows + group as usize);
                    assert!(sums[group as usize].replace(sum.to_bits()).is_none());
                }
                assert!(sums.iter().all(Option::is_some));
                (trace, sums)
            });
            assert_eq!(traces[0].1, traces[1].1);
            for width in [512, 1024, 1536] {
                for mib in [4, 16, 64, 96] {
                    let [base, local] = traces.each_ref().map(|(t, _)| {
                        misses(t, rows + factors.rows(), mib * 1024 * 1024 / (4 * width))
                            - factors.rows()
                    });
                    println!(
                        "{window},{width},{percent},{mib},{},{base},{local}",
                        traces[0].0.len() - factors.rows()
                    );
                }
            }
        }
    }
}
