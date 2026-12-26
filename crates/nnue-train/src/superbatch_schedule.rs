//! Option values that change at chosen superbatches.

use std::fmt::{self, Display};
use std::str::FromStr;

use serde::{Serialize, Serializer};

/// One value for the whole run, or a list such as `6,3@120`: 6 at first and 3 from superbatch 120
/// on. The value depends only on the superbatch number, so a resumed run needs no saved state.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SuperbatchSchedule<T> {
    first: T,
    /// First superbatch of each later value, in ascending order.
    changes: Vec<(usize, T)>,
}

impl<T> From<T> for SuperbatchSchedule<T> {
    fn from(value: T) -> Self {
        Self {
            first: value,
            changes: Vec::new(),
        }
    }
}

impl<T: Copy> SuperbatchSchedule<T> {
    /// The value of a schedule without changes.
    pub fn constant(&self) -> Option<T> {
        self.changes.is_empty().then_some(self.first)
    }

    /// The value for superbatch `superbatch` (1-indexed).
    pub fn at(&self, superbatch: usize) -> T {
        self.changes
            .iter()
            .rev()
            .find(|(start, _)| *start <= superbatch)
            .map_or(self.first, |(_, value)| *value)
    }

    pub fn values(&self) -> impl Iterator<Item = T> {
        std::iter::once(self.first).chain(self.changes.iter().map(|(_, value)| *value))
    }
}

impl<T: FromStr> FromStr for SuperbatchSchedule<T> {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let value = |text: &str| {
            text.parse::<T>()
                .map_err(|_| format!("`{text}` is not a valid value"))
        };
        let mut parts = text.split(',');
        let first = value(parts.next().unwrap_or_default())?;
        let mut changes: Vec<(usize, T)> = Vec::new();
        for part in parts {
            let (new, start) = part
                .split_once('@')
                .ok_or_else(|| format!("`{part}` must be VALUE@SUPERBATCH, as in `6,3@120`"))?;
            let start = start
                .parse::<usize>()
                .map_err(|_| format!("`{start}` is not a superbatch number"))?;
            if start <= changes.last().map_or(1, |(previous, _)| *previous) {
                return Err("superbatch numbers must start at 2 or later and increase".into());
            }
            changes.push((start, value(new)?));
        }
        Ok(Self { first, changes })
    }
}

impl<T: Display> Display for SuperbatchSchedule<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.first)?;
        for (start, value) in &self.changes {
            write!(f, ",{value}@{start}")?;
        }
        Ok(())
    }
}

/// A constant is written as the plain value, and a schedule in its text form.
impl<T: Display + Serialize> Serialize for SuperbatchSchedule<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.changes.is_empty() {
            self.first.serialize(serializer)
        } else {
            serializer.collect_str(self)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_selects_the_value_of_each_superbatch() {
        let schedule: SuperbatchSchedule<f32> = "0.35,0.5@81,0.75@200".parse().unwrap();
        for (superbatch, value) in [
            (1, 0.35),
            (80, 0.35),
            (81, 0.5),
            (199, 0.5),
            (200, 0.75),
            (900, 0.75),
        ] {
            assert_eq!(schedule.at(superbatch), value);
        }
        assert_eq!(schedule.constant(), None);
        assert_eq!(schedule.values().collect::<Vec<_>>(), [0.35, 0.5, 0.75]);
        assert_eq!(
            serde_json::to_value(&schedule).unwrap(),
            "0.35,0.5@81,0.75@200"
        );
    }

    #[test]
    fn plain_value_is_constant_and_recorded_like_the_value() {
        let schedule: SuperbatchSchedule<f32> = "0.35".parse().unwrap();
        assert_eq!(schedule, 0.35.into());
        assert_eq!(schedule.constant(), Some(0.35));
        assert_eq!(schedule.at(500), 0.35);
        assert_eq!(
            serde_json::to_value(&schedule).unwrap(),
            serde_json::to_value(0.35_f32).unwrap()
        );
    }

    #[test]
    fn malformed_schedules_are_rejected() {
        for text in [
            "",
            "x",
            "6,3",
            "6@2",
            "6,3@1",
            "6,3@0",
            "6,3@x",
            "6,3@9,2@9",
            "6,3@9,2@5",
            "6,@9",
            "6,3@9,",
        ] {
            assert!(text.parse::<SuperbatchSchedule<u64>>().is_err(), "{text}");
        }
    }
}
