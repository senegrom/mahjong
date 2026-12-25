//! The rows of the shanten tables, worked out instead of looked up.
//!
//! The tables are quick, but they are 200 KB to download and took 51 MB of
//! memory while they were unpacked, which a page on a phone feels. So a build
//! without the `tables` feature, the site's, works a row out when it is asked
//! for and remembers it: the lookahead asks for some fourteen thousand rows
//! an observation, of which about sixty are not among the last it asked for.
//! `every_row_is_the_tables` holds every index of both tables to this.
//!
//! This module is not part of Mortal; it was added for the mahjong project
//! that vendors this crate, and is licensed as the rest of it.

use std::cell::Cell;

/// For each number of sets from none to four the fewest tiles still to draw
/// for them, and then the same with a pair beside them.
type Row = [u8; 10];

/// The rows of a stretch of neighbouring kinds, by the runs that reach into
/// it from below: `3 * two + one`, where `two` of them began two kinds before
/// it and take its first kind, and `one` began one kind before and take its
/// first two. Those runs are counted where they began.
type Stretch = [Row; 9];

/// More than any row holds, for what cannot be: added up, it stays a byte.
const NEVER: u8 = 60;

/// What lies past the last kind: no tiles, and nothing that reaches into it.
const END: Stretch = {
    let mut rows = [[NEVER; 10]; 9];
    rows[0][0] = 0;
    rows
};

/// How many numbers a suit's nine counts can make.
const SUITS: usize = 5_usize.pow(9);

/// The stretch `after` with the kind before it, of which `held` tiles are in
/// the hand. A kind takes part in up to `runs` runs that begin with it, three
/// alike being three triplets, and in a pair or a triplet, both being five
/// tiles.
fn with_kind(held: u8, after: &Stretch, runs: usize) -> Stretch {
    let mut rows = [[NEVER; 10]; 9];
    for (reaching, row) in rows.iter_mut().enumerate() {
        let (two, one) = (reaching / 3, reaching % 3);
        for begun in 0..=runs {
            // Beside its runs the kind makes nothing, a pair or a triplet.
            for (sets, pairs, tiles) in [(0, 0, 0), (0, 1, 2), (1, 0, 3)] {
                let used = two + one + begun + tiles;
                if used > 4 {
                    continue;
                }
                let missing = (used as u8).saturating_sub(held);
                let rest = &after[3 * one + begun];
                for pair in pairs..2 {
                    for set in begun + sets..5 {
                        let left = rest[5 * (pair - pairs) + set - begun - sets];
                        let least = &mut row[5 * pair + set];
                        *least = (*least).min(missing + left);
                    }
                }
            }
        }
    }
    rows
}

/// The row of a suit or of the honours, from its counts read as a number in
/// base five, as `sum_tiles` makes it. Past the last index a table has no
/// row, and the lookup gave noughts.
fn work_out(mut index: usize, kinds: usize, runs: usize) -> Row {
    let mut rows = END;
    for _ in 0..kinds {
        rows = with_kind((index % 5) as u8, &rows, runs);
        index /= 5;
    }
    if index == 0 { rows[0] } else { [0; 10] }
}

/// How many rows are remembered, 256 KB of them.
const REMEMBERED: usize = 1 << 14;

thread_local! {
    /// The rows asked for last, each beside its number plus one: nought
    /// marks a place that holds none yet.
    static ROWS: [Cell<(u32, Row)>; REMEMBERED] =
        const { [const { Cell::new((0, [0; 10])) }; REMEMBERED] };
}

#[inline]
fn remembered(number: usize, work: impl FnOnce() -> Row) -> Row {
    ROWS.with(|rows| {
        let place = &rows[number % REMEMBERED];
        let (held, row) = place.get();
        if held as usize == number + 1 {
            return row;
        }
        let row = work();
        place.set((number as u32 + 1, row));
        row
    })
}

/// A suit's row, as `SUHAI_TABLE` has it.
#[inline]
pub(super) fn suhai(index: usize) -> Row {
    remembered(index, || work_out(index, 9, 2))
}

/// The honours' row, as `JIHAI_TABLE` has it, remembered past every number a
/// suit's can have.
#[inline]
pub(super) fn jihai(index: usize) -> Row {
    remembered(2 * SUITS + index, || work_out(index, 7, 0))
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::algo::shanten::{JIHAI_TABLE, SUHAI_TABLE};

    const HONOURS: usize = 5_usize.pow(7);

    /// Both tables whole, and past their ends as far as a hand with a fifth
    /// tile of the first kind reaches, where a lookup gives noughts.
    #[test]
    fn every_row_is_the_tables() {
        for index in 0..SUITS + SUITS / 5 {
            let want = SUHAI_TABLE.get(index).copied().unwrap_or_default();
            assert_eq!(work_out(index, 9, 2), want, "suit {index}");
        }
        for index in 0..HONOURS + HONOURS / 5 {
            let want = JIHAI_TABLE.get(index).copied().unwrap_or_default();
            assert_eq!(work_out(index, 7, 0), want, "honours {index}");
        }
    }

    /// A row is remembered under its own number alone: a suit's and the
    /// honours' of one index, rows that share a place, and those past the
    /// tables' ends are each answered with their own, asked in turn and again.
    #[test]
    fn a_remembered_row_is_the_one_asked_for() {
        for index in (0..HONOURS).step_by(37) {
            for _ in 0..2 {
                for other in [index, index + REMEMBERED, index + SUITS] {
                    assert_eq!(suhai(other), work_out(other, 9, 2), "suit {other}");
                    assert_eq!(jihai(other), work_out(other, 7, 0), "honours {other}");
                }
            }
        }
    }
}
