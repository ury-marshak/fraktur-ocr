// SPDX-License-Identifier: AGPL-3.0-only
//! Sauvola kernel for enhance_sauvola.py.
//! sauvola.rs is an unmodified copy from enhance-pulp-pages-curves
//! (src/rust_background_fill); the helpers below come from its lib.rs.

mod sauvola;
pub use sauvola::{archive_sauvola_build_matches_v1, archive_sauvola_mask_v1};

const INVALID_INPUT: i32 = 1;
const PANIC: i32 = 3;
const ALLOCATION_FAILED: i32 = 4;

fn zero_columns(width: usize) -> Result<Vec<u64>, i32> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(width)
        .map_err(|_| ALLOCATION_FAILED)?;
    values.resize(width, 0);
    Ok(values)
}

fn overlap(a: usize, a_len: usize, b: usize, b_len: usize) -> bool {
    match (a.checked_add(a_len), b.checked_add(b_len)) {
        (Some(a_end), Some(b_end)) => a < b_end && b < a_end,
        _ => true,
    }
}
