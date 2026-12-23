// SPDX-License-Identifier: AGPL-3.0-only
//! Port of src/sauvola_ink.py: clipped-window population-variance Sauvola.
//! Integer running sums, O(width) auxiliary memory, strict IEEE f64 arithmetic.

use crate::{overlap, zero_columns, INVALID_INPUT, PANIC};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

/// Check the additional module embedded in the shared native library.
///
/// # Safety
/// source must reference a readable buffer of source_len bytes.
#[no_mangle]
pub unsafe extern "C" fn archive_sauvola_build_matches_v1(
    source: *const u8,
    source_len: usize,
) -> i32 {
    let expected = include_bytes!("sauvola.rs");
    if source.is_null() || source_len != expected.len() {
        return 0;
    }
    // SAFETY: caller guarantees readable storage; length matches the embedded file.
    i32::from(unsafe { slice::from_raw_parts(source, source_len) } == expected)
}

fn threshold(
    src: &[u8],
    out: &mut [u8],
    width: usize,
    height: usize,
    radius: usize,
    k: f64,
    dynamic_range: f64,
) -> Result<(), i32> {
    let mut sums = zero_columns(width)?;
    let mut squares = zero_columns(width)?;
    for row in 0..height.min(radius + 1) {
        let offset = row * width;
        for x in 0..width {
            let value = u64::from(src[offset + x]);
            sums[x] += value;
            squares[x] += value * value;
        }
    }
    for y in 0..height {
        if y > 0 {
            if y > radius {
                let offset = (y - radius - 1) * width;
                for x in 0..width {
                    let value = u64::from(src[offset + x]);
                    sums[x] -= value;
                    squares[x] -= value * value;
                }
            }
            let add = y + radius;
            if add < height {
                let offset = add * width;
                for x in 0..width {
                    let value = u64::from(src[offset + x]);
                    sums[x] += value;
                    squares[x] += value * value;
                }
            }
        }
        let rows = height.min(y + radius + 1) - y.saturating_sub(radius);
        let mut total: u64 = sums[..width.min(radius + 1)].iter().sum();
        let mut total_sq: u64 = squares[..width.min(radius + 1)].iter().sum();
        let offset = y * width;
        for x in 0..width {
            if x > 0 {
                if x > radius {
                    let remove = x - radius - 1;
                    total -= sums[remove];
                    total_sq -= squares[remove];
                }
                let add = x + radius;
                if add < width {
                    total += sums[add];
                    total_sq += squares[add];
                }
            }
            let columns = width.min(x + radius + 1) - x.saturating_sub(radius);
            let count = (rows * columns) as f64;
            let mean = total as f64 / count;
            // Match Python's operation order; no mul_add, reassociation or fast math.
            let variance = total_sq as f64 / count - mean * mean;
            let std = (if variance > 0.0 { variance } else { 0.0 }).sqrt();
            let limit = mean * (1.0 + k * (std / dynamic_range - 1.0));
            out[offset + x] = if f64::from(src[offset + x]) < limit {
                255
            } else {
                0
            };
        }
    }
    Ok(())
}

/// Return an L mask: 255 iff I < mean * (1 + k * (std / R - 1)).
/// No synthetic edge padding; both endpoints of the odd window are included.
/// Return 0 on success, 1 invalid parameters, 3 caught panic, 4 allocation failure.
///
/// # Safety
/// src must be readable and out writable for their stated lengths. They must
/// not overlap. Caller owns all storage; no Rust allocations cross this ABI.
#[no_mangle]
pub unsafe extern "C" fn archive_sauvola_mask_v1(
    src: *const u8,
    src_len: usize,
    out: *mut u8,
    out_len: usize,
    width: usize,
    height: usize,
    window: usize,
    k: f64,
    dynamic_range: f64,
) -> i32 {
    let len = match width.checked_mul(height) {
        // All sums, squared sums and counts then convert to f64 exactly, matching
        // CPython integer division. Reject impossible-to-buffer huge inputs rather
        // than silently approximate its arbitrary-precision integer arithmetic.
        Some(len)
            if len > 0 && len <= isize::MAX as usize && (len as u128) <= (1u128 << 53) / 65025 =>
        {
            len
        }
        _ => return INVALID_INPUT,
    };
    if src.is_null()
        || out.is_null()
        || src_len != len
        || out_len != len
        || window < 3
        || window.is_multiple_of(2)
        || !k.is_finite()
        || !(0.0..=1.0).contains(&k)
        || !dynamic_range.is_finite()
        || dynamic_range <= 0.0
        || overlap(src as usize, len, out as usize, len)
    {
        return INVALID_INPUT;
    }
    let radius = (window / 2).min(width.max(height));
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees capacities; shape and overlap are checked.
        let src = unsafe { slice::from_raw_parts(src, len) };
        let out = unsafe { slice::from_raw_parts_mut(out, len) };
        threshold(src, out, width, height, radius, k, dynamic_range)
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(status)) => status,
        Err(_) => PANIC,
    }
}
