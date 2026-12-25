//! Zero-frequency centering (`fftshift` / `ifftshift`) for 1D, 2D, and 3D arrays.

use alloc::vec::Vec;

use broomstick_views::MatrixViewMut;

use crate::FftError;

/// Shift the zero-frequency component to the center of a 1D spectrum in place.
///
/// Matches NumPy `fftshift`: rotates right by `data.len() / 2` (equivalently
/// rotates left by `data.len().div_ceil(2)`).
#[inline]
pub fn fftshift<T>(data: &mut [T]) {
    if data.len() > 1 {
        data.rotate_right(data.len() / 2);
    }
}

/// Inverse of [`fftshift`]: restores standard DFT bin ordering in place.
///
/// Matches NumPy `ifftshift`: rotates left by `data.len() / 2`.
#[inline]
pub fn ifftshift<T>(data: &mut [T]) {
    if data.len() > 1 {
        data.rotate_left(data.len() / 2);
    }
}

/// Shift the zero-frequency component to the center of a row-major `rows x cols` 2D spectrum.
///
/// # Errors
///
/// Returns [`FftError::LengthMismatch`] if `data.len() != rows * cols`.
pub fn fftshift_2d<T>(data: &mut [T], rows: usize, cols: usize) -> Result<(), FftError> {
    let expected = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
    if data.len() != expected {
        return Err(FftError::LengthMismatch {
            expected,
            actual: data.len(),
        });
    }

    if rows == 0 || cols == 0 {
        return Ok(());
    }

    for row in data.chunks_exact_mut(cols) {
        fftshift(row);
    }

    if rows > 1 {
        data.rotate_right((rows / 2) * cols);
    }

    Ok(())
}

/// Inverse of [`fftshift_2d`] on a row-major `rows x cols` 2D spectrum.
///
/// # Errors
///
/// Returns [`FftError::LengthMismatch`] if `data.len() != rows * cols`.
pub fn ifftshift_2d<T>(data: &mut [T], rows: usize, cols: usize) -> Result<(), FftError> {
    let expected = rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
    if data.len() != expected {
        return Err(FftError::LengthMismatch {
            expected,
            actual: data.len(),
        });
    }

    if rows == 0 || cols == 0 {
        return Ok(());
    }

    for row in data.chunks_exact_mut(cols) {
        ifftshift(row);
    }

    if rows > 1 {
        data.rotate_left((rows / 2) * cols);
    }

    Ok(())
}

/// Shift the zero-frequency component to the center of an arbitrary 2D [`MatrixViewMut`].
pub fn fftshift_2d_view<T: Copy>(mut view: MatrixViewMut<'_, T>) {
    let (rows, cols) = view.shape();
    if rows == 0 || cols == 0 {
        return;
    }

    if let Some(slice) = view.as_row_major_slice_mut() {
        let _ = fftshift_2d(slice, rows, cols);
        return;
    }

    // Rotate along rows and columns using a single temporary vector.
    let mut row_tmp = Vec::with_capacity(cols);
    let c_shift = cols / 2;
    if cols > 1 {
        for r in 0..rows {
            row_tmp.clear();
            for c in 0..cols {
                row_tmp.push(view[(r, (c + cols - c_shift) % cols)]);
            }

            for (c, &v) in row_tmp.iter().enumerate() {
                view[(r, c)] = v;
            }
        }
    }

    let mut col_tmp = Vec::with_capacity(rows);
    let r_shift = rows / 2;
    if rows > 1 {
        for c in 0..cols {
            col_tmp.clear();
            for r in 0..rows {
                col_tmp.push(view[((r + rows - r_shift) % rows, c)]);
            }

            for (r, &v) in col_tmp.iter().enumerate() {
                view[(r, c)] = v;
            }
        }
    }
}

/// Inverse of [`fftshift_2d_view`] on an arbitrary 2D [`MatrixViewMut`].
pub fn ifftshift_2d_view<T: Copy>(mut view: MatrixViewMut<'_, T>) {
    let (rows, cols) = view.shape();
    if rows == 0 || cols == 0 {
        return;
    }

    if let Some(slice) = view.as_row_major_slice_mut() {
        let _ = ifftshift_2d(slice, rows, cols);
        return;
    }

    let mut row_tmp = Vec::with_capacity(cols);
    let c_shift = cols / 2;
    if cols > 1 {
        for r in 0..rows {
            row_tmp.clear();
            for c in 0..cols {
                row_tmp.push(view[(r, (c + c_shift) % cols)]);
            }

            for (c, &v) in row_tmp.iter().enumerate() {
                view[(r, c)] = v;
            }
        }
    }

    let mut col_tmp = Vec::with_capacity(rows);
    let r_shift = rows / 2;
    if rows > 1 {
        for c in 0..cols {
            col_tmp.clear();
            for r in 0..rows {
                col_tmp.push(view[((r + r_shift) % rows, c)]);
            }

            for (r, &v) in col_tmp.iter().enumerate() {
                view[(r, c)] = v;
            }
        }
    }
}

/// Shift the zero-frequency component to the center of a row-major `(d0, d1, d2)` 3D spectrum.
///
/// # Errors
///
/// Returns [`FftError::SizeOverflow`] if `d0 * d1 * d2` overflows `usize`, or
/// [`FftError::LengthMismatch`] if `data.len() != d0 * d1 * d2`.
pub fn fftshift_3d<T>(data: &mut [T], d0: usize, d1: usize, d2: usize) -> Result<(), FftError> {
    let plane = d1.checked_mul(d2).ok_or(FftError::SizeOverflow)?;
    let expected = d0.checked_mul(plane).ok_or(FftError::SizeOverflow)?;
    if data.len() != expected {
        return Err(FftError::LengthMismatch {
            expected,
            actual: data.len(),
        });
    }

    if d0 == 0 || d1 == 0 || d2 == 0 {
        return Ok(());
    }

    for slice in data.chunks_exact_mut(plane) {
        fftshift_2d(slice, d1, d2)?;
    }

    if d0 > 1 {
        data.rotate_right((d0 / 2) * plane);
    }

    Ok(())
}

/// Inverse of [`fftshift_3d`] on a row-major `(d0, d1, d2)` 3D spectrum.
///
/// # Errors
///
/// Returns [`FftError::SizeOverflow`] if `d0 * d1 * d2` overflows `usize`, or
/// [`FftError::LengthMismatch`] if `data.len() != d0 * d1 * d2`.
pub fn ifftshift_3d<T>(data: &mut [T], d0: usize, d1: usize, d2: usize) -> Result<(), FftError> {
    let plane = d1.checked_mul(d2).ok_or(FftError::SizeOverflow)?;
    let expected = d0.checked_mul(plane).ok_or(FftError::SizeOverflow)?;
    if data.len() != expected {
        return Err(FftError::LengthMismatch {
            expected,
            actual: data.len(),
        });
    }

    if d0 == 0 || d1 == 0 || d2 == 0 {
        return Ok(());
    }

    for slice in data.chunks_exact_mut(plane) {
        ifftshift_2d(slice, d1, d2)?;
    }

    if d0 > 1 {
        data.rotate_left((d0 / 2) * plane);
    }

    Ok(())
}
