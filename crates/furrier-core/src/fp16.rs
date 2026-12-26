//! Canonical `no_std` IEEE-754 binary16 (`half` / `f16`) conversion helpers shared across
//! `furrier-core`, `furrier-metal`, and `furrier-hip`.

use broomstick_complex::Complex32;

/// Convert a 32-bit IEEE-754 `f32` to IEEE-754 binary16 (`half`) raw `u16` bits using exact
/// round-to-nearest-even semantics (preserving signed zero, subnormals, overflow to infinity,
/// and quiet NaN payloads).
#[must_use]
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }

        let payload = ((frac >> 13) as u16).max(1);
        return sign | 0x7E00 | payload;
    }

    let unbiased = exp - 127;

    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased < -14 {
        // Values strictly below 2^-25 always round to signed zero; values in (2^-25, 2^-24)
        // round up to the smallest subnormal 0x0001 (2^-24), while exact 2^-25 ties to even (0).
        if unbiased < -25 {
            return sign;
        }

        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_lsb = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = mant & mask;
        let mut rounded = mant >> shift;

        if rem > half_lsb || (rem == half_lsb && (rounded & 1) != 0) {
            rounded += 1;
        }

        return sign | (rounded as u16);
    }

    // Normal binary16 number with round-to-nearest-even.
    let mut h_exp = (unbiased + 15) as u32;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1FFF;

    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;

        if h_frac == 0x0400 {
            h_frac = 0;
            h_exp += 1;

            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }

    sign | ((h_exp as u16) << 10) | (h_frac as u16)
}

/// Convert IEEE-754 binary16 (`half`) raw `u16` bits back to exact `f32`.
#[must_use]
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }

        // Subnormal binary16 -> normalize into normal f32.
        let mut m = frac;
        let mut e = -14i32;

        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }

        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }

    if exp == 31 {
        let f_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }

    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// Pack a [`Complex32`] into IEEE-754 binary16 `[re_bits, im_bits]`.
#[must_use]
#[inline]
pub fn complex32_to_f16_bits(z: Complex32) -> [u16; 2] {
    [f32_to_f16_bits(z.re), f32_to_f16_bits(z.im)]
}

/// Unpack IEEE-754 binary16 `[re_bits, im_bits]` into [`Complex32`].
#[inline]
pub fn f16_bits_to_complex32(bits: [u16; 2]) -> Complex32 {
    Complex32::new(f16_bits_to_f32(bits[0]), f16_bits_to_f32(bits[1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_subnormal_boundary_ties_and_specials() {
        // Exact 2^-25 is halfway between 0 and 2^-24 -> ties to even (0x0000).
        let half_min_sub = f32::from_bits((127 - 25) << 23);
        assert_eq!(f32_to_f16_bits(half_min_sub), 0x0000);
        assert_eq!(f32_to_f16_bits(-half_min_sub), 0x8000);

        // Strictly above 2^-25 (2^-25 * (1 + 2^-23)) rounds up to smallest subnormal 0x0001.
        let above_half = f32::from_bits(((127 - 25) << 23) | 1);
        assert_eq!(f32_to_f16_bits(above_half), 0x0001);
        assert_eq!(f32_to_f16_bits(-above_half), 0x8001);

        // 1.5 * 2^-24 is halfway between 0x0001 and 0x0002 -> ties to even (0x0002).
        let tie_1_2 = 1.5_f32 * f16_bits_to_f32(0x0001);
        assert_eq!(f32_to_f16_bits(tie_1_2), 0x0002);

        // Round-trip every finite binary16 value cleanly.
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 10) & 0x1F;
            let frac = bits & 0x03FF;
            let f = f16_bits_to_f32(bits);

            if exp == 31 && frac != 0 {
                assert!(f.is_nan());
                assert!((f32_to_f16_bits(f) & 0x7C00) == 0x7C00);
                assert!((f32_to_f16_bits(f) & 0x03FF) != 0);
            } else {
                assert_eq!(
                    f32_to_f16_bits(f),
                    bits,
                    "failed round-trip for 0x{bits:04x}"
                );
            }
        }
    }
}
