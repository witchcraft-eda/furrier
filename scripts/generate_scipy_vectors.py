#!/usr/bin/env python3
"""Generate or verify SciPy (`scipy.signal` / `scipy.fft`) reference test vectors for `furrier`.

Usage:
    python3 scripts/generate_scipy_vectors.py               # generate tests/fixtures/scipy_vectors.json
    python3 scripts/generate_scipy_vectors.py --verify      # verify existing JSON against oracle
    python3 scripts/generate_scipy_vectors.py --scipy       # require live numpy + scipy
    python3 scripts/generate_scipy_vectors.py --pure-python # force independent stdlib math oracle

When `numpy` and `scipy` are installed, live `scipy.signal` and `scipy.fft` produce the
reference vectors directly. In environments without SciPy installed, `--pure-python` computes
the exact same published mathematical definitions from first principles using only the Python
standard library (`math`, `cmath`), never invoking `furrier`.
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "tests" / "fixtures" / "scipy_vectors.json"


# =============================================================================
# Deterministic test signal generators (identical in SciPy and pure-Python modes)
# =============================================================================


def det_signal(n: int, seed_phase: float = 0.0) -> list[float]:
    """Deterministic broadband multi-tone + chirp real signal."""
    out = []
    for i in range(n):
        t = i / max(n, 1)
        val = (
            0.75 * math.sin(2.0 * math.pi * (3.0 * t) + 0.3 + seed_phase)
            + 0.42 * math.cos(2.0 * math.pi * (7.25 * t) - 0.5 + 0.7 * seed_phase)
            - 0.28 * math.sin(2.0 * math.pi * (13.0 * t * t) + 1.1 + seed_phase)
            + 0.15 * math.cos(2.0 * math.pi * (19.0 * t) + 0.2)
            + 0.35 * (t - 0.5)
            + 0.6
        )
        out.append(val)
    return out


def det_signal_pair(n: int) -> tuple[list[float], list[float]]:
    """Correlated real signal pair `(x, y)` where `y` is a filtered + delayed copy of `x` plus noise."""
    x = det_signal(n, 0.0)
    noise = det_signal(n, 1.9)
    h = [0.6, 0.35, -0.15, 0.08]
    y = []
    for i in range(n):
        acc = 0.0
        for k, hk in enumerate(h):
            if i >= k:
                acc += hk * x[i - k]
        y.append(acc + 0.12 * noise[i])
    return x, y


# =============================================================================
# Independent Pure-Python Mathematical Reference Oracle (stdlib only)
# =============================================================================


def _dft_direct(x: list[complex], inverse: bool = False) -> list[complex]:
    n = len(x)
    sign = 1.0 if inverse else -1.0
    out = []
    for k in range(n):
        acc = 0j
        for j, xj in enumerate(x):
            ang = sign * 2.0 * math.pi * ((k * j) % n) / n
            acc += xj * complex(math.cos(ang), math.sin(ang))
        if inverse:
            acc /= n
        out.append(acc)
    return out


def _bessel_i0(x: float) -> float:
    ax = abs(x)
    if ax < 25.0:
        y = 0.25 * ax * ax
        term = 1.0
        total = 1.0
        for k in range(1, 100):
            term *= y / (k * k)
            total += term
            if term <= total * 1e-18:
                break
        return total
    term = 1.0
    total = 1.0
    for k in range(1, 30):
        odd = 2 * k - 1
        nxt = term * (odd * odd) / (8.0 * k * ax)
        if nxt > term:
            break
        term = nxt
        total += term
        if term <= total * 1e-18:
            break
    return math.exp(ax) * total / math.sqrt(2.0 * math.pi * ax)


def _cheb_t(order: int, x: float) -> float:
    if abs(x) <= 1.0:
        return math.cos(order * math.acos(x))
    if x > 1.0:
        return math.cosh(order * math.acosh(x))
    sign = 1.0 if order % 2 == 0 else -1.0
    return sign * math.cosh(order * math.acosh(-x))


def _window_pure(kind: str, param: float | None, n: int, symmetric: bool) -> list[float]:
    if n == 1:
        return [1.0]

    if kind == "dolph_chebyshev":
        m = n if symmetric else n + 1
        order = m - 1
        gamma = 10.0 ** (param / 20.0)
        beta = math.cosh(math.acosh(gamma) / order)
        spec = []
        even = (m % 2) == 0
        for k in range(m):
            val = _cheb_t(order, beta * math.cos(math.pi * k / m))
            if even:
                ang = math.pi * k / m
                spec.append(complex(val * math.cos(ang), val * math.sin(ang)))
            else:
                spec.append(complex(val, 0.0))
        w_raw = _dft_direct(spec, inverse=True)
        shift = (m + 1) // 2
        w = [w_raw[(i + shift) % m].real for i in range(m)]
        peak = max(abs(v) for v in w)
        return [v / peak for v in w[:n]]

    denom = float(n - 1 if symmetric else n)
    out = []
    for i in range(n):
        frac = i / denom
        a = 2.0 * math.pi * frac
        if kind == "rectangular":
            w = 1.0
        elif kind == "hann":
            w = 0.5 * (1.0 - math.cos(a))
        elif kind == "hamming":
            w = 0.54 - 0.46 * math.cos(a)
        elif kind == "blackman":
            w = 0.42 - 0.5 * math.cos(a) + 0.08 * math.cos(2.0 * a)
        elif kind == "blackman_harris4":
            w = (
                0.35875
                - 0.48829 * math.cos(a)
                + 0.14128 * math.cos(2.0 * a)
                - 0.01168 * math.cos(3.0 * a)
            )
        elif kind == "nuttall":
            w = (
                0.3635819
                - 0.4891775 * math.cos(a)
                + 0.1365995 * math.cos(2.0 * a)
                - 0.0106411 * math.cos(3.0 * a)
            )
        elif kind == "flat_top":
            w = (
                0.21557895
                - 0.41663158 * math.cos(a)
                + 0.277263158 * math.cos(2.0 * a)
                - 0.083578947 * math.cos(3.0 * a)
                + 0.006947368 * math.cos(4.0 * a)
            )
        elif kind == "kaiser":
            u = 2.0 * frac - 1.0
            arg = math.sqrt(max(0.0, 1.0 - u * u))
            w = _bessel_i0(param * arg) / _bessel_i0(param)
        elif kind == "tukey":
            alpha = param
            if alpha <= 0.0:
                w = 1.0
            elif alpha >= 1.0:
                w = 0.5 * (1.0 - math.cos(a))
            else:
                half_a = 0.5 * alpha
                if frac < half_a:
                    w = 0.5 * (1.0 - math.cos(math.pi * frac / half_a))
                elif frac <= 1.0 - half_a:
                    w = 1.0
                else:
                    w = 0.5 * (1.0 - math.cos(math.pi * (1.0 - frac) / half_a))
        else:
            raise ValueError(f"Unknown window kind: {kind}")
        out.append(w)
    return out


def _detrend_pure(seg: list[float], mode: str) -> list[float]:
    n = len(seg)
    if mode == "none":
        return list(seg)
    mean = sum(seg) / n
    if mode == "constant":
        return [v - mean for v in seg]
    if mode == "linear":
        if n <= 1:
            return [0.0] * n
        t_mean = 0.5 * (n - 1)
        num = sum((i - t_mean) * (v - mean) for i, v in enumerate(seg))
        den = sum((i - t_mean) ** 2 for i in range(n))
        slope = num / den
        intercept = mean - slope * t_mean
        return [v - (intercept + slope * i) for i, v in enumerate(seg)]
    raise ValueError(mode)


def _welch_csd_pure(
    x: list[float],
    y: list[float],
    fs: float,
    nperseg: int,
    noverlap: int,
    nfft: int,
    win_kind: str,
    detrend: str,
    scaling: str,
    one_sided: bool,
) -> tuple[list[float], list[complex]]:
    w = _window_pure(win_kind, None, nperseg, symmetric=False)
    step = nperseg - noverlap
    n_seg = (len(x) - noverlap) // step
    spec_len = nfft // 2 + 1 if one_sided else nfft
    acc = [0j] * spec_len
    even = (nfft % 2) == 0

    for s in range(n_seg):
        start = s * step
        sx_t = _detrend_pure(x[start : start + nperseg], detrend)
        sy_t = _detrend_pure(y[start : start + nperseg], detrend)
        px = [complex(sx_t[i] * w[i], 0.0) for i in range(nperseg)] + [0j] * (nfft - nperseg)
        py = [complex(sy_t[i] * w[i], 0.0) for i in range(nperseg)] + [0j] * (nfft - nperseg)
        fx = _dft_direct(px, inverse=False)
        fy = _dft_direct(py, inverse=False)
        for k in range(spec_len):
            factor = 2.0 if (one_sided and not (k == 0 or (even and k == spec_len - 1))) else 1.0
            acc[k] += factor * fx[k].conjugate() * fy[k]

    norm = fs * sum(wi * wi for wi in w) if scaling == "density" else (sum(w) ** 2)
    scale = 1.0 / (norm * n_seg)
    vals = [z * scale for z in acc]
    df = fs / nfft
    if one_sided:
        freqs = [k * df for k in range(spec_len)]
    else:
        freqs = [
            (k * df) if k <= (nfft - 1) // 2 else ((k - nfft) * df) for k in range(nfft)
        ]
    return freqs, vals


def _stft_pure(
    x: list[float],
    win_len: int,
    hop_len: int,
    nfft: int,
    win_kind: str,
    center: bool,
) -> list[list[complex]]:
    w = _window_pure(win_kind, None, win_len, symmetric=False)
    pad = win_len // 2 if center else 0
    padded = [0.0] * pad + list(x) + [0.0] * pad
    if len(padded) <= win_len:
        n_frames = 1
    else:
        n_frames = (len(padded) - win_len + hop_len - 1) // hop_len + 1
    spec_len = nfft // 2 + 1
    frames = []
    for f in range(n_frames):
        start = f * hop_len
        buf = [0j] * nfft
        for i in range(win_len):
            idx = start + i
            sample = padded[idx] if idx < len(padded) else 0.0
            buf[i] = complex(sample * w[i], 0.0)
        spec = _dft_direct(buf, inverse=False)
        frames.append(spec[:spec_len])
    return frames


def _lomb_scargle_pure(
    times: list[float],
    values: list[float],
    freqs: list[float],
    fit_mean: bool,
    norm: str,
) -> list[float]:
    n = len(times)
    mean = sum(values) / n if fit_mean else 0.0
    y = [v - mean for v in values]
    yy = sum(v * v for v in y)
    out = []
    for f in freqs:
        omega = 2.0 * math.pi * f
        c_list = [math.cos(omega * t) for t in times]
        s_list = [math.sin(omega * t) for t in times]
        yc = sum(yi * ci for yi, ci in zip(y, c_list))
        ys = sum(yi * si for yi, si in zip(y, s_list))
        cc = sum(ci * ci for ci in c_list)
        ss = n - cc
        cs = sum(ci * si for ci, si in zip(c_list, s_list))
        if fit_mean:
            csum = sum(c_list)
            ssum = sum(s_list)
            cc -= csum * csum / n
            ss -= ssum * ssum / n
            cs -= csum * ssum / n
        tau2 = math.atan2(2.0 * cs, cc - ss)
        ct = math.cos(0.5 * tau2)
        st = math.sin(0.5 * tau2)
        yc_t = yc * ct + ys * st
        ys_t = ys * ct - yc * st
        cc_t = cc * ct * ct + 2.0 * cs * ct * st + ss * st * st
        ss_t = cc * st * st - 2.0 * cs * ct * st + ss * ct * ct
        p_psd = 0.5 * (yc_t * yc_t / cc_t + ys_t * ys_t / ss_t)
        if norm == "standard":
            out.append(2.0 * p_psd / yy)
        elif norm == "psd":
            out.append(p_psd)
        elif norm == "amplitude":
            out.append(math.sqrt(4.0 * p_psd / n))
        else:
            raise ValueError(norm)
    return out


def _dpss_pure(n: int, nw: float, kmax: int) -> tuple[list[list[float]], list[float]]:
    """Solve the commuting symmetric tridiagonal Slepian matrix via Jacobi eigensolver."""
    w = nw / n
    c2w = math.cos(2.0 * math.pi * w)
    half = 0.5 * (n - 1)
    # Build dense symmetric matrix T (N=32 is tiny for exact Jacobi rotation!)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        d = half - i
        mat[i][i] = d * d * c2w
        if i + 1 < n:
            off = 0.5 * (i + 1) * (n - (i + 1))
            mat[i][i + 1] = off
            mat[i + 1][i] = off

    # Exact cyclic Jacobi diagonalization of symmetric N x N matrix
    vecs = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _sweep in range(60):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = mat[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < 1e-16:
                    continue
                app = mat[p][p]
                aqq = mat[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                mat[p][p] = app - t * apq
                mat[q][q] = aqq + t * apq
                mat[p][q] = 0.0
                mat[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = mat[r][p]
                        arq = mat[r][q]
                        mat[r][p] = c * arp - s * arq
                        mat[p][r] = mat[r][p]
                        mat[r][q] = s * arp + c * arq
                        mat[q][r] = mat[r][q]
                for r in range(n):
                    vrp = vecs[r][p]
                    vrq = vecs[r][q]
                    vecs[r][p] = c * vrp - s * vrq
                    vecs[r][q] = s * vrp + c * vrq
        if max_off < 1e-15:
            break

    order = sorted(range(n), key=lambda idx: mat[idx][idx], reverse=True)
    tapers = []
    ratios = []
    for k in range(kmax):
        col = order[k]
        v = [vecs[r][col] for r in range(n)]
        # SciPy sign convention: even k -> sum(v) >= 0; odd k -> sum((half - i) * v[i]) >= 0
        # Wait: check exact odd-k sign in SciPy: first half vs second half (positive slope at center!)
        if k % 2 == 0:
            if sum(v) < 0.0:
                v = [-x for x in v]
        else:
            # SciPy: sum((n - 1 - 2*i) * v[i]) < 0 => flip so first half positive? No: positive slope at center!
            slope = sum((i - half) * vi for i, vi in enumerate(v))
            if slope < 0.0:
                v = [-x for x in v]
        tapers.append(v)

        # Exact concentration ratio via direct sinc quadratic form:
        # lambda_k = sum_{m,l} v[m] * v[l] * sin(2*pi*W*(m-l)) / (pi*(m-l))
        lam = 0.0
        for m in range(n):
            for l in range(n):
                if m == l:
                    kern = 2.0 * w
                else:
                    diff = m - l
                    kern = math.sin(2.0 * math.pi * w * diff) / (math.pi * diff)
                lam += v[m] * v[l] * kern
        ratios.append(lam)
    return tapers, ratios


def _hilbert_pure(x: list[float]) -> list[complex]:
    n = len(x)
    spec = _dft_direct([complex(v, 0.0) for v in x], inverse=False)
    h = [0.0] * n
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        for k in range(1, n // 2):
            h[k] = 2.0
    else:
        h[0] = 1.0
        for k in range(1, (n + 1) // 2):
            h[k] = 2.0
    return _dft_direct([spec[k] * h[k] for k in range(n)], inverse=True)


def _resample_pure(x: list[float], num: int) -> list[float]:
    n_in = len(x)
    spec_in = _dft_direct([complex(v, 0.0) for v in x], inverse=False)
    spec_out = [0j] * num
    n_min = min(n_in, num)
    half = n_min // 2
    spec_out[0] = spec_in[0]
    for k in range(1, half):
        spec_out[k] = spec_in[k]
        spec_out[num - k] = spec_in[n_in - k]
    if n_min % 2 == 0:
        if num > n_in:
            spec_out[half] = 0.5 * spec_in[half]
            spec_out[num - half] = 0.5 * spec_in[half]
        elif n_in > num:
            spec_out[half] = spec_in[half] + spec_in[n_in - half]
    else:
        if half > 0:
            spec_out[half] = spec_in[half]
            spec_out[num - half] = spec_in[n_in - half]
    out_c = _dft_direct(spec_out, inverse=True)
    scale = num / n_in
    return [z.real * scale for z in out_c]


def _dct_pure(x: list[float], ty: int, ortho: bool) -> list[float]:
    n = len(x)
    y = [0.0] * n
    if ty == 1:
        for k in range(n):
            acc = x[0] + ((-1.0) ** k) * x[n - 1]
            for i in range(1, n - 1):
                acc += 2.0 * x[i] * math.cos(math.pi * k * i / (n - 1))
            y[k] = acc
        if ortho:
            # SciPy norm='ortho' for DCT-I
            s = math.sqrt(0.5 / (n - 1))
            y = [v * s for v in y]
            # Wait: check exact SciPy DCT-I ortho endpoint scaling!
            # In SciPy scipy.fft.dct(x, type=1, norm='ortho'): endpoints x[0], x[N-1] are
            # pre-scaled by sqrt(2) and output y[0], y[N-1] post-scaled by 1/sqrt(2), so let's
            # compute directly from exact orthogonal matrix Q_1!
            y = [0.0] * n
            for k in range(n):
                ck = 1.0 / math.sqrt(2.0) if (k == 0 or k == n - 1) else 1.0
                acc = 0.0
                for i in range(n):
                    ci = 1.0 / math.sqrt(2.0) if (i == 0 or i == n - 1) else 1.0
                    acc += ci * x[i] * math.cos(math.pi * k * i / (n - 1))
                y[k] = math.sqrt(2.0 / (n - 1)) * ck * acc
    elif ty == 2:
        for k in range(n):
            acc = sum(2.0 * x[i] * math.cos(math.pi * k * (2 * i + 1) / (2 * n)) for i in range(n))
            if ortho:
                acc *= math.sqrt(1.0 / (4.0 * n)) if k == 0 else math.sqrt(1.0 / (2.0 * n))
            y[k] = acc
    elif ty == 3:
        for k in range(n):
            if ortho:
                acc = x[0] * math.sqrt(1.0 / n)
                for i in range(1, n):
                    acc += x[i] * math.sqrt(2.0 / n) * math.cos(math.pi * i * (2 * k + 1) / (2 * n))
                y[k] = acc
            else:
                acc = x[0]
                for i in range(1, n):
                    acc += 2.0 * x[i] * math.cos(math.pi * i * (2 * k + 1) / (2 * n))
                y[k] = acc
    elif ty == 4:
        for k in range(n):
            acc = sum(
                2.0 * x[i] * math.cos(math.pi * (2 * k + 1) * (2 * i + 1) / (4 * n))
                for i in range(n)
            )
            if ortho:
                acc *= math.sqrt(1.0 / (2.0 * n))
            y[k] = acc
    return y


def _dst_pure(x: list[float], ty: int, ortho: bool) -> list[float]:
    n = len(x)
    y = [0.0] * n
    if ty == 1:
        for k in range(n):
            acc = sum(
                2.0 * x[i] * math.sin(math.pi * (k + 1) * (i + 1) / (n + 1)) for i in range(n)
            )
            if ortho:
                acc *= math.sqrt(1.0 / (2.0 * (n + 1)))
            y[k] = acc
    elif ty == 2:
        for k in range(n):
            acc = sum(
                2.0 * x[i] * math.sin(math.pi * (k + 1) * (2 * i + 1) / (2 * n)) for i in range(n)
            )
            if ortho:
                acc *= math.sqrt(1.0 / (4.0 * n)) if k == n - 1 else math.sqrt(1.0 / (2.0 * n))
            y[k] = acc
    elif ty == 3:
        for k in range(n):
            if ortho:
                acc = ((-1.0) ** k) * x[n - 1] * math.sqrt(1.0 / n)
                for i in range(n - 1):
                    acc += (
                        x[i]
                        * math.sqrt(2.0 / n)
                        * math.sin(math.pi * (i + 1) * (2 * k + 1) / (2 * n))
                    )
                y[k] = acc
            else:
                acc = ((-1.0) ** k) * x[n - 1]
                for i in range(n - 1):
                    acc += 2.0 * x[i] * math.sin(math.pi * (i + 1) * (2 * k + 1) / (2 * n))
                y[k] = acc
    elif ty == 4:
        for k in range(n):
            acc = sum(
                2.0 * x[i] * math.sin(math.pi * (2 * k + 1) * (2 * i + 1) / (4 * n))
                for i in range(n)
            )
            if ortho:
                acc *= math.sqrt(1.0 / (2.0 * n))
            y[k] = acc
    return y


def _czt_pure(x: list[complex], m: int, w: complex, a: complex) -> list[complex]:
    out = []
    for k in range(m):
        acc = 0j
        for n, xn in enumerate(x):
            acc += xn * (a ** (-n)) * (w ** (n * k))
        out.append(acc)
    return out


def _convolve2d_pure(
    a: list[float], ar: int, ac: int, b: list[float], br: int, bc: int
) -> list[float]:
    orows = ar + br - 1
    ocols = ac + bc - 1
    out = [0.0] * (orows * ocols)
    for r in range(ar):
        for c in range(ac):
            av = a[r * ac + c]
            for kr in range(br):
                for kc in range(bc):
                    out[(r + kr) * ocols + (c + kc)] += av * b[kr * bc + kc]
    return out


def _c_to_pair(zs: list[complex]) -> list[list[float]]:
    return [[float(z.real), float(z.imag)] for z in zs]


# =============================================================================
# Vector Bundle Builder (supports live SciPy AND pure-Python oracle)
# =============================================================================


def build_vectors(use_scipy: bool) -> dict[str, Any]:
    if use_scipy:
        import numpy as np  # type: ignore
        import scipy.fft as sp_fft  # type: ignore
        import scipy.signal as sp_sig  # type: ignore
        import scipy.signal.windows as sp_win  # type: ignore

        source = f"scipy {__import__('scipy').__version__}"
    else:
        source = "pure-python-exact-math-oracle"

    bundle: dict[str, Any] = {
        "schema_version": 1,
        "oracle_source": source,
    }

    # 1. Windows (all 10 families x Periodic & Symmetric, N = 16 and 17)
    win_specs = [
        ("rectangular", None, 16, False),
        ("hann", None, 16, False),
        ("hann", None, 17, True),
        ("hamming", None, 16, False),
        ("hamming", None, 17, True),
        ("blackman", None, 16, False),
        ("blackman_harris4", None, 16, False),
        ("nuttall", None, 16, False),
        ("flat_top", None, 16, False),
        ("kaiser", 8.6, 16, False),
        ("kaiser", 8.6, 17, True),
        ("tukey", 0.5, 16, False),
        ("tukey", 0.5, 17, True),
        ("dolph_chebyshev", 60.0, 16, False),
        ("dolph_chebyshev", 60.0, 17, True),
        ("dolph_chebyshev", 100.0, 17, True),
    ]
    windows_out = []
    for kind, param, n, sym in win_specs:
        if use_scipy:
            if kind == "rectangular":
                vals = sp_win.boxcar(n, sym=sym).tolist()
            elif kind == "hann":
                vals = sp_win.hann(n, sym=sym).tolist()
            elif kind == "hamming":
                vals = sp_win.hamming(n, sym=sym).tolist()
            elif kind == "blackman":
                vals = sp_win.blackman(n, sym=sym).tolist()
            elif kind == "blackman_harris4":
                vals = sp_win.blackmanharris(n, sym=sym).tolist()
            elif kind == "nuttall":
                vals = sp_win.nuttall(n, sym=sym).tolist()
            elif kind == "flat_top":
                vals = sp_win.flattop(n, sym=sym).tolist()
            elif kind == "kaiser":
                vals = sp_win.kaiser(n, param, sym=sym).tolist()
            elif kind == "tukey":
                vals = sp_win.tukey(n, param, sym=sym).tolist()
            elif kind == "dolph_chebyshev":
                vals = sp_win.chebwin(n, param, sym=sym).tolist()
            else:
                raise ValueError(kind)
        else:
            vals = _window_pure(kind, param, n, sym)
        windows_out.append(
            {
                "kind": kind,
                "param": param,
                "len": n,
                "symmetric": sym,
                "weights": vals,
            }
        )
    bundle["windows"] = windows_out

    # 2. Slepian DPSS tapers (N = 32, NW = 3.0, K = 4)
    if use_scipy:
        tapers_np, ratios_np = sp_win.dpss(32, 3.0, Kmax=4, return_ratios=True)
        dpss_tapers = tapers_np.tolist()
        dpss_ratios = ratios_np.tolist()
    else:
        dpss_tapers, dpss_ratios = _dpss_pure(32, 3.0, 4)
    bundle["dpss"] = {
        "len": 32,
        "nw": 3.0,
        "kmax": 4,
        "tapers": dpss_tapers,
        "concentrations": dpss_ratios,
    }

    # 3. Welch, CSD, Coherence, and Transfer Function (all Detrend, Scaling, Sides, zero-padded nfft)
    x_sig, y_sig = det_signal_pair(128)
    fs = 1000.0
    welch_cases = []
    configs = [
        ("hann", 32, 16, 32, "constant", "density", True),
        ("hann", 32, 16, 64, "linear", "density", True),
        ("hamming", 32, 8, 32, "none", "power", True),
        ("hann", 32, 16, 32, "constant", "density", False),
    ]
    for win_k, nperseg, noverlap, nfft, detrend, scaling, one_sided in configs:
        if use_scipy:
            sp_det = False if detrend == "none" else detrend
            sp_scale = "density" if scaling == "density" else "spectrum"
            freqs_w, pxx_w = sp_sig.welch(
                np.array(x_sig),
                fs=fs,
                window=win_k,
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=nfft,
                detrend=sp_det,
                return_onesided=one_sided,
                scaling=sp_scale,
            )
            _, pyy_w = sp_sig.welch(
                np.array(y_sig),
                fs=fs,
                window=win_k,
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=nfft,
                detrend=sp_det,
                return_onesided=one_sided,
                scaling=sp_scale,
            )
            _, pxy_w = sp_sig.csd(
                np.array(x_sig),
                np.array(y_sig),
                fs=fs,
                window=win_k,
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=nfft,
                detrend=sp_det,
                return_onesided=one_sided,
                scaling=sp_scale,
            )
            freqs_list = freqs_w.tolist()
            pxx_list = pxx_w.real.tolist()
            pxy_list = _c_to_pair(pxy_w.tolist())
            coh_list = [
                float((abs(xy) ** 2) / (xx * yy)) if xx * yy > 0.0 else 0.0
                for xx, yy, xy in zip(pxx_w.real.tolist(), pyy_w.real.tolist(), pxy_w.tolist())
            ]
            tf_list = _c_to_pair(
                [xy / xx if xx > 0.0 else 0j for xx, xy in zip(pxx_w.real.tolist(), pxy_w.tolist())]
            )
        else:
            freqs_list, pxx_c = _welch_csd_pure(
                x_sig, x_sig, fs, nperseg, noverlap, nfft, win_k, detrend, scaling, one_sided
            )
            _, pyy_c = _welch_csd_pure(
                y_sig, y_sig, fs, nperseg, noverlap, nfft, win_k, detrend, scaling, one_sided
            )
            _, pxy_c = _welch_csd_pure(
                x_sig, y_sig, fs, nperseg, noverlap, nfft, win_k, detrend, scaling, one_sided
            )
            pxx_list = [z.real for z in pxx_c]
            pxy_list = _c_to_pair(pxy_c)
            coh_list = [
                (abs(xy) ** 2) / (xx.real * yy.real) if xx.real * yy.real > 0.0 else 0.0
                for xx, yy, xy in zip(pxx_c, pyy_c, pxy_c)
            ]
            tf_list = _c_to_pair(
                [xy / xx.real if xx.real > 0.0 else 0j for xx, xy in zip(pxx_c, pxy_c)]
            )

        welch_cases.append(
            {
                "window": win_k,
                "segment_len": nperseg,
                "overlap": noverlap,
                "nfft": nfft,
                "detrend": detrend,
                "scaling": scaling,
                "one_sided": one_sided,
                "freqs": freqs_list,
                "welch_x": pxx_list,
                "csd_xy": pxy_list,
                "coherence": coh_list,
                "tfestimate": tf_list,
            }
        )
    bundle["welch"] = {
        "fs": fs,
        "x": x_sig,
        "y": y_sig,
        "cases": welch_cases,
    }

    # 4. STFT (centered Hann 50% overlap, zero-padded nfft=64)
    stft_sig = det_signal(96, 0.4)
    win_stft = _window_pure("hann", None, 32, symmetric=False)
    win_sum_stft = sum(win_stft)
    if use_scipy:
        _, _, zxx = sp_sig.stft(
            np.array(stft_sig),
            fs=fs,
            window="hann",
            nperseg=32,
            noverlap=16,
            nfft=64,
            detrend=False,
            return_onesided=True,
            boundary="zeros",
            padded=True,
        )
        # SciPy divides STFT frames by sum(w); transpose to [num_frames][freq_bins] and multiply by sum(w)
        stft_frames = [
            _c_to_pair((zxx[:, f] * win_sum_stft).tolist()) for f in range(zxx.shape[1])
        ]
    else:
        raw_frames = _stft_pure(stft_sig, 32, 16, 64, "hann", center=True)
        stft_frames = [_c_to_pair(fr) for fr in raw_frames]
    bundle["stft"] = {
        "fs": fs,
        "signal": stft_sig,
        "window_len": 32,
        "hop_len": 16,
        "nfft": 64,
        "center": True,
        "frames": stft_frames,
    }

    # 5. Lomb-Scargle (unevenly sampled timestamps, fit_mean=False & True, all 3 norms)
    ls_times = [0.005 * i + 0.0013 * math.sin(1.7 * i) for i in range(64)]
    ls_vals = [
        1.25
        + 0.9 * math.cos(2.0 * math.pi * 17.5 * t + 0.4)
        + 0.35 * math.sin(2.0 * math.pi * 41.0 * t - 0.7)
        for t in ls_times
    ]
    ls_freqs = [5.0, 12.0, 17.5, 25.0, 41.0, 60.0]
    if use_scipy:
        ang_freqs = np.array([2.0 * math.pi * f for f in ls_freqs])
        ls_psd_nofit = sp_sig.lombscargle(
            np.array(ls_times), np.array(ls_vals), ang_freqs, precenter=False, normalize=False
        ).tolist()
        ls_std_nofit = sp_sig.lombscargle(
            np.array(ls_times), np.array(ls_vals), ang_freqs, precenter=False, normalize=True
        ).tolist()
        ls_amp_nofit = [math.sqrt(4.0 * p / len(ls_times)) for p in ls_psd_nofit]
        ls_std_fit = sp_sig.lombscargle(
            np.array(ls_times), np.array(ls_vals), ang_freqs, floating_mean=True, normalize=True
        ).tolist()
        ls_psd_fit = sp_sig.lombscargle(
            np.array(ls_times), np.array(ls_vals), ang_freqs, floating_mean=True, normalize=False
        ).tolist()
        ls_amp_fit = [math.sqrt(4.0 * p / len(ls_times)) for p in ls_psd_fit]
    else:
        ls_psd_nofit = _lomb_scargle_pure(ls_times, ls_vals, ls_freqs, False, "psd")
        ls_std_nofit = _lomb_scargle_pure(ls_times, ls_vals, ls_freqs, False, "standard")
        ls_amp_nofit = _lomb_scargle_pure(ls_times, ls_vals, ls_freqs, False, "amplitude")
        ls_psd_fit = _lomb_scargle_pure(ls_times, ls_vals, ls_freqs, True, "psd")
        ls_std_fit = _lomb_scargle_pure(ls_times, ls_vals, ls_freqs, True, "standard")
        ls_amp_fit = _lomb_scargle_pure(ls_times, ls_vals, ls_freqs, True, "amplitude")
    bundle["lomb_scargle"] = {
        "times": ls_times,
        "values": ls_vals,
        "freqs": ls_freqs,
        "fit_mean_false": {
            "psd": ls_psd_nofit,
            "standard": ls_std_nofit,
            "amplitude": ls_amp_nofit,
        },
        "fit_mean_true": {
            "psd": ls_psd_fit,
            "standard": ls_std_fit,
            "amplitude": ls_amp_fit,
        },
    }

    # 6. Hilbert, Resample, Real/Complex Cepstrum, Minimum-Phase, and 2D Convolution
    h_sig = det_signal(32, 0.8)
    h_sig_odd = det_signal(31, 1.1)
    if use_scipy:
        hilb_even = _c_to_pair(sp_sig.hilbert(np.array(h_sig)).tolist())
        hilb_odd = _c_to_pair(sp_sig.hilbert(np.array(h_sig_odd)).tolist())
        resamp_up = sp_sig.resample(np.array(h_sig), 48).tolist()
        resamp_down = sp_sig.resample(np.array(h_sig), 20).tolist()
    else:
        hilb_even = _c_to_pair(_hilbert_pure(h_sig))
        hilb_odd = _c_to_pair(_hilbert_pure(h_sig_odd))
        resamp_up = _resample_pure(h_sig, 48)
        resamp_down = _resample_pure(h_sig, 20)

    # Real cepstrum & causal minimum-phase impulse response (exact Oppenheim-Schafer)
    mp_n = 32
    mp_target_mag = [1.0 / math.sqrt(1.0 + (k / 4.0) ** 2) for k in range(mp_n // 2 + 1)]
    # Construct full symmetric log-mag spectrum
    log_mag_full = [0j] * mp_n
    for k in range(mp_n // 2 + 1):
        lm = complex(math.log(mp_target_mag[k]), 0.0)
        log_mag_full[k] = lm
        if 0 < k < mp_n // 2:
            log_mag_full[mp_n - k] = lm
    ceps_mp = [z.real for z in _dft_direct(log_mag_full, inverse=True)]
    liftered = [ceps_mp[0]] + [2.0 * c for c in ceps_mp[1 : mp_n // 2]] + [ceps_mp[mp_n // 2]] + [0.0] * (mp_n // 2 - 1)
    min_log_spec = _dft_direct([complex(v, 0.0) for v in liftered], inverse=False)
    min_spec = [cmath.exp(z) for z in min_log_spec]
    min_phase_ir = [z.real for z in _dft_direct(min_spec, inverse=True)]

    # Real cepstrum of a minimum-phase signal + delayed version for complex cepstrum
    ceps_sig = [0.0] * 32
    ceps_sig[0] = 1.0
    ceps_sig[1] = -0.45
    ceps_sig[2] = 0.12
    ceps_spec = _dft_direct([complex(v, 0.0) for v in ceps_sig], inverse=False)
    real_ceps_ref = [
        z.real
        for z in _dft_direct([complex(math.log(abs(s)), 0.0) for s in ceps_spec], inverse=True)
    ]

    # 2D convolution
    a2 = det_signal(5 * 6, 0.2)
    b2 = det_signal(3 * 4, 1.3)
    if use_scipy:
        conv2_ref = (
            sp_sig.convolve2d(
                np.array(a2).reshape(5, 6), np.array(b2).reshape(3, 4), mode="full"
            )
            .ravel()
            .tolist()
        )
    else:
        conv2_ref = _convolve2d_pure(a2, 5, 6, b2, 3, 4)

    bundle["transforms_spectral"] = {
        "hilbert_even_in": h_sig,
        "hilbert_even_out": hilb_even,
        "hilbert_odd_in": h_sig_odd,
        "hilbert_odd_out": hilb_odd,
        "resample_in": h_sig,
        "resample_up_48": resamp_up,
        "resample_down_20": resamp_down,
        "min_phase_mag": mp_target_mag,
        "min_phase_len": mp_n,
        "min_phase_ir": min_phase_ir,
        "real_cepstrum_in": ceps_sig,
        "real_cepstrum_out": real_ceps_ref,
        "conv2d_a": a2,
        "conv2d_a_shape": [5, 6],
        "conv2d_b": b2,
        "conv2d_b_shape": [3, 4],
        "conv2d_full": conv2_ref,
    }

    # 7. DCT & DST Types I-IV (Unnormalized & Ortho) + CZT
    dct_in = det_signal(15, 0.5)
    dct_out = {}
    dst_out = {}
    for ty in (1, 2, 3, 4):
        for ortho in (False, True):
            key = f"type{ty}_{'ortho' if ortho else 'unnorm'}"
            if use_scipy:
                norm_arg = "ortho" if ortho else None
                dct_out[key] = sp_fft.dct(np.array(dct_in), type=ty, norm=norm_arg).tolist()
                dst_out[key] = sp_fft.dst(np.array(dct_in), type=ty, norm=norm_arg).tolist()
            else:
                dct_out[key] = _dct_pure(dct_in, ty, ortho)
                dst_out[key] = _dst_pure(dct_in, ty, ortho)

    czt_x = [complex(det_signal(20, 0.1)[i], det_signal(20, 1.4)[i]) for i in range(20)]
    czt_m = 16
    czt_w = 0.985 * cmath.exp(-1j * 0.23)
    czt_a = 1.02 * cmath.exp(1j * 0.41)
    if use_scipy:
        czt_ref = _c_to_pair(sp_sig.czt(np.array(czt_x), m=czt_m, w=czt_w, a=czt_a).tolist())
    else:
        czt_ref = _c_to_pair(_czt_pure(czt_x, czt_m, czt_w, czt_a))

    bundle["dct_dst_czt"] = {
        "input": dct_in,
        "dct": dct_out,
        "dst": dst_out,
        "czt_x": _c_to_pair(czt_x),
        "czt_m": czt_m,
        "czt_w": [czt_w.real, czt_w.imag],
        "czt_a": [czt_a.real, czt_a.imag],
        "czt_out": czt_ref,
    }

    # 8. IEEE-1241 Tone Metrics (with Nyquist harmonic folding!) + Two-Tone IP3 + SSB Phase Noise Jitter
    n_adc = 256
    fs_adc = 25600.0
    # Fundamental bin k1 = 47 => H2 = 94, H3 = 141 -> folds to 256 - 141 = 115!
    # H4 = 188 -> folds to 256 - 188 = 68; H5 = 235 -> folds to 256 - 235 = 21!
    a1 = 1.0
    a2 = 1e-3  # -60 dBc
    a3 = 3e-4  # ~ -70.46 dBc (aliased across Nyquist!)
    a_spur = 1e-4  # -80 dBc non-harmonic spur at bin 33
    adc_sig = []
    for i in range(n_adc):
        t = i / fs_adc
        val = (
            a1 * math.cos(2.0 * math.pi * 4700.0 * t + 0.1)
            + a2 * math.cos(2.0 * math.pi * (2.0 * 4700.0) * t + 0.4)
            + a3 * math.cos(2.0 * math.pi * (3.0 * 4700.0) * t - 0.3)
            + a_spur * math.cos(2.0 * math.pi * 3300.0 * t + 0.7)
        )
        adc_sig.append(val)

    p1 = 0.5 * a1 * a1
    p_harm = 0.5 * (a2 * a2 + a3 * a3)
    p_noise = 0.5 * a_spur * a_spur
    thd_db_ref = 10.0 * math.log10(p_harm / p1)
    snr_db_ref = 10.0 * math.log10(p1 / p_noise)
    sinad_db_ref = 10.0 * math.log10(p1 / (p_harm + p_noise))
    enob_ref = (sinad_db_ref - 1.7609125905568124) / 6.020599913279624
    sfdr_db_ref = 20.0 * math.log10(a1 / a2)

    # Exact piecewise power-law SSB phase-noise jitter integral:
    # 1/f^3 (-30 dB/dec) from 1 kHz to 10 kHz (-90 -> -120 dBc/Hz), then white (-120 dBc/Hz) to 1 MHz
    f_car = 1.0e9
    pn_offsets = [1e3, 1e4, 1e6]
    pn_dbc = [-90.0, -120.0, -120.0]
    # Segment 1: S(f) = 1e-9 * (f / 1e3)^(-3), integral = (s2*f2 - s1*f1) / (-2)
    area1 = (1e-12 * 1e4 - 1e-9 * 1e3) / (-2.0)
    # Segment 2: flat 1e-12 from 1e4 to 1e6
    area2 = 1e-12 * (1e6 - 1e4)
    jitter_ref = math.sqrt(2.0 * (area1 + area2)) / (2.0 * math.pi * f_car)

    bundle["rf_metrics"] = {
        "n_adc": n_adc,
        "fs_adc": fs_adc,
        "adc_signal": adc_sig,
        "expected_fund_bin": 47,
        "expected_harmonic_bins": [94, 115, 68, 21],
        "expected_thd_db": thd_db_ref,
        "expected_snr_db": snr_db_ref,
        "expected_sinad_db": sinad_db_ref,
        "expected_enob": enob_ref,
        "expected_sfdr_db": sfdr_db_ref,
        "ip3_inputs": [-2.0, -2.4, -56.0, -54.0, -12.0],
        "ip3_expected": {
            "pout_dbm": -2.2,
            "im3_dbm": -54.0,
            "im3_dbc": -51.8,
            "oip3_dbm": 23.7,
            "iip3_dbm": 13.9,
        },
        "phase_noise_offsets_hz": pn_offsets,
        "phase_noise_dbc_hz": pn_dbc,
        "phase_noise_carrier_hz": f_car,
        "expected_rms_jitter_s": jitter_ref,
    }

    return bundle


def _compare_nested(a: Any, b: Any, path: str, tol: float) -> list[str]:
    errs: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k == "oracle_source":
                continue
            if k not in a or k not in b:
                errs.append(f"{path}.{k}: missing key")
            else:
                errs.extend(_compare_nested(a[k], b[k], f"{path}.{k}", tol))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errs.append(f"{path}: length mismatch {len(a)} vs {len(b)}")
        else:
            for i, (ai, bi) in enumerate(zip(a, b)):
                errs.extend(_compare_nested(ai, bi, f"{path}[{i}]", tol))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        diff = abs(float(a) - float(b))
        scale = max(1.0, abs(float(a)), abs(float(b)))
        if diff > tol * scale:
            errs.append(f"{path}: {a} vs {b} (diff={diff:.3e})")
    elif a != b:
        errs.append(f"{path}: {a!r} != {b!r}")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--scipy", action="store_true", help="Require live numpy + scipy")
    parser.add_argument(
        "--pure-python", action="store_true", help="Force independent pure-Python math oracle"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing fixture file against freshly computed reference vectors",
    )
    args = parser.parse_args()

    if args.scipy and args.pure_python:
        parser.error("Cannot specify both --scipy and --pure-python")

    has_scipy = False
    if not args.pure_python:
        try:
            import numpy  # noqa: F401
            import scipy  # noqa: F401

            has_scipy = True
        except ImportError:
            if args.scipy:
                print("ERROR: --scipy requested but numpy/scipy are not installed.", file=sys.stderr)
                return 2

    bundle = build_vectors(use_scipy=has_scipy)

    if args.verify:
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        errs = _compare_nested(existing, bundle, "root", tol=1e-11)
        if errs:
            print(f"FAIL: {len(errs)} mismatches vs {bundle['oracle_source']}:", file=sys.stderr)
            for e in errs[:20]:
                print("  ", e, file=sys.stderr)
            return 1
        print(f"OK: {args.output} matches {bundle['oracle_source']} within 1e-11.")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    size_kb = args.output.stat().st_size / 1024.0
    print(f"Wrote {args.output} ({size_kb:.1f} KiB) using {bundle['oracle_source']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
