# furrier-spectral

Spectral analysis and DSP utilities built on `furrier-core`:

- Window functions (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris4`,
  `Nuttall`, `FlatTop`, overflow-safe `Kaiser`, `Tukey`, `DolphChebyshev`) for real and complex data
- Reinsch-stabilized Goertzel, exact piecewise-linear Filon quadrature (`fourier_tone`,
  `FilonHarmonicPlan`), and uniform resampling (`resample_uniform`)
- Phase unwrapping and group delay (`group_delay`, `group_delay_hz`, `group_delay_deg_hz`,
  `group_delay_from_response`)
- Reusable `WelchPlan`, real/complex periodogram & Welch PSD, `csd`, `coherence`, `tfestimate`,
  and band-power / integrated-RMS / log-band noise-shaping slope helpers
- `StftPlan` (`STFT`/`ISTFT`) with `COLA` and `NOLA` verification and `MatrixView` access
- 1D/2D FFT convolution, reusable `FftConvolver`, real/complex correlation, and Hilbert transform
- IEEE-1241 RF/ADC tone metrics (`SNR`, `THD`, `SINAD`, `SFDR`, `ENOB`, `dBFS`, OSR bands),
  pure-phasor THD/IP3 helpers, and `RealTorusPlan` for multi-tone Harmonic Balance
