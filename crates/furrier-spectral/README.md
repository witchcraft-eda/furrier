# furrier-spectral

`no_std + alloc`-compatible spectral analysis and DSP utilities built on `furrier-core`:

- Window functions (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris4`,
  `Nuttall`, `FlatTop`, overflow-safe `Kaiser`, `Tukey`, `DolphChebyshev`) for real and complex data
- Reinsch-stabilized Goertzel, exact piecewise-linear Filon quadrature (`fourier_tone`,
  `FilonHarmonicPlan`), and uniform resampling (`resample_uniform`)
- Phase unwrapping and group delay (`group_delay`, `group_delay_hz`, `group_delay_deg_hz`,
  `group_delay_from_response`)
- Reusable `WelchPlan`, real/complex periodogram & Welch PSD, `csd`, `coherence`, `tfestimate`,
  and band-power / integrated-RMS / log-band noise-shaping slope helpers
- `StftPlan` (`STFT`/`ISTFT`) with `COLA`/`NOLA` checks and `MatrixView` access, plus streaming
  `StreamingWelch`, `StreamingStft`, `StreamingIstft`, and zero-latency UPOLS `PartitionedConvolver`
- Floating-mean / classical exact & $O((N + M) \log M)$ Press–Rybicki fast Lomb–Scargle
  periodograms (`lomb_scargle`, `lomb_scargle_fast`, `lomb_scargle_fast_grid`), Slepian `dpss`
  tapers & Thomson adaptive `multitaper_psd`, real/complex cepstrum & causal minimum-phase
  reconstruction, and bandlimited `resample_fft` / `fractional_delay`
- 1D/2D FFT convolution, reusable `FftConvolver`, real/complex correlation, and Hilbert transform
- IEEE-1241 RF/ADC tone metrics (`SNR`, `THD`, `SINAD`, `SFDR`, `ENOB`, `dBFS`, OSR bands),
  SSB phase-noise RMS jitter & flicker-corner estimation, pure-phasor THD/IP3 helpers, and
  `RealTorusPlan` / arbitrary-dimension `RealTorusPlanNd` for multi-tone Harmonic Balance
