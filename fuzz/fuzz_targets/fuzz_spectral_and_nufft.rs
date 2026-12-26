#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;

use furrier::prelude::*;

#[derive(Arbitrary, Debug)]
enum FuzzCase {
    Apft {
        freqs: Vec<f64>,
        harmonics: Vec<u8>,
        trunc: u8,
        oversample: u8,
        spec_re: Vec<f64>,
        spec_im: Vec<f64>,
    },
    CausalSnp {
        freqs: Vec<f64>,
        s_re: Vec<f64>,
        s_im: Vec<f64>,
        fs: f64,
        n_taps: u16,
        enforce_passivity: bool,
    },
    Serdes {
        samples: Vec<f64>,
        fs: f64,
        symbol_rate: f64,
        threshold: Option<f64>,
    },
    Nufft1D {
        points: Vec<f64>,
        re: Vec<f64>,
        im: Vec<f64>,
        n_modes: u16,
        eps_exp: u8,
    },
    PhaseNoise {
        samples: Vec<f64>,
        fs: f64,
        threshold: Option<f64>,
        hysteresis: f64,
        slope: u8,
        multitaper: bool,
    },
    FrfAndBode {
        x: Vec<f64>,
        y: Vec<f64>,
        fs: f64,
        seg_len: u8,
        conf: f64,
        noise_ratio: f64,
    },
    Cqt {
        samples: Vec<f64>,
        fs: f64,
        f_min: f64,
        bpo: u8,
        num_bins: u8,
        hop: u8,
        target_hz: f64,
        tol_hz: f64,
    },
    WisdomJson {
        payload: String,
    },
    NonUniformPhaseNoise {
        times: Vec<f64>,
        samples: Vec<f64>,
        threshold: Option<f64>,
    },
    Pam4 {
        samples: Vec<f64>,
        fs: f64,
        symbol_rate: f64,
    },
    Cyclostationary {
        samples: Vec<f64>,
        fs: f64,
        seg_len: u8,
        alpha_bin: i8,
    },
}

fuzz_target!(|case: FuzzCase| {
    match case {
        FuzzCase::Apft {
            mut freqs,
            mut harmonics,
            trunc,
            oversample,
            spec_re,
            spec_im,
        } => {
            freqs.truncate(3);
            harmonics.truncate(freqs.len());
            let harms: Vec<usize> = harmonics.into_iter().map(|h| (h % 4) as usize).collect();
            let truncation = match trunc % 3 {
                0 => ApftTruncation::Diamond,
                1 => ApftTruncation::HyperbolicCross,
                _ => ApftTruncation::MaxOrder(4),
            };
            let cfg = ApftConfig::new(freqs, harms, truncation)
                .with_oversample(((oversample % 3) + 1) as usize);

            if let Ok(plan) = ApftPlan::new(cfg) {
                let h = plan.num_tones();
                if h <= 256 {
                    let mut spec = vec![Complex64::ZERO; h];
                    for i in 0..h {
                        let r = spec_re.get(i).copied().unwrap_or(0.0);
                        let im = spec_im.get(i).copied().unwrap_or(0.0);
                        spec[i] = Complex64::new(r, if i == 0 { 0.0 } else { im });
                    }
                    if let Ok(wave) = plan.freq_to_time(&spec) {
                        let _ = plan.time_to_freq(&wave);
                    }
                }
            }
        }

        FuzzCase::CausalSnp {
            mut freqs,
            s_re,
            s_im,
            fs,
            n_taps,
            enforce_passivity,
        } => {
            freqs.truncate(64);
            let n = freqs.len();
            let s: Vec<Complex64> = (0..n)
                .map(|i| {
                    Complex64::new(
                        s_re.get(i).copied().unwrap_or(0.0),
                        s_im.get(i).copied().unwrap_or(0.0),
                    )
                })
                .collect();
            let opts = CausalImpulseOptions::new(fs, ((n_taps % 128) as usize).max(4))
                .with_enforce_passivity(enforce_passivity);
            let _ = extract_causal_impulse(&freqs, &s, &opts);
        }

        FuzzCase::Serdes {
            mut samples,
            fs,
            symbol_rate,
            threshold,
        } => {
            samples.truncate(4096);
            let mut opts = SerdesEyeOptions::new(fs, symbol_rate);
            if let Some(th) = threshold {
                opts = opts.with_threshold(th);
            }
            let _ = analyze_serdes_eye(&samples, &opts);
        }

        FuzzCase::Nufft1D {
            mut points,
            re,
            im,
            n_modes,
            eps_exp,
        } => {
            points.truncate(512);
            let m = points.len();
            let modes = ((n_modes as usize) % 256).max(2);
            let eps = 10.0_f64.powi(-(((eps_exp % 10) + 2) as i32));
            let opts = NufftOptions::new(eps);

            if let Ok(plan) = NufftPlan1D::<f64>::new(modes, opts) {
                let strengths: Vec<Complex64> = (0..m)
                    .map(|i| {
                        Complex64::new(
                            re.get(i).copied().unwrap_or(0.0),
                            im.get(i).copied().unwrap_or(0.0),
                        )
                    })
                    .collect();
                if let Ok(spec) = plan.type1(&points, &strengths, Direction::Forward) {
                    let _ = plan.type2(&points, &spec, Direction::Inverse);
                }
            }
        }

        FuzzCase::PhaseNoise {
            mut samples,
            fs,
            threshold,
            hysteresis,
            slope,
            multitaper,
        } => {
            samples.truncate(4096);
            let mut opts = TransientPhaseNoiseOptions::new(fs)
                .with_hysteresis(hysteresis)
                .with_slope(match slope % 3 {
                    0 => CrossingSlope::Rising,
                    1 => CrossingSlope::Falling,
                    _ => CrossingSlope::Both,
                })
                .with_method(if multitaper {
                    PhaseNoiseMethod::Multitaper
                } else {
                    PhaseNoiseMethod::Welch
                });
            if let Some(th) = threshold {
                opts = opts.with_threshold(th);
            }
            let _ = analyze_transient_phase_noise(&samples, &opts);
        }

        FuzzCase::FrfAndBode {
            mut x,
            mut y,
            fs,
            seg_len,
            conf,
            noise_ratio,
        } => {
            x.truncate(1024);
            y.truncate(1024);
            let sl = ((seg_len as usize) % 128).max(4);
            let opts = FrfOptions::new(sl)
                .with_confidence_level(conf)
                .with_noise_ratio(noise_ratio);

            if let Ok(rep) = estimate_frf(&x, &y, fs, opts) {
                let _ = bode_stability_margins(&rep.freqs, &rep.hv);
            }
        }

        FuzzCase::Cqt {
            mut samples,
            fs,
            f_min,
            bpo,
            num_bins,
            hop,
            target_hz,
            tol_hz,
        } => {
            samples.truncate(2048);
            let b = ((bpo as usize) % 24).max(1);
            let nb = ((num_bins as usize) % 48).max(1);
            let h = ((hop as usize) % 64).max(1);
            let opts = CqtOptions::new(fs, f_min, b, nb, h);

            if let Ok(plan) = CqtPlan::<f64>::new(opts)
                && plan.nfft() <= 4096
                && let Ok(rep) = plan.cqt(&samples)
            {
                let _ = vco_lock_profile(&rep, target_hz, tol_hz);
            }
        }

        FuzzCase::WisdomJson { payload } => {
            let _ = FftWisdom::import_json(&payload);
        }

        FuzzCase::NonUniformPhaseNoise {
            mut times,
            mut samples,
            threshold,
        } => {
            times.truncate(2048);
            samples.truncate(2048);
            let mut opts = NonUniformPhaseNoiseOptions::new();
            if let Some(th) = threshold {
                opts = opts.with_threshold(th);
            }
            let _ = analyze_nonuniform_phase_noise(&times, &samples, &opts);
        }

        FuzzCase::Pam4 {
            mut samples,
            fs,
            symbol_rate,
        } => {
            samples.truncate(2048);
            let opts = Pam4EyeOptions::new(fs, symbol_rate);
            let _ = analyze_pam4_eye(&samples, &opts);
        }

        FuzzCase::Cyclostationary {
            mut samples,
            fs,
            seg_len,
            alpha_bin,
        } => {
            samples.truncate(1024);
            let seg = ((seg_len as usize) % 128).max(4);
            if let Ok(plan) = CyclostationaryPlan::<f64>::new(CyclostationaryOptions::new(seg)) {
                let _ = plan.cyclic_psd(&samples, fs, alpha_bin as isize);
                let _ = plan.sideband_correlation_matrix(&samples, fs, 4, 1, 2);
            }
        }
    }
});
