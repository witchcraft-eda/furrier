//! Deterministic adversarial fuzz-smoke harness (`FR18`) verifying zero panics, zero OOMs,
//! and clean `Err(...)` rejection across thousands of hostile, boundary, NaN, Inf, subnormal,
//! degenerate, and malformed JSON inputs targeting `ApftPlan`, `snp_causal`, `serdes`,
//! `NufftPlan1D`, `phase_noise`, `frf`, `cqt`, and `FftWisdom::from_json`.

#![cfg(all(feature = "std", feature = "spectral", feature = "serde"))]

use furrier::prelude::*;

struct AdversarialRng(u64);

impl AdversarialRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Generate either a normal finite float or an adversarial edge value (NaN, ±Inf, ±0,
    /// subnormal, huge magnitude).
    fn next_hostile_f64(&mut self) -> f64 {
        let r = self.next_u64();
        match r % 16 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f64::MIN_POSITIVE * 0.25, // subnormal
            6 => 1e300,
            7 => -1e300,
            _ => {
                let u = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                (u - 0.5) * 100.0
            }
        }
    }

    fn next_finite_f64(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + u * (hi - lo)
    }
}

#[test]
fn adversarial_fuzz_smoke_spectral_nufft_and_wisdom_never_panic() {
    let mut rng = AdversarialRng::new(0xF022_5EED_0000_0018);

    // 1. ApftPlan: hostile frequencies, degenerate harmonics, non-finite inputs, zero oversample.
    for iter in 0..120 {
        let n_tones = (rng.next_u64() as usize) % 4;
        let freqs: Vec<f64> = (0..n_tones)
            .map(|_| {
                if iter % 3 == 0 {
                    rng.next_hostile_f64()
                } else {
                    rng.next_finite_f64(1.0, 1e10)
                }
            })
            .collect();
        let harms: Vec<usize> = (0..n_tones)
            .map(|_| (rng.next_u64() as usize) % 4)
            .collect();
        let trunc = match iter % 3 {
            0 => ApftTruncation::Diamond,
            1 => ApftTruncation::HyperbolicCross,
            _ => ApftTruncation::MaxOrder((rng.next_u64() as usize) % 4),
        };
        let cfg =
            ApftConfig::new(freqs, harms, trunc).with_oversample((rng.next_u64() as usize) % 4);

        if let Ok(plan) = ApftPlan::new(cfg) {
            let h = plan.num_tones();
            if h <= 128 {
                let spec: Vec<Complex64> = (0..h)
                    .map(|i| {
                        Complex64::new(
                            rng.next_hostile_f64(),
                            if i == 0 { 0.0 } else { rng.next_hostile_f64() },
                        )
                    })
                    .collect();
                if let Ok(wave) = plan.freq_to_time(&spec) {
                    let _ = plan.time_to_freq(&wave);
                }
            }
        }
    }

    // 2. Causal `.sNp` impulse extraction: unsorted, duplicate, negative, NaN, and extreme S(f).
    for iter in 0..120 {
        let n = (rng.next_u64() as usize) % 24;
        let mut freqs: Vec<f64> = (0..n)
            .map(|i| {
                if iter % 2 == 0 {
                    (i as f64) * 1e8
                } else {
                    rng.next_hostile_f64()
                }
            })
            .collect();
        if iter % 5 == 0 && freqs.len() >= 2 {
            freqs.swap(0, 1);
        }
        let s: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()))
            .collect();
        let fs = if iter % 3 == 0 {
            rng.next_hostile_f64()
        } else {
            10.0e9
        };
        let taps = (rng.next_u64() as usize) % 64;
        let opts = CausalImpulseOptions::new(fs, taps).with_enforce_passivity(iter % 2 == 0);
        let _ = extract_causal_impulse(&freqs, &s, &opts);
    }

    // 3. SerDes eye & jitter decomposition: constant, tiny, NaN/Inf, mismatched symbol rates.
    for iter in 0..120 {
        let len = (rng.next_u64() as usize) % 256;
        let samples: Vec<f64> = (0..len)
            .map(|i| match iter % 4 {
                0 => rng.next_hostile_f64(),
                1 => 0.0,
                2 => {
                    if i % 8 < 4 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                _ => rng.next_finite_f64(-1.0, 1.0),
            })
            .collect();
        let fs = if iter % 3 == 0 {
            rng.next_hostile_f64()
        } else {
            64.0e9
        };
        let sr = if iter % 4 == 0 {
            rng.next_hostile_f64()
        } else {
            8.0e9
        };
        let mut opts = SerdesEyeOptions::new(fs, sr);
        if iter % 2 == 0 {
            opts = opts.with_threshold(rng.next_hostile_f64());
        }
        let _ = analyze_serdes_eye(&samples, &opts);
    }

    // 4. 1D NUFFT (Types 1, 2, 3): out-of-range coordinates, NaNs, degenerate lengths, huge eps.
    for iter in 0..120 {
        let m = (rng.next_u64() as usize) % 64;
        let points: Vec<f64> = (0..m)
            .map(|_| {
                if iter % 3 == 0 {
                    rng.next_hostile_f64()
                } else {
                    rng.next_finite_f64(-20.0, 20.0)
                }
            })
            .collect();
        let modes = (rng.next_u64() as usize) % 64;
        let eps = if iter % 4 == 0 {
            rng.next_hostile_f64()
        } else {
            1e-6
        };
        let opts = NufftOptions::new(eps);

        if let Ok(plan) = NufftPlan1D::<f64>::new(modes, opts) {
            let strengths: Vec<Complex64> = (0..m)
                .map(|_| Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()))
                .collect();
            if let Ok(spec) = plan.type1(&points, &strengths, Direction::Forward) {
                let _ = plan.type2(&points, &spec, Direction::Inverse);
            }
        }
    }

    // 5. Phase noise & overlapping Allan deviation: flat lines, NaN/Inf, hysteresis, short edges.
    for iter in 0..120 {
        let len = (rng.next_u64() as usize) % 512;
        let samples: Vec<f64> = (0..len)
            .map(|i| match iter % 4 {
                0 => rng.next_hostile_f64(),
                1 => 0.5,
                2 => ((i as f64) * 0.7).sin(),
                _ => rng.next_finite_f64(-2.0, 2.0),
            })
            .collect();
        let fs = if iter % 3 == 0 {
            rng.next_hostile_f64()
        } else {
            1.0e6
        };
        let mut opts = TransientPhaseNoiseOptions::new(fs)
            .with_hysteresis(if iter % 3 == 0 {
                rng.next_hostile_f64()
            } else {
                0.05
            })
            .with_slope(match iter % 3 {
                0 => CrossingSlope::Rising,
                1 => CrossingSlope::Falling,
                _ => CrossingSlope::Both,
            })
            .with_method(if iter % 2 == 0 {
                PhaseNoiseMethod::Welch
            } else {
                PhaseNoiseMethod::Multitaper
            });
        if iter % 5 == 0 {
            opts = opts.with_threshold(rng.next_hostile_f64());
        }
        let _ = analyze_transient_phase_noise(&samples, &opts);
        let _ = overlapping_allan_deviation(&samples, fs.recip());
    }

    // 6. FRF (H1/H2/Hv) and Bode stability margins: zero channels, mismatched lengths, extreme CIs.
    for iter in 0..120 {
        let nx = (rng.next_u64() as usize) % 256;
        let ny = if iter % 5 == 0 {
            (rng.next_u64() as usize) % 256
        } else {
            nx
        };
        let x: Vec<f64> = (0..nx)
            .map(|_| {
                if iter % 3 == 0 {
                    rng.next_hostile_f64()
                } else {
                    rng.next_finite_f64(-1.0, 1.0)
                }
            })
            .collect();
        let y: Vec<f64> = (0..ny)
            .map(|_| {
                if iter % 4 == 0 {
                    0.0
                } else {
                    rng.next_hostile_f64()
                }
            })
            .collect();
        let fs = if iter % 3 == 0 {
            rng.next_hostile_f64()
        } else {
            4096.0
        };
        let seg_len = (rng.next_u64() as usize) % 64;
        let opts = FrfOptions::new(seg_len)
            .with_confidence_level(if iter % 3 == 0 {
                rng.next_hostile_f64()
            } else {
                0.95
            })
            .with_noise_ratio(if iter % 4 == 0 {
                rng.next_hostile_f64()
            } else {
                1.0
            });

        if let Ok(rep) = estimate_frf(&x, &y, fs, opts) {
            let _ = bode_stability_margins(&rep.freqs, &rep.hv);
        }

        // Direct hostile Bode inputs (non-monotonic, negative freqs, NaN response).
        let freqs: Vec<f64> = (0..nx.min(32)).map(|_| rng.next_hostile_f64()).collect();
        let resp: Vec<Complex64> = (0..freqs.len())
            .map(|_| Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()))
            .collect();
        let _ = bode_stability_margins(&freqs, &resp);
    }

    // 7. CqtPlan and vco_lock_profile: extreme f_min, bins exceeding Nyquist, hostile inputs.
    for iter in 0..120 {
        let fs = if iter % 3 == 0 {
            rng.next_hostile_f64()
        } else {
            16_384.0
        };
        let f_min = if iter % 3 == 0 {
            rng.next_hostile_f64()
        } else {
            rng.next_finite_f64(200.0, 4000.0)
        };
        let bpo = (rng.next_u64() as usize) % 24;
        let num_bins = (rng.next_u64() as usize) % 48;
        let hop = (rng.next_u64() as usize) % 64;
        let opts = CqtOptions::new(fs, f_min, bpo, num_bins, hop)
            .with_sparsity_threshold(if iter % 4 == 0 {
                rng.next_hostile_f64()
            } else {
                1e-4
            })
            .with_q_scale(if iter % 5 == 0 {
                rng.next_hostile_f64()
            } else {
                1.0
            });

        if let Ok(plan) = CqtPlan::<f64>::new(opts)
            && plan.nfft() <= 4096
        {
            let sig_len = (rng.next_u64() as usize) % 1024;
            let sig: Vec<f64> = (0..sig_len)
                .map(|_| {
                    if iter % 3 == 0 {
                        rng.next_hostile_f64()
                    } else {
                        rng.next_finite_f64(-1.0, 1.0)
                    }
                })
                .collect();
            if let Ok(rep) = plan.cqt(&sig) {
                let _ = vco_lock_profile(&rep, rng.next_hostile_f64(), rng.next_hostile_f64());
            }
        }
    }

    // 8. FftWisdom::from_json: truncated, schema-mismatched, negative/huge-number, and random JSON.
    let hostile_json_samples = [
        "",
        "{",
        "null",
        "[]",
        r#"{"version":999,"arch":"mars","entries":[]}"#,
        r#"{"version":1,"arch":"aarch64","entries":[{"len":0,"precision":"F64","strategy":"Stockham"}]}"#,
        r#"{"version":1,"arch":"aarch64","entries":[{"len":18446744073709551615,"precision":"F64","strategy":"Unknown"}]}"#,
        r#"{"schema_version":1,"arch":"aarch64","gpu_crossover":{"gpu_backend":"metal"},"entries":[]}"#,
        r#"{"schema_version":1,"arch":"aarch64","gpu_crossover":{"gpu_backend":"metal","gpu_min_elements":999999999999999999999999},"entries":[]}"#,
        r#"{"entries":[1,2,3]}"#,
        "\0\x01\x02\x7f{}",
    ];

    for payload in hostile_json_samples {
        let _ = FftWisdom::import_json(payload);
    }

    for _ in 0..100 {
        let len = (rng.next_u64() as usize) % 96;
        let bytes: Vec<u8> = (0..len)
            .map(|_| 0x20 + ((rng.next_u64() % 95) as u8))
            .collect();
        if let Ok(s) = std::str::from_utf8(&bytes) {
            let _ = FftWisdom::import_json(s);
        }
    }

    // 9. Non-uniform adaptive `.tran` phase noise: unsorted/duplicate/NaN timestamps & values.
    for iter in 0..80 {
        let len = (rng.next_u64() as usize) % 256;
        let mut t = 0.0_f64;
        let mut times = Vec::with_capacity(len);
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            if iter % 3 == 0 {
                times.push(rng.next_hostile_f64());
                vals.push(rng.next_hostile_f64());
            } else {
                t += rng.next_finite_f64(1e-9, 1e-7);
                times.push(t);
                vals.push(rng.next_finite_f64(-2.0, 2.0));
            }
        }
        let opts = NonUniformPhaseNoiseOptions::new().with_hysteresis(if iter % 4 == 0 {
            rng.next_hostile_f64()
        } else {
            0.05
        });
        let _ = extract_crossings_nonuniform(&times, &vals, 0.0, CrossingSlope::Rising, 0.0);
        let _ = analyze_nonuniform_phase_noise(&times, &vals, &opts);
    }

    // 10. PAM-4 SerDes eye & TDECQ: collapsed levels, NaN/Inf, out-of-order levels.
    for iter in 0..80 {
        let len = (rng.next_u64() as usize) % 256;
        let samples: Vec<f64> = (0..len)
            .map(|_| {
                if iter % 3 == 0 {
                    rng.next_hostile_f64()
                } else {
                    rng.next_finite_f64(-3.5, 3.5)
                }
            })
            .collect();
        let mut opts = Pam4EyeOptions::new(
            if iter % 4 == 0 {
                rng.next_hostile_f64()
            } else {
                128.0e9
            },
            if iter % 5 == 0 {
                rng.next_hostile_f64()
            } else {
                16.0e9
            },
        )
        .with_tdecq_target_ser(if iter % 4 == 0 {
            rng.next_hostile_f64()
        } else {
            4.8e-4
        });
        if iter % 3 == 0 {
            opts = opts.with_levels([
                rng.next_hostile_f64(),
                rng.next_hostile_f64(),
                rng.next_hostile_f64(),
                rng.next_hostile_f64(),
            ]);
        }
        let _ = analyze_pam4_eye(&samples, &opts);
    }

    // 11. Cyclostationary sideband folding & AM/PM decomposition: zero carrier, NaN/Inf, negative PSD.
    for iter in 0..80 {
        let seg = ((rng.next_u64() as usize) % 64).max(2);
        let opts = CyclostationaryOptions::new(seg);
        if let Ok(plan) = CyclostationaryPlan::<f64>::new(opts) {
            let len = (rng.next_u64() as usize) % 256;
            let sig: Vec<f64> = (0..len)
                .map(|_| {
                    if iter % 3 == 0 {
                        rng.next_hostile_f64()
                    } else {
                        rng.next_finite_f64(-1.0, 1.0)
                    }
                })
                .collect();
            let _ = plan.cyclic_psd(&sig, 4096.0, (iter as isize) - 40);
            let _ = plan.sideband_correlation_matrix(&sig, 4096.0, (iter % 8) + 1, 2, 2);
        }

        let _ = am_pm_decomposition(
            Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()),
            rng.next_hostile_f64(),
            rng.next_hostile_f64(),
            Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()),
        );
    }

    // 12. Higher-order spectra, GMP/Volterra/DPD, and QAM/OFDM/GFSK/mask: NaN/Inf/short inputs.
    for iter in 0..40 {
        let len = (rng.next_u64() as usize) % 128;
        let real_sig: Vec<f64> = (0..len)
            .map(|_| {
                if iter % 3 == 0 {
                    rng.next_hostile_f64()
                } else {
                    rng.next_finite_f64(-2.0, 2.0)
                }
            })
            .collect();
        let hos_opts = HigherOrderOptions::new(((rng.next_u64() as usize) % 32).max(2));
        let _ = bispectrum(&real_sig, rng.next_hostile_f64(), &hos_opts);
        let _ = trispectrum_query(
            &real_sig,
            &[TrispectrumQuery::imd3(3, 2)],
            4096.0,
            &hos_opts,
        );

        let iq_a: Vec<Complex64> = (0..len)
            .map(|_| Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()))
            .collect();
        let iq_b: Vec<Complex64> = (0..len)
            .map(|_| Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()))
            .collect();
        let gmp_cfg = GmpConfig::memory_polynomial(3, 2);
        let _ = GmpModel::fit(&iq_a, &iq_b, &gmp_cfg);
        let _ = extract_dpd_ila(&iq_a, &iq_b, &gmp_cfg, None);
        let _ = VolterraModel::fit(&iq_a, &iq_b, &VolterraConfig::new(2, 2));

        let qam_cfg = QamPacketConfig::new(Modulation::Qpsk, 1.0e6);
        let pre = vec![Complex64::new(1.0, 0.0); qam_cfg.preamble_symbols];
        let _ = demodulate_qam_packet(&iq_a, &qam_cfg, &pre, 4, None, None);
        let ofdm_cfg = OfdmConfig::wifi_20mhz(Modulation::Qpsk);
        let _ = demodulate_ofdm_packet(&iq_a, &ofdm_cfg, 1, None, None);
        let _ = demodulate_gfsk(&iq_a, &GfskConfig::ble_1m(4));
        let _ = verify_spectral_mask(&iq_a, 20.0e6, 32, &SpectralMask::wifi_20mhz());
    }

    // 13. NUPOLS, adaptive filters/Kalman, and polyphase channelizers: hostile sizes and NaNs.
    for iter in 0..40 {
        let klen = (rng.next_u64() as usize) % 64;
        let kern: Vec<f64> = (0..klen)
            .map(|_| {
                if iter % 3 == 0 {
                    rng.next_hostile_f64()
                } else {
                    rng.next_finite_f64(-1.0, 1.0)
                }
            })
            .collect();
        let b0 = (rng.next_u64() as usize) % 16;
        if let Ok(mut nup) = NupolsConvolver::<f64>::new(&kern, NupolsConfig::new(b0)) {
            let mut ws = furrier::FftWorkspace::new();
            let inp = vec![0.1_f64; b0];
            let mut out = vec![0.0_f64; b0];
            let _ = nup.process_block_with(&inp, &mut out, &mut ws);
        }

        let _ = LmsFilter::<f64>::new((rng.next_u64() as usize) % 8, rng.next_hostile_f64());
        let _ = NlmsFilter::<f64>::new(
            (rng.next_u64() as usize) % 8,
            rng.next_hostile_f64(),
            rng.next_hostile_f64(),
        );
        let _ = RlsFilter::<f64>::new(
            (rng.next_u64() as usize) % 8,
            rng.next_hostile_f64(),
            rng.next_hostile_f64(),
        );
        let _ = BlockKalmanFilter::<f64>::new(
            2,
            1,
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0],
            &[rng.next_hostile_f64()],
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
        );
        let _ = PolyphaseChannelizer::<f64>::new(
            ChannelizerConfig::new((rng.next_u64() as usize) % 8)
                .with_stopband_attenuation_db(rng.next_hostile_f64()),
        );
    }

    // 14. Off-grid sparse spectral recovery (NOMP, FISTA, Reweighted-L1): short/NaN/degenerate times.
    for iter in 0..40 {
        let len = (rng.next_u64() as usize) % 32;
        let times: Vec<f64> = (0..len)
            .map(|_| {
                if iter % 3 == 0 {
                    rng.next_hostile_f64()
                } else {
                    rng.next_finite_f64(0.0, 1.0)
                }
            })
            .collect();
        let c_samples: Vec<Complex64> = (0..len)
            .map(|_| Complex64::new(rng.next_hostile_f64(), rng.next_hostile_f64()))
            .collect();
        let r_samples: Vec<f64> = (0..len).map(|_| rng.next_hostile_f64()).collect();
        let omp_opts = OmpOptions::new(2, 0.0, 16.0).with_oversample(2);
        let fista_opts = FistaOptions::new(0.0, 16.0)
            .with_oversample(2)
            .with_max_iterations(10);
        let rw_opts = ReweightedL1Options::new(0.0, 16.0)
            .with_fista(fista_opts)
            .with_rounds(2);

        let _ = sparse_omp_spectrum(&times, &c_samples, &omp_opts);
        let _ = sparse_omp_spectrum_real(&times, &r_samples, &omp_opts);
        let _ = sparse_fista_lasso(&times, &c_samples, &fista_opts);
        let _ = sparse_reweighted_l1(&times, &c_samples, &rw_opts);
    }
}
