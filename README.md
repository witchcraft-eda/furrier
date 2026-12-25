# Furrier

Fast Furrier transforms and spectral analysis in Rust — *purr-fectly periodic.*

This is a preview and mostly vibe-coded so don't expect this to be the numerically stable thing known to man, once the API is locked down the plan is to validate and work through the proofs.

```toml
[dependencies]
furrier = { git = "https://github.com/witchcraft-eda/furrier.git" }
```

Default features enable `simd` and `spectral`. Use `features = ["full"]` to enable parallel CPU execution (`parallel`) and Apple Silicon GPU DFTs (`metal`).

| Feature   | What it provides                                                                     |
|:--------- |:------------------------------------------------------------------------------------ |
| simd      | Arm Neon and AMD64 AVX2 kernels                                                      |
| spectral  | Spectra features                                                                     |
| parallel  | Parallel execution via `gemmstone-scheduler`                                         |
| metal     | Apple Metal GPU support                                                              |
| serde     | Serialization for window/spectral configuration and report types                     |

## Development

For a local checkout, place [broomstick](https://github.com/witchcraft-eda/broomstick) and [gemmstone](https://github.com/witchcraft-eda/gemmstone) beside `furrier`.

Run `cargo test --workspace --all-features` from this directory.

## License

The AGPL license is a placeholder; while we won't restrict usage further in the future we're more than willing to make it less restrictive.

## Contributing

Until the license situation is clarified, we don't accept non-trivial patches, but feel free to open a pull request so we can have that conversation together and resolve the license in the direction you would like it to go.

### User Chip Designs, Scripts & Runtime Boundary Notice

- **User Data & Design Outputs:** Running `furrier` (directly or inside downstream solvers and services) on your circuits, waveforms, spectra, or scientific datasets does **not** subject your designs, netlists, waveforms, or outputs to `AGPL-3.0-or-later`.
- **External Tools & Client Scripts:** Invoking tools backed by `furrier` over CLI, files, IPC, or external client SDKs does **not** subject external user scripts to `AGPL-3.0-or-later`.
