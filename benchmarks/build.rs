use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_fftw3)");
    println!("cargo:rustc-check-cfg=cfg(has_vdsp)");
    println!("cargo:rustc-check-cfg=cfg(has_pocketfft)");
    println!("cargo:rerun-if-env-changed=FFTW_DIR");
    println!("cargo:rerun-if-env-changed=FURRIER_BENCH_NO_FFTW");
    println!("cargo:rerun-if-env-changed=FURRIER_BENCH_NO_POCKETFFT");
    println!("cargo:rerun-if-changed=c_src/pocketfft_shim.cpp");
    println!("cargo:rerun-if-changed=third_party/pocketfft/pocketfft_hdronly.h");

    configure_fftw3();
    configure_vdsp();
    configure_pocketfft();
}

fn configure_fftw3() {
    if env::var_os("FURRIER_BENCH_NO_FFTW").is_some() {
        return;
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = env::var("FFTW_DIR") {
        let p = PathBuf::from(dir);
        search_dirs.push(p.join("lib"));
        search_dirs.push(p);
    }
    search_dirs.extend(
        [
            "/opt/homebrew/opt/fftw/lib",
            "/opt/homebrew/lib",
            "/usr/local/opt/fftw/lib",
            "/usr/local/lib",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
        ]
        .into_iter()
        .map(PathBuf::from),
    );

    let has_libs = |dir: &Path| {
        let has_d = dir.join("libfftw3.dylib").exists()
            || dir.join("libfftw3.so").exists()
            || dir.join("libfftw3.a").exists();
        let has_f = dir.join("libfftw3f.dylib").exists()
            || dir.join("libfftw3f.so").exists()
            || dir.join("libfftw3f.a").exists();
        has_d && has_f
    };

    if let Some(lib_dir) = search_dirs.into_iter().find(|d| has_libs(d)) {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=fftw3");
        println!("cargo:rustc-link-lib=fftw3f");
        println!("cargo:rustc-cfg=has_fftw3");
    } else {
        println!(
            "cargo:warning=FFTW3 (libfftw3/libfftw3f) not found; building without FFTW3 baseline. \
             Install via `brew install fftw` or set FFTW_DIR."
        );
    }
}

fn configure_vdsp() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-cfg=has_vdsp");
    }
}

fn configure_pocketfft() {
    if env::var_os("FURRIER_BENCH_NO_POCKETFFT").is_some() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let header_dir = manifest_dir.join("third_party/pocketfft");
    let header_file = header_dir.join("pocketfft_hdronly.h");
    let shim_src = manifest_dir.join("c_src/pocketfft_shim.cpp");

    if !header_file.exists() || !shim_src.exists() {
        println!(
            "cargo:warning=pocketfft_hdronly.h not found at {}; building without pocketfft baseline.",
            header_file.display()
        );
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("pocketfft_shim.o");
    let lib_path = out_dir.join("libpocketfft_shim.a");

    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".to_string());
    let status = Command::new(&cxx)
        .args([
            "-O3",
            "-std=c++11",
            "-DPOCKETFFT_CACHE_SIZE=16",
            "-pthread",
            "-c",
        ])
        .arg(format!("-I{}", header_dir.display()))
        .arg(&shim_src)
        .arg("-o")
        .arg(&obj_path)
        .status();

    match status {
        Ok(s) if s.success() => {}
        Ok(s) => {
            panic!("failed to compile pocketfft_shim.cpp with {cxx} (status {s})");
        }
        Err(e) => {
            println!(
                "cargo:warning=C++ compiler `{cxx}` not available ({e}); building without pocketfft baseline."
            );
            return;
        }
    }

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ar_status = Command::new(&ar)
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for libpocketfft_shim.a");
    assert!(ar_status.success(), "ar failed to archive libpocketfft_shim.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=pocketfft_shim");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
    }
    println!("cargo:rustc-cfg=has_pocketfft");
}
