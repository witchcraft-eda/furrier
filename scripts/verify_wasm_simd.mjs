#!/usr/bin/env node
// Build and execute `scripts/wasm-simd-parity` with native WebAssembly `simd128`
// instructions in Node.js V8, verifying AoS, Split-Complex SoA, RFFT, and 1D/2D/3D NUFFT.

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const crateDir = path.join(__dirname, "wasm-simd-parity");
const targetDir = path.resolve(__dirname, "..", "target", "wasm-simd-parity");

execFileSync(
  "cargo",
  [
    "build",
    "--release",
    "--target",
    "wasm32-unknown-unknown",
    "--manifest-path",
    path.join(crateDir, "Cargo.toml"),
    "--target-dir",
    targetDir,
  ],
  {
    stdio: "inherit",
    env: {
      ...process.env,
      RUSTFLAGS: "-C target-feature=+simd128",
    },
  },
);

const wasmPath = path.join(
  targetDir,
  "wasm32-unknown-unknown",
  "release",
  "furrier_wasm_simd_parity.wasm",
);
const wasmBytes = readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const code = instance.exports.run_wasm_simd_parity();

if (code !== 0) {
  console.error(`FAIL: wasm32 +simd128 parity check failed with code ${code}`);
  process.exit(1);
}

console.log(
  "PASS: wasm32-unknown-unknown +simd128 parity suite (AoS, SoA, RFFT, 1D/2D/3D NUFFT f64+f32) exited 0.",
);
