//! Host-calibrated FFT plan wisdom (`FftWisdom`) and planning effort levels (`PlanEffort`).
//!
//! Empirically benchmarks candidate radix orderings, cache-blocked DIF/4-step factor splits,
//! Rader vs. Bluestein prime paths, and AoS vs. Split-Complex SoA execution on the host CPU,
//! then exports/imports compact canonical JSON wisdom files with zero runtime dependencies
//! (compatible with `no_std + alloc` plan loading).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::mem::size_of;

use broomstick_core::Float;

use crate::FftError;
#[cfg(feature = "std")]
use crate::FftPlan;

/// Schema version embedded in serialized [`FftWisdom`] JSON documents.
const WISDOM_SCHEMA_VERSION: u32 = 1;

#[inline]
const fn current_arch() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64"
    }
    #[cfg(target_arch = "x86_64")]
    {
        "x86_64"
    }
    #[cfg(target_arch = "wasm32")]
    {
        "wasm32"
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )))]
    {
        "unknown"
    }
}

/// Planning effort level controlling how [`FftPlan::new_with_effort`] and
/// [`FftWisdom::measure`] select transform decompositions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PlanEffort {
    /// Instantaneous heuristic planning with zero empirical benchmarking.
    #[default]
    Estimate,

    /// Empirically benchmark the core candidate decompositions for each length on the host CPU.
    Measure,

    /// Exhaustively benchmark an expanded candidate matrix (multiple radix permutations,
    /// balanced/unbalanced 4-step factor splits, and AoS vs. Split-Complex SoA timing).
    Patient,
}

/// Scalar floating-point precision tag for [`WisdomEntry`] keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WisdomPrecision {
    /// 32-bit IEEE-754 single precision (`f32`).
    F32,

    /// 64-bit IEEE-754 double precision (`f64`).
    F64,
}

impl WisdomPrecision {
    /// Resolve the precision tag corresponding to scalar type `F`.
    #[must_use]
    #[inline]
    pub const fn of<F: Float>() -> Self {
        if size_of::<F>() == 4 {
            Self::F32
        } else {
            Self::F64
        }
    }

    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    fn parse(s: &str) -> Result<Self, FftError> {
        match s {
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            _ => Err(FftError::InvalidParameter {
                message: format!("unknown wisdom precision `{s}` (expected `f32` or `f64`)"),
            }),
        }
    }
}

/// Concrete 1D FFT decomposition strategy recorded inside [`FftWisdom`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PlanStrategy {
    /// Built-in zero-scratch fixed power-of-two or small radix codelet (`1..=8, 16, 32, 64, 128`).
    FixedCodelet,

    /// Offline-generated straight-line zero-scratch prime or PFA composite codelet.
    GeneratedCodelet,

    /// Zero-global-transpose L1-resident vertical 4-step (`n1 x n2`) decomposition.
    VerticalFourStep {
        /// Column transform length.
        n1: usize,
        /// Row transform length.
        n2: usize,
    },

    /// Auto-sorting Stockham mixed-radix plan with an explicit stage radix sequence.
    Stockham {
        /// Ordered stage radix factors (each in `{2, 3, 4, 5, 7, 8, 16}`).
        radices: Vec<u8>,
    },

    /// Cache-blocked DIF split (`radix in {4, 8}`) isolating L1-resident sub-transforms.
    DifSplit {
        /// Outer decimation-in-frequency radix (`4` or `8`).
        radix: usize,
    },

    /// Bailey 4-step Cooley–Tukey matrix decomposition (`n1 * n2 == N`).
    FourStep {
        /// First factor (column length).
        n1: usize,
        /// Second factor (row length).
        n2: usize,
    },

    /// Zero-padding-free Rader cyclic convolution for small primes with 7-smooth `p - 1`.
    Rader,

    /// General Bluestein chirp-z reduction over the smallest 7-smooth length `>= 2*N - 1`.
    Bluestein,
}

/// Single host-calibrated wisdom entry for a specific `(precision, len)` 1D FFT.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WisdomEntry {
    /// Transform length `N`.
    pub len: usize,

    /// Scalar precision (`f32` or `f64`).
    pub precision: WisdomPrecision,

    /// Winning 1D decomposition strategy on the measured host.
    pub strategy: PlanStrategy,

    /// `true` when native Split-Complex (SoA) execution benchmarked faster than interleaved AoS.
    pub prefer_split: bool,

    /// Median measured single-transform execution latency in nanoseconds (`0` if estimated).
    pub measured_ns: u64,
}

/// Host-calibrated CPU-vs-Parallel-vs-GPU crossover thresholds persisted inside [`FftWisdom`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpuCrossoverHint {
    /// Active GPU backend label measured during calibration (e.g. `"metal"`, `"hip"`, `"none"`).
    pub gpu_backend: String,

    /// Minimum element count (`len * batch`) at which GPU execution beat CPU/Parallel.
    pub gpu_min_elements: usize,

    /// Minimum element count at which multi-core `Parallel` beat single-threaded SIMD CPU.
    pub parallel_min_elements: usize,
}

/// Host-calibrated FFT plan wisdom table with canonical JSON import/export.
///
/// Stores empirically measured best decompositions per `(precision, len)` so subsequent
/// process launches instantiate optimal [`FftPlan`]s via [`FftPlan::with_wisdom`] with zero
/// benchmarking overhead.
///
/// ```rust
/// use furrier_core::{FftPlan, FftWisdom, PlanEffort};
///
/// let mut wisdom = FftWisdom::new();
/// let plan = FftPlan::<f64>::new_with_effort(256, PlanEffort::Measure, &mut wisdom).unwrap();
/// assert_eq!(plan.len(), 256);
///
/// let json = wisdom.export_json();
/// let restored = FftWisdom::import_json(&json).unwrap();
/// assert_eq!(restored.len(), wisdom.len());
///
/// let fast_plan = FftPlan::<f64>::with_wisdom(256, &restored).unwrap();
/// assert_eq!(fast_plan.len(), 256);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FftWisdom {
    schema_version: u32,
    arch: String,
    entries: BTreeMap<(WisdomPrecision, usize), WisdomEntry>,
    #[cfg_attr(feature = "serde", serde(default))]
    gpu_crossover: Option<GpuCrossoverHint>,
}

impl Default for FftWisdom {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FftWisdom {
    /// Create an empty host-tagged wisdom table for the current target architecture.
    #[must_use]
    pub fn new() -> Self {
        Self {
            schema_version: WISDOM_SCHEMA_VERSION,
            arch: current_arch().to_string(),
            entries: BTreeMap::new(),
            gpu_crossover: None,
        }
    }

    /// Borrow the optional host-calibrated GPU/parallel crossover thresholds.
    #[must_use]
    #[inline]
    pub fn gpu_crossover(&self) -> Option<&GpuCrossoverHint> {
        self.gpu_crossover.as_ref()
    }

    /// Record host-calibrated GPU and multi-core CPU crossover thresholds in this wisdom table.
    #[inline]
    pub fn set_gpu_crossover(&mut self, hint: GpuCrossoverHint) {
        self.gpu_crossover = Some(hint);
    }

    /// Schema version of this wisdom table (`1`).
    #[must_use]
    #[inline]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Target CPU architecture tag recorded with this wisdom (e.g. `"aarch64"`, `"x86_64"`).
    #[must_use]
    #[inline]
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// Number of stored `(precision, len)` entries.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no wisdom entries are recorded.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Remove all entries from this wisdom table.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Look up the recorded [`WisdomEntry`] for scalar type `F` and transform length `len`.
    #[must_use]
    #[inline]
    pub fn get<F: Float>(&self, len: usize) -> Option<&WisdomEntry> {
        self.entries.get(&(WisdomPrecision::of::<F>(), len))
    }

    /// Look up a recorded [`WisdomEntry`] by explicit precision tag and length.
    #[must_use]
    #[inline]
    pub fn get_by_precision(&self, precision: WisdomPrecision, len: usize) -> Option<&WisdomEntry> {
        self.entries.get(&(precision, len))
    }

    /// Insert or replace a [`WisdomEntry`].
    #[inline]
    pub fn insert(&mut self, entry: WisdomEntry) {
        self.entries.insert((entry.precision, entry.len), entry);
    }

    /// Iterate over all recorded [`WisdomEntry`] values in canonical `(precision, len)` order.
    pub fn entries(&self) -> impl Iterator<Item = &WisdomEntry> {
        self.entries.values()
    }

    /// Merge entries from `other` into `self` (overwriting matching keys when `other` has a
    /// faster measured latency or when `self` has no entry), and inherit `other.gpu_crossover`
    /// when `self` does not yet have one.
    pub fn merge(&mut self, other: &Self) {
        if self.gpu_crossover.is_none() && other.gpu_crossover.is_some() {
            self.gpu_crossover = other.gpu_crossover.clone();
        }

        for (&key, entry) in &other.entries {
            match self.entries.get(&key) {
                None => {
                    self.entries.insert(key, entry.clone());
                }
                Some(existing)
                    if entry.measured_ns > 0
                        && (existing.measured_ns == 0
                            || entry.measured_ns < existing.measured_ns) =>
                {
                    self.entries.insert(key, entry.clone());
                }
                Some(_) => {}
            }
        }
    }

    /// Empirically measure and record the optimal 1D FFT strategy for length `len` and scalar
    /// precision `F` at the requested [`PlanEffort`], returning the recorded [`WisdomEntry`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`, or propagates plan construction errors.
    #[cfg(feature = "std")]
    pub fn measure<F: Float>(
        &mut self,
        len: usize,
        effort: PlanEffort,
    ) -> Result<&WisdomEntry, FftError> {
        let _ = FftPlan::<F>::new_with_effort(len, effort, self)?;
        Ok(self
            .get::<F>(len)
            .expect("new_with_effort populates wisdom entry"))
    }

    /// Empirically measure and record optimal 1D FFT strategies for every length in `sizes`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any entry in `sizes` is `0`, or propagates plan
    /// construction errors.
    #[cfg(feature = "std")]
    pub fn measure_sizes<F: Float>(
        &mut self,
        sizes: &[usize],
        effort: PlanEffort,
    ) -> Result<(), FftError> {
        for &n in sizes {
            let _ = self.measure::<F>(n, effort)?;
        }

        Ok(())
    }

    /// Serialize this wisdom table to a compact, canonical JSON string (compatible with
    /// `serde_json` and `no_std + alloc`).
    #[must_use]
    pub fn export_json(&self) -> String {
        let mut out = String::with_capacity(128 + self.entries.len() * 96);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"schema_version\": {},", self.schema_version);
        out.push_str("  \"arch\": \"");
        push_json_escaped(&mut out, &self.arch);
        out.push_str("\",\n");
        if let Some(hint) = &self.gpu_crossover {
            out.push_str("  \"gpu_crossover\": {\"gpu_backend\":\"");
            push_json_escaped(&mut out, &hint.gpu_backend);
            let _ = writeln!(
                out,
                "\",\"gpu_min_elements\":{},\"parallel_min_elements\":{}}},",
                hint.gpu_min_elements, hint.parallel_min_elements
            );
        }
        out.push_str("  \"entries\": [");

        let total = self.entries.len();
        for (idx, entry) in self.entries.values().enumerate() {
            if idx == 0 {
                out.push('\n');
            }

            out.push_str("    {");
            let _ = write!(
                out,
                "\"precision\":\"{}\",\"len\":{},\"strategy\":",
                entry.precision.as_str(),
                entry.len
            );
            write_strategy_json(&mut out, &entry.strategy);
            let _ = write!(
                out,
                ",\"prefer_split\":{},\"measured_ns\":{}}}",
                entry.prefer_split, entry.measured_ns
            );

            if idx + 1 < total {
                out.push(',');
            }
            out.push('\n');
        }

        if total > 0 {
            out.push_str("  ]\n");
        } else {
            out.push_str("]\n");
        }
        out.push_str("}\n");

        out
    }

    /// Parse a wisdom JSON document previously created by [`Self::export_json`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] if the JSON syntax, schema version, precision tag,
    /// or strategy payload is malformed or unsupported.
    pub fn import_json(json: &str) -> Result<Self, FftError> {
        let mut parser = JsonParser::new(json);
        let wisdom = parser.parse_wisdom()?;
        parser.skip_ws();

        if !parser.is_eof() {
            return Err(FftError::InvalidParameter {
                message: "trailing characters after wisdom JSON document".into(),
            });
        }

        Ok(wisdom)
    }
}

// ============================================================================
// Compact Zero-Dependency JSON Encoder / Parser (no_std + alloc)
// ============================================================================

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn write_strategy_json(out: &mut String, strategy: &PlanStrategy) {
    match strategy {
        PlanStrategy::FixedCodelet => out.push_str("{\"kind\":\"fixed_codelet\"}"),
        PlanStrategy::GeneratedCodelet => out.push_str("{\"kind\":\"generated_codelet\"}"),
        PlanStrategy::VerticalFourStep { n1, n2 } => {
            let _ = write!(
                out,
                "{{\"kind\":\"vertical_four_step\",\"n1\":{n1},\"n2\":{n2}}}"
            );
        }
        PlanStrategy::Stockham { radices } => {
            out.push_str("{\"kind\":\"stockham\",\"radices\":[");
            for (i, &r) in radices.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{r}");
            }
            out.push_str("]}");
        }
        PlanStrategy::DifSplit { radix } => {
            let _ = write!(out, "{{\"kind\":\"dif_split\",\"radix\":{radix}}}");
        }
        PlanStrategy::FourStep { n1, n2 } => {
            let _ = write!(out, "{{\"kind\":\"four_step\",\"n1\":{n1},\"n2\":{n2}}}");
        }
        PlanStrategy::Rader => out.push_str("{\"kind\":\"rader\"}"),
        PlanStrategy::Bluestein => out.push_str("{\"kind\":\"bluestein\"}"),
    }
}

struct JsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: &str) -> FftError {
        FftError::InvalidParameter {
            message: format!("invalid wisdom JSON at byte {}: {msg}", self.pos),
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), FftError> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected `{}`", expected as char)))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, FftError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("unterminated \\uXXXX escape"));
        }

        let hex = &self.input[self.pos..self.pos + 4];
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|_| self.err("invalid \\uXXXX hex escape"))
    }

    fn parse_string(&mut self) -> Result<String, FftError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];

            if b == b'"' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }

            if b == b'\\' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;

                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| self.err("unterminated escape"))?;
                self.pos += 1;

                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;

                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(self.err("unpaired UTF-16 high surrogate"));
                            }

                            self.pos += 2;
                            let low = self.parse_hex4()?;

                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("invalid UTF-16 low surrogate"));
                            }

                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.err("invalid Unicode scalar value"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unpaired UTF-16 low surrogate"));
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("invalid Unicode scalar value"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("unsupported string escape")),
                }

                chunk_start = self.pos;
                continue;
            }

            if b < 0x20 {
                return Err(self.err("unescaped control character in string"));
            }

            // Advance by a full UTF-8 character so multi-byte sequences stay intact.
            let ch = self.input[self.pos..]
                .chars()
                .next()
                .ok_or_else(|| self.err("invalid UTF-8"))?;
            self.pos += ch.len_utf8();
        }

        Err(self.err("unterminated string"))
    }

    fn parse_u64(&mut self) -> Result<u64, FftError> {
        self.skip_ws();
        let start = self.pos;

        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }

        if self.pos == start {
            return Err(self.err("expected unsigned integer"));
        }

        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("non-utf8 integer"))?;
        s.parse::<u64>()
            .map_err(|_| self.err("integer out of range"))
    }

    fn parse_usize(&mut self) -> Result<usize, FftError> {
        let v = self.parse_u64()?;
        usize::try_from(v).map_err(|_| self.err("usize overflow"))
    }

    fn parse_bool(&mut self) -> Result<bool, FftError> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(self.err("expected boolean"))
        }
    }

    fn parse_u8_array(&mut self) -> Result<Vec<u8>, FftError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();

        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }

        loop {
            let v = self.parse_u64()?;
            let b = u8::try_from(v).map_err(|_| self.err("radix out of u8 range"))?;
            out.push(b);

            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(self.err("expected `,` or `]` in array")),
            }
        }
    }

    fn parse_strategy(&mut self) -> Result<PlanStrategy, FftError> {
        self.expect_byte(b'{')?;

        let mut kind: Option<String> = None;
        let mut n1: Option<usize> = None;
        let mut n2: Option<usize> = None;
        let mut radix: Option<usize> = None;
        let mut radices: Option<Vec<u8>> = None;

        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;

                match key.as_str() {
                    "kind" => kind = Some(self.parse_string()?),
                    "n1" => n1 = Some(self.parse_usize()?),
                    "n2" => n2 = Some(self.parse_usize()?),
                    "radix" => radix = Some(self.parse_usize()?),
                    "radices" => radices = Some(self.parse_u8_array()?),
                    _ => return Err(self.err(&format!("unknown strategy field `{key}`"))),
                }

                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(self.err("expected `,` or `}` in strategy object")),
                }
            }
        }
        self.expect_byte(b'}')?;

        let kind_str = kind.ok_or_else(|| self.err("missing `kind` in strategy"))?;
        match kind_str.as_str() {
            "fixed_codelet" => Ok(PlanStrategy::FixedCodelet),
            "generated_codelet" => Ok(PlanStrategy::GeneratedCodelet),
            "vertical_four_step" => Ok(PlanStrategy::VerticalFourStep {
                n1: n1.ok_or_else(|| self.err("missing `n1`"))?,
                n2: n2.ok_or_else(|| self.err("missing `n2`"))?,
            }),
            "stockham" => Ok(PlanStrategy::Stockham {
                radices: radices.ok_or_else(|| self.err("missing `radices`"))?,
            }),
            "dif_split" => Ok(PlanStrategy::DifSplit {
                radix: radix.ok_or_else(|| self.err("missing `radix`"))?,
            }),
            "four_step" => Ok(PlanStrategy::FourStep {
                n1: n1.ok_or_else(|| self.err("missing `n1`"))?,
                n2: n2.ok_or_else(|| self.err("missing `n2`"))?,
            }),
            "rader" => Ok(PlanStrategy::Rader),
            "bluestein" => Ok(PlanStrategy::Bluestein),
            other => Err(self.err(&format!("unknown strategy kind `{other}`"))),
        }
    }

    fn parse_entry(&mut self) -> Result<WisdomEntry, FftError> {
        self.expect_byte(b'{')?;

        let mut precision: Option<WisdomPrecision> = None;
        let mut len: Option<usize> = None;
        let mut strategy: Option<PlanStrategy> = None;
        let mut prefer_split: Option<bool> = None;
        let mut measured_ns: Option<u64> = None;

        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;

                match key.as_str() {
                    "precision" => {
                        let s = self.parse_string()?;
                        precision = Some(WisdomPrecision::parse(&s)?);
                    }
                    "len" => len = Some(self.parse_usize()?),
                    "strategy" => strategy = Some(self.parse_strategy()?),
                    "prefer_split" => prefer_split = Some(self.parse_bool()?),
                    "measured_ns" => measured_ns = Some(self.parse_u64()?),
                    _ => return Err(self.err(&format!("unknown entry field `{key}`"))),
                }

                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(self.err("expected `,` or `}` in entry object")),
                }
            }
        }
        self.expect_byte(b'}')?;

        let len = len.ok_or_else(|| self.err("missing `len` in entry"))?;
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        Ok(WisdomEntry {
            len,
            precision: precision.ok_or_else(|| self.err("missing `precision` in entry"))?,
            strategy: strategy.ok_or_else(|| self.err("missing `strategy` in entry"))?,
            prefer_split: prefer_split.unwrap_or(false),
            measured_ns: measured_ns.unwrap_or(0),
        })
    }

    fn parse_gpu_crossover(&mut self) -> Result<GpuCrossoverHint, FftError> {
        self.expect_byte(b'{')?;

        let mut gpu_backend: Option<String> = None;
        let mut gpu_min_elements: Option<usize> = None;
        let mut parallel_min_elements: Option<usize> = None;

        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;

                match key.as_str() {
                    "gpu_backend" => gpu_backend = Some(self.parse_string()?),
                    "gpu_min_elements" => gpu_min_elements = Some(self.parse_usize()?),
                    "parallel_min_elements" => parallel_min_elements = Some(self.parse_usize()?),
                    _ => return Err(self.err(&format!("unknown gpu_crossover field `{key}`"))),
                }

                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(self.err("expected `,` or `}` in gpu_crossover object")),
                }
            }
        }
        self.expect_byte(b'}')?;

        Ok(GpuCrossoverHint {
            gpu_backend: gpu_backend.ok_or_else(|| self.err("missing `gpu_backend`"))?,
            gpu_min_elements: gpu_min_elements
                .ok_or_else(|| self.err("missing `gpu_min_elements`"))?,
            parallel_min_elements: parallel_min_elements
                .ok_or_else(|| self.err("missing `parallel_min_elements`"))?,
        })
    }

    fn parse_wisdom(&mut self) -> Result<FftWisdom, FftError> {
        self.expect_byte(b'{')?;

        let mut schema_version: Option<u32> = None;
        let mut arch: Option<String> = None;
        let mut entries = BTreeMap::new();
        let mut gpu_crossover: Option<GpuCrossoverHint> = None;

        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;

                match key.as_str() {
                    "schema_version" => {
                        let v = self.parse_u64()?;
                        schema_version = Some(
                            u32::try_from(v).map_err(|_| self.err("schema_version overflow"))?,
                        );
                    }
                    "arch" => arch = Some(self.parse_string()?),
                    "gpu_crossover" => gpu_crossover = Some(self.parse_gpu_crossover()?),
                    "entries" => {
                        self.expect_byte(b'[')?;
                        if self.peek() != Some(b']') {
                            loop {
                                let entry = self.parse_entry()?;
                                entries.insert((entry.precision, entry.len), entry);

                                match self.peek() {
                                    Some(b',') => self.pos += 1,
                                    Some(b']') => break,
                                    _ => return Err(self.err("expected `,` or `]` in entries")),
                                }
                            }
                        }
                        self.expect_byte(b']')?;
                    }
                    _ => return Err(self.err(&format!("unknown top-level field `{key}`"))),
                }

                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(self.err("expected `,` or `}` in wisdom object")),
                }
            }
        }
        self.expect_byte(b'}')?;

        let ver = schema_version.ok_or_else(|| self.err("missing `schema_version`"))?;
        if ver != WISDOM_SCHEMA_VERSION {
            return Err(FftError::InvalidParameter {
                message: format!(
                    "unsupported wisdom schema_version {ver} (expected {WISDOM_SCHEMA_VERSION})"
                ),
            });
        }

        let arch = arch.unwrap_or_else(|| current_arch().to_string());

        Ok(FftWisdom {
            schema_version: ver,
            arch,
            entries,
            gpu_crossover,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wisdom_json_round_trips_utf8_and_unicode_escapes_and_merges_gpu_crossover() {
        let mut w = FftWisdom::new();
        w.arch = "aarch64-μarch-\u{0007}-🚀".into();
        let hint = GpuCrossoverHint {
            gpu_backend: "metal".into(),
            gpu_min_elements: 32_768,
            parallel_min_elements: 8_192,
        };
        w.set_gpu_crossover(hint.clone());

        let json = w.export_json();
        assert!(json.contains("\\u0007"));

        let restored = FftWisdom::import_json(&json).unwrap();
        assert_eq!(restored.arch(), "aarch64-μarch-\u{0007}-🚀");
        assert_eq!(restored.gpu_crossover(), Some(&hint));

        // Verify explicit UTF-16 surrogate pair decoding (`\uD83D\uDE80` == '🚀').
        let surrogate_json =
            r#"{"schema_version":1,"arch":"test-\u03BC-\uD83D\uDE80","entries":[]}"#;
        let parsed = FftWisdom::import_json(surrogate_json).unwrap();
        assert_eq!(parsed.arch(), "test-μ-🚀");

        // Verify merge inherits gpu_crossover when target has none.
        let mut dst = FftWisdom::new();
        assert!(dst.gpu_crossover().is_none());
        dst.merge(&restored);
        assert_eq!(dst.gpu_crossover(), Some(&hint));
    }
}
