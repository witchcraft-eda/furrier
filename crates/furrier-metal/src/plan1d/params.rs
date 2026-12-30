//! Shared Metal pass-parameter packing, alignment utilities, and inline buffer bindings.

use std::mem::MaybeUninit;

use cauldrun_metal::MetalPod;
use furrier_core::Normalization;

use crate::MetalFftError;
use crate::graph::GraphBuffer;
use crate::msl::{
    ApftParams, Bf16ConvertParams, BluesteinParams, ChannelizerParams, CmulBroadcastParams,
    Conv1dTgParams, Conv2dOlsParams, Conv3dOlsParams, DctParams, FourStepTwiddleParams,
    NufftParams, NufftScanParams, RfftParams, ScaleCopyParams, StftFrameParams, StockhamParams,
    TgHighRadixParams, TgMixedParams, TgRadix2BatchedParams, TgRadix2DsParams, TgRadix2Params,
    TorusParams, TransposeParams, WelchAccumParams, ZeroFillParams,
};

/// Metal buffer sub-slice alignment (256 bytes satisfies all Apple GPU constant/device rules).
pub(crate) const SUB_BUFFER_ALIGN: usize = 256;

#[inline]
pub(crate) fn checked_align_up(bytes: usize, align: usize) -> Option<usize> {
    bytes.checked_add(align - 1).map(|v| (v / align) * align)
}

#[inline]
pub(crate) fn to_u32(v: usize) -> Result<u32, MetalFftError> {
    u32::try_from(v).map_err(|_| MetalFftError::ExceedsGpuLimit)
}

#[inline]
pub(crate) const fn norm_tag(norm: Normalization) -> u64 {
    match norm {
        Normalization::Unnormalized => 0,
        Normalization::Normalized => 1,
        Normalization::Ortho => 2,
    }
}

pub(crate) enum ParamBox {
    TgRadix2(TgRadix2Params),
    TgRadix2Ds(TgRadix2DsParams),
    TgRadix2Batched(TgRadix2BatchedParams),
    TgHighRadix(TgHighRadixParams),
    TgMixed(TgMixedParams),
    Stockham(StockhamParams),
    FourStepTwiddle(FourStepTwiddleParams),
    ScaleCopy(ScaleCopyParams),
    Bluestein(BluesteinParams),
    Rfft(RfftParams),
    Transpose(TransposeParams),
    Dct(DctParams),
    CmulBroadcast(CmulBroadcastParams),
    StftFrame(StftFrameParams),
    WelchAccum(WelchAccumParams),
    Torus(TorusParams),
    Nufft(NufftParams),
    NufftScan(NufftScanParams),
    Channelizer(ChannelizerParams),
    Apft(ApftParams),
    Conv1dTg(Conv1dTgParams),
    Conv2dOls(Conv2dOlsParams),
    Conv3dOls(Conv3dOlsParams),
    ZeroFill(ZeroFillParams),
    Bf16Convert(Bf16ConvertParams),
}

#[inline]
fn pod_as_bytes<T: MetalPod>(val: &T) -> &[u8] {
    const {
        assert!(std::mem::size_of::<T>() <= SUB_BUFFER_ALIGN);
    }

    // SAFETY: `MetalPod` guarantees padding-free initialized bytes valid for `size_of::<T>()`.
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

impl ParamBox {
    #[inline]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::TgRadix2(p) => pod_as_bytes(p),
            Self::TgRadix2Ds(p) => pod_as_bytes(p),
            Self::TgRadix2Batched(p) => pod_as_bytes(p),
            Self::TgHighRadix(p) => pod_as_bytes(p),
            Self::TgMixed(p) => pod_as_bytes(p),
            Self::Stockham(p) => pod_as_bytes(p),
            Self::FourStepTwiddle(p) => pod_as_bytes(p),
            Self::ScaleCopy(p) => pod_as_bytes(p),
            Self::Bluestein(p) => pod_as_bytes(p),
            Self::Rfft(p) => pod_as_bytes(p),
            Self::Transpose(p) => pod_as_bytes(p),
            Self::Dct(p) => pod_as_bytes(p),
            Self::CmulBroadcast(p) => pod_as_bytes(p),
            Self::StftFrame(p) => pod_as_bytes(p),
            Self::WelchAccum(p) => pod_as_bytes(p),
            Self::Torus(p) => pod_as_bytes(p),
            Self::Nufft(p) => pod_as_bytes(p),
            Self::NufftScan(p) => pod_as_bytes(p),
            Self::Channelizer(p) => pod_as_bytes(p),
            Self::Apft(p) => pod_as_bytes(p),
            Self::Conv1dTg(p) => pod_as_bytes(p),
            Self::Conv2dOls(p) => pod_as_bytes(p),
            Self::Conv3dOls(p) => pod_as_bytes(p),
            Self::ZeroFill(p) => pod_as_bytes(p),
            Self::Bf16Convert(p) => pod_as_bytes(p),
        }
    }
}

/// Buffer binding recorded in a [`super::PassRecorder`] (resolved against an aliased arena on execute).
#[derive(Clone, Copy)]
pub(crate) struct PassBufferBinding<'b> {
    pub index: usize,
    pub buffer: GraphBuffer<'b>,
    pub offset: usize,
}

impl<'b> PassBufferBinding<'b> {
    #[inline]
    pub fn new(index: usize, buffer: impl Into<GraphBuffer<'b>>) -> Self {
        Self {
            index,
            buffer: buffer.into(),
            offset: 0,
        }
    }

    #[inline]
    pub fn with_offset(index: usize, buffer: impl Into<GraphBuffer<'b>>, offset: usize) -> Self {
        Self {
            index,
            buffer: buffer.into(),
            offset,
        }
    }
}

/// Inline stack-stored buffer bindings (up to 8 per dispatch) eliminating per-pass `Vec` allocations.
pub(crate) struct InlineBindings<'b> {
    items: [MaybeUninit<PassBufferBinding<'b>>; 8],
    len: usize,
}

impl<'b> InlineBindings<'b> {
    #[inline]
    pub fn from_slice(slice: &[PassBufferBinding<'b>]) -> Self {
        assert!(slice.len() <= 8);

        let mut items = [const { MaybeUninit::uninit() }; 8];
        for (dst, &src) in items.iter_mut().zip(slice.iter()) {
            dst.write(src);
        }

        Self {
            items,
            len: slice.len(),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[PassBufferBinding<'b>] {
        // SAFETY: `0..self.len` were initialized in `from_slice` and `MaybeUninit<T>` matches `T`.
        unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }
}
