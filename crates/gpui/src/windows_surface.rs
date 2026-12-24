//! Windows Direct3D 11 shared-texture surface types and adapter tracking.

use std::fmt;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use windows::Win32::Foundation::{CloseHandle, HANDLE};

static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_DEVICE_GENERATION: AtomicU64 = AtomicU64::new(0);
static ACTIVE_ADAPTER_LUID_PACKED: AtomicI64 = AtomicI64::new(0);

/// Registers the DXGI adapter LUID used by the active D3D11 renderer and
/// advances the device generation counter.
pub fn set_active_adapter_luid(low: u32, high: i32) -> u64 {
    let packed = ((high as i64) << 32) | (low as u64 as i64);
    ACTIVE_ADAPTER_LUID_PACKED.store(packed, Ordering::Release);
    ACTIVE_DEVICE_GENERATION.fetch_add(1, Ordering::AcqRel) + 1
}

/// Returns the active D3D11 adapter LUID as `(low, high, device_generation)`.
pub fn active_adapter_luid() -> Option<(u32, i32, u64)> {
    let generation = ACTIVE_DEVICE_GENERATION.load(Ordering::Acquire);
    if generation == 0 {
        return None;
    }
    let packed = ACTIVE_ADAPTER_LUID_PACKED.load(Ordering::Acquire) as u64;
    let low = packed as u32;
    let high = (packed >> 32) as i32;
    Some((low, high, generation))
}

/// Returns the current D3D11 renderer device generation (`0` before initialization).
pub fn active_device_generation() -> u64 {
    ACTIVE_DEVICE_GENERATION.load(Ordering::Acquire)
}

/// Pixel format of a shared D3D11 surface texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum WindowsSurfaceFormat {
    /// `DXGI_FORMAT_B8G8R8A8_UNORM`
    #[default]
    Bgra8Unorm = 0,
    /// `DXGI_FORMAT_R8G8B8A8_UNORM`
    Rgba8Unorm = 1,
    /// `DXGI_FORMAT_NV12` (8-bit Y + interleaved UV)
    Nv12 = 2,
    /// `DXGI_FORMAT_P010` (10-bit Y + interleaved UV in high bits of u16)
    P010 = 3,
}

/// Color space / transfer function used when sampling a shared D3D11 surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum WindowsSurfaceColorSpace {
    /// Standard sRGB / RGB passthrough
    #[default]
    Srgb = 0,
    /// Rec.709 limited range (Y: 16..235, UV: 16..240)
    Bt709Limited = 1,
    /// Rec.709 full range (0..255)
    Bt709Full = 2,
    /// Rec.2020 PQ (ST.2084) HDR limited range tone-mapped to SDR sRGB
    Bt2020PqHdr = 3,
    /// Rec.2020 PQ (ST.2084) HDR full range tone-mapped to SDR sRGB
    Bt2020PqHdrFull = 4,
}

/// Filtering mode used by the D3D11 surface pixel shader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum WindowsSurfaceFilter {
    /// Hardware bilinear sampling.
    #[default]
    Linear = 0,
    /// 4x4 Mitchell-Netravali downscaling filter when minifying, bilinear otherwise.
    Mitchell = 1,
}

/// Transform flag: rotate clockwise by 90 degrees (stored in bits `0..=1`).
pub const SURFACE_TRANSFORM_ROTATE_90: u32 = 1;
/// Transform flag: rotate clockwise by 180 degrees.
pub const SURFACE_TRANSFORM_ROTATE_180: u32 = 2;
/// Transform flag: rotate clockwise by 270 degrees.
pub const SURFACE_TRANSFORM_ROTATE_270: u32 = 3;
/// Transform flag: flip horizontally.
pub const SURFACE_TRANSFORM_FLIP_X: u32 = 1 << 2;
/// Transform flag: flip vertically.
pub const SURFACE_TRANSFORM_FLIP_Y: u32 = 1 << 3;

/// Per-draw rendering parameters for a Windows D3D11 shared surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowsSurfaceParams {
    /// Normalized UV crop rect `[u_min, v_min, u_max, v_max]`.
    pub uv_rect: [f32; 4],
    /// Rotation (`0..=3` in bits 0..2) and flip flags (`SURFACE_TRANSFORM_FLIP_*`).
    pub transform_flags: u32,
    /// Underlying texture pixel format.
    pub format: WindowsSurfaceFormat,
    /// Source color space / transfer curve.
    pub color_space: WindowsSurfaceColorSpace,
    /// Resampling filter mode.
    pub filter: WindowsSurfaceFilter,
    /// Surface opacity multiplier in `[0.0, 1.0]`.
    pub opacity: f32,
    /// Checkerboard backdrop behind transparent pixels (`0`: none, `1`: dark, `2`: light).
    pub checkerboard_mode: u32,
}

impl Default for WindowsSurfaceParams {
    fn default() -> Self {
        Self {
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            transform_flags: 0,
            format: WindowsSurfaceFormat::Rgba8Unorm,
            color_space: WindowsSurfaceColorSpace::Srgb,
            filter: WindowsSurfaceFilter::Mitchell,
            opacity: 1.0,
            checkerboard_mode: 0,
        }
    }
}

struct WindowsSurfaceInner {
    surface_id: u64,
    device_generation: u64,
    shared_handle: isize,
    width: u32,
    height: u32,
    keyed_mutex: bool,
    alive: Arc<()>,
}

impl Drop for WindowsSurfaceInner {
    fn drop(&mut self) {
        if self.shared_handle != 0 {
            // SAFETY: Ownership of the NT HANDLE was transferred to `WindowsSurfaceHandle`
            // and is closed exactly once when the last clone drops.
            unsafe {
                let _ = CloseHandle(HANDLE(self.shared_handle as *mut core::ffi::c_void));
            }
        }
    }
}

/// Thread-safe handle owning a DXGI shared NT `HANDLE` and lifetime token.
///
/// The D3D11 renderer caches the opened `ID3D11Texture2D` / SRV alongside a
/// `Weak<()>` to the internal token and automatically drops cached resources
/// once the last clone of this handle is dropped.
#[derive(Clone)]
pub struct WindowsSurfaceHandle {
    inner: Arc<WindowsSurfaceInner>,
}

impl fmt::Debug for WindowsSurfaceHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowsSurfaceHandle")
            .field("surface_id", &self.inner.surface_id)
            .field("device_generation", &self.inner.device_generation)
            .field("width", &self.inner.width)
            .field("height", &self.inner.height)
            .field("keyed_mutex", &self.inner.keyed_mutex)
            .finish()
    }
}

impl PartialEq for WindowsSurfaceHandle {
    fn eq(&self, other: &Self) -> bool {
        self.inner.surface_id == other.inner.surface_id
    }
}

impl Eq for WindowsSurfaceHandle {}

impl WindowsSurfaceHandle {
    /// Creates a new handle taking ownership of a DXGI shared NT `HANDLE`.
    ///
    /// # Safety
    ///
    /// `shared_handle` must be a valid, uniquely owned NT `HANDLE` created with
    /// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` (and `SHARED_KEYEDMUTEX` if
    /// `keyed_mutex` is `true`). `CloseHandle` will be called on drop.
    pub unsafe fn from_shared_handle(
        shared_handle: isize,
        width: u32,
        height: u32,
        device_generation: u64,
        keyed_mutex: bool,
    ) -> Self {
        Self {
            inner: Arc::new(WindowsSurfaceInner {
                surface_id: NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed),
                device_generation,
                shared_handle,
                width,
                height,
                keyed_mutex,
                alive: Arc::new(()),
            }),
        }
    }

    /// Returns `true` if this handle is the sole remaining clone (safe to reuse a ring slot).
    #[inline]
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }

    /// Returns `true` if this surface matches the currently active D3D11 device generation.
    #[inline]
    pub fn is_valid_for_current_device(&self) -> bool {
        self.inner.device_generation == active_device_generation()
    }

    /// Unique identifier for renderer-side SRV caching.
    #[inline]
    pub fn surface_id(&self) -> u64 {
        self.inner.surface_id
    }

    /// Device generation this surface was created for.
    #[inline]
    pub fn device_generation(&self) -> u64 {
        self.inner.device_generation
    }

    /// Raw DXGI shared NT `HANDLE` value.
    #[inline]
    pub fn shared_handle(&self) -> isize {
        self.inner.shared_handle
    }

    /// Texture width in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.inner.width
    }

    /// Texture height in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.inner.height
    }

    /// Whether the underlying shared texture uses `IDXGIKeyedMutex` (key 0).
    #[inline]
    pub fn keyed_mutex(&self) -> bool {
        self.inner.keyed_mutex
    }

    /// Weak lifetime token observed by the D3D11 renderer cache.
    #[inline]
    pub fn alive_token(&self) -> Weak<()> {
        Arc::downgrade(&self.inner.alive)
    }
}
