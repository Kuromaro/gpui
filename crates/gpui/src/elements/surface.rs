use crate::{
    App, Bounds, Corners, Element, ElementId, GlobalElementId, InspectorElementId, LayoutId,
    ObjectFit, Pixels, Style, StyleRefinement, Styled, Window,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_foundation::CFRetained;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use objc2_core_video::{CVPixelBuffer, CVPixelBufferGetHeight, CVPixelBufferGetWidth};
use refineable::Refineable;

/// A source of a surface's content.
#[derive(Clone, Debug, PartialEq)]
pub enum SurfaceSource {
    /// A CoreVideo image buffer
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    Surface(CFRetained<CVPixelBuffer>),
    /// A Windows D3D11 shared texture surface
    #[cfg(target_os = "windows")]
    Windows {
        /// Shared NT handle wrapper.
        handle: crate::WindowsSurfaceHandle,
        /// Per-draw rendering parameters.
        params: crate::WindowsSurfaceParams,
    },
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl From<CFRetained<CVPixelBuffer>> for SurfaceSource {
    fn from(value: CFRetained<CVPixelBuffer>) -> Self {
        SurfaceSource::Surface(value)
    }
}

#[cfg(target_os = "windows")]
impl From<crate::WindowsSurfaceHandle> for SurfaceSource {
    fn from(handle: crate::WindowsSurfaceHandle) -> Self {
        SurfaceSource::Windows {
            handle,
            params: crate::WindowsSurfaceParams::default(),
        }
    }
}

/// A surface element.
pub struct Surface {
    source: SurfaceSource,
    object_fit: ObjectFit,
    corner_radii: Corners<Pixels>,
    style: StyleRefinement,
}

/// Create a new surface element.
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "windows"))]
pub fn surface(source: impl Into<SurfaceSource>) -> Surface {
    Surface {
        source: source.into(),
        object_fit: ObjectFit::Contain,
        corner_radii: Corners::default(),
        style: Default::default(),
    }
}

/// Create a new Windows D3D11 surface element with explicit rendering parameters.
#[cfg(target_os = "windows")]
pub fn windows_surface(
    handle: crate::WindowsSurfaceHandle,
    params: crate::WindowsSurfaceParams,
) -> Surface {
    Surface {
        source: SurfaceSource::Windows { handle, params },
        object_fit: ObjectFit::Contain,
        corner_radii: Corners::default(),
        style: Default::default(),
    }
}

impl Surface {
    /// Set the object fit for the image.
    pub fn object_fit(mut self, object_fit: ObjectFit) -> Self {
        self.object_fit = object_fit;
        self
    }

    /// Set the corner radii for clipping the surface.
    pub fn corner_radii(mut self, corner_radii: Corners<Pixels>) -> Self {
        self.corner_radii = corner_radii;
        self
    }
}

impl Element for Surface {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.refine(&self.style);
        let layout_id = window.request_layout(style, [], cx);
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Self::PrepaintState {
    }

    fn paint(
        &mut self,
        _global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        #[cfg_attr(
            not(any(target_os = "macos", target_os = "ios", target_os = "windows")),
            allow(unused_variables)
        )]
        bounds: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        _: &mut Self::PrepaintState,
        #[cfg_attr(
            not(any(target_os = "macos", target_os = "ios", target_os = "windows")),
            allow(unused_variables)
        )]
        window: &mut Window,
        _: &mut App,
    ) {
        match &self.source {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            SurfaceSource::Surface(surface) => {
                let size = crate::size(
                    CVPixelBufferGetWidth(surface).into(),
                    CVPixelBufferGetHeight(surface).into(),
                );
                let new_bounds = self.object_fit.get_bounds(bounds, size);
                // TODO: Add support for corner_radii
                window.paint_surface(new_bounds, surface.clone());
            }
            #[cfg(target_os = "windows")]
            SurfaceSource::Windows { handle, params } => {
                let crop_u = (params.uv_rect[2] - params.uv_rect[0]).abs().max(1e-6);
                let crop_v = (params.uv_rect[3] - params.uv_rect[1]).abs().max(1e-6);
                let eff_w = ((handle.width() as f32) * crop_u).round().max(1.0) as i32;
                let eff_h = ((handle.height() as f32) * crop_v).round().max(1.0) as i32;
                let (w, h) = if (params.transform_flags & 1) != 0 {
                    (eff_h, eff_w)
                } else {
                    (eff_w, eff_h)
                };
                let size = crate::size(crate::DevicePixels(w), crate::DevicePixels(h));
                let new_bounds = self.object_fit.get_bounds(bounds, size);
                window.paint_windows_surface(
                    new_bounds,
                    self.corner_radii,
                    handle.clone(),
                    *params,
                );
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }
}

impl Styled for Surface {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}
