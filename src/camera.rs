use eframe::egui;

fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

fn dd_add_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let (s, e) = two_sum_f64(a.0, b);
    let (hi, lo) = two_sum_f64(s, a.1 + e);
    (hi, lo)
}

/// Splits a double-double `(hi, lo)` into 3 `f32` limbs `(l0, l1, l2)` (~72 bits of precision).
pub fn split_dd_to_3xf32(dd: (f64, f64)) -> [f32; 3] {
    let l0 = dd.0 as f32;
    let r1 = dd.0 - f64::from(l0);
    let (s1, e1) = two_sum_f64(r1, dd.1);
    let l1 = s1 as f32;
    let l2 = ((s1 - f64::from(l1)) + e1) as f32;
    [l0, l1, l2]
}

/// 2D complex-plane camera state with double-double center precision for ultra-deep zooms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera2D {
    pub center_x: f64,
    pub center_x_lo: f64,
    pub center_y: f64,
    pub center_y_lo: f64,
    /// Half-height of the viewport in complex-plane units.
    pub half_height: f64,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            center_x: 0.0,
            center_x_lo: 0.0,
            center_y: 0.0,
            center_y_lo: 0.0,
            half_height: 2.0,
        }
    }
}

impl Camera2D {
    pub const MIN_HALF_HEIGHT: f64 = 1e-20;
    pub const MAX_HALF_HEIGHT: f64 = 1e6;

    /// Recalibrates the camera back to the origin `(0 + 0i)` at default zoom.
    pub fn reset_to_origin(&mut self) {
        *self = Self::default();
    }

    pub fn zoom_factor(&self) -> f64 {
        2.0 / self.half_height
    }

    fn shift_center(&mut self, dx: f64, dy: f64) {
        let (xh, xl) = dd_add_f64((self.center_x, self.center_x_lo), dx);
        let (yh, yl) = dd_add_f64((self.center_y, self.center_y_lo), dy);
        self.center_x = xh;
        self.center_x_lo = xl;
        self.center_y = yh;
        self.center_y_lo = yl;
    }

    /// Maps a screen position inside `rect` to complex coordinates `(re, im)` with `+im` pointing up.
    pub fn screen_to_complex(&self, pos: egui::Pos2, rect: egui::Rect) -> (f64, f64) {
        let aspect = (rect.width() / rect.height().max(1.0)) as f64;
        let nx = ((pos.x - rect.center().x) / (rect.width() * 0.5).max(1.0)) as f64;
        let ny = ((rect.center().y - pos.y) / (rect.height() * 0.5).max(1.0)) as f64;
        let zx = (self.center_x + self.center_x_lo) + nx * aspect * self.half_height;
        let zy = (self.center_y + self.center_y_lo) + ny * self.half_height;
        (zx, zy)
    }

    /// Maps complex coordinates `(re, im)` back to a screen position inside `rect`.
    pub fn complex_to_screen(&self, re: f64, im: f64, rect: egui::Rect) -> egui::Pos2 {
        let aspect = (rect.width() / rect.height().max(1.0)) as f64;
        let nx = ((re - self.center_x) - self.center_x_lo) / (aspect * self.half_height);
        let ny = ((im - self.center_y) - self.center_y_lo) / self.half_height;
        let x = rect.center().x + (nx as f32) * (rect.width() * 0.5);
        let y = rect.center().y - (ny as f32) * (rect.height() * 0.5);
        egui::pos2(x, y)
    }

    /// Pans the camera by a pixel delta in `rect`.
    pub fn pan_pixels(&mut self, delta: egui::Vec2, rect_height: f32) {
        if rect_height <= 0.0 {
            return;
        }
        let units_per_px = (2.0 * self.half_height) / rect_height as f64;
        self.shift_center(-(delta.x as f64) * units_per_px, (delta.y as f64) * units_per_px);
    }

    /// Zooms by `scale_factor` (< 1 zooms in, > 1 zooms out) while keeping `anchor` fixed in C.
    pub fn zoom_at(&mut self, anchor: egui::Pos2, rect: egui::Rect, scale_factor: f64) {
        let aspect = (rect.width() / rect.height().max(1.0)) as f64;
        let nx = ((anchor.x - rect.center().x) / (rect.width() * 0.5).max(1.0)) as f64;
        let ny = ((rect.center().y - anchor.y) / (rect.height() * 0.5).max(1.0)) as f64;
        let old_hh = self.half_height;
        let new_hh = (old_hh * scale_factor).clamp(Self::MIN_HALF_HEIGHT, Self::MAX_HALF_HEIGHT);
        self.half_height = new_hh;
        let dh = old_hh - new_hh;
        self.shift_center(nx * aspect * dh, ny * dh);
    }

    /// Formats a complex number with adaptive decimal precision based on current zoom.
    pub fn format_complex(&self, re: f64, im: f64) -> String {
        let decimals = ((-self.half_height.log10()).ceil() as i32 + 3).clamp(4, 16) as usize;
        let sign = if im >= 0.0 { '+' } else { '-' };
        format!("{re:.decimals$} {sign} {:.decimals$}i", im.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_rect() -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 400.0))
    }

    #[test]
    fn center_pixel_maps_to_camera_center() {
        let cam = Camera2D {
            center_x: 1.25,
            center_y: -0.75,
            half_height: 2.0,
            ..Default::default()
        };
        let rect = test_rect();
        let (zx, zy) = cam.screen_to_complex(rect.center(), rect);
        assert!((zx - 1.25).abs() < 1e-12);
        assert!((zy + 0.75).abs() < 1e-12);
    }

    #[test]
    fn zoom_at_keeps_cursor_complex_coordinate_fixed() {
        let mut cam = Camera2D::default();
        let rect = test_rect();
        let cursor = egui::pos2(600.0, 120.0);
        let (before_x, before_y) = cam.screen_to_complex(cursor, rect);
        cam.zoom_at(cursor, rect, 0.4);
        let (after_x, after_y) = cam.screen_to_complex(cursor, rect);
        assert!((before_x - after_x).abs() < 1e-11);
        assert!((before_y - after_y).abs() < 1e-11);
    }

    #[test]
    fn reset_to_origin_recalibrates_to_zero() {
        let mut cam = Camera2D {
            center_x: 3.5,
            center_y: -2.1,
            half_height: 0.01,
            ..Default::default()
        };
        cam.reset_to_origin();
        assert_eq!(cam, Camera2D::default());
    }

    #[test]
    fn format_complex_increases_precision_at_deep_zoom() {
        let shallow = Camera2D::default();
        let deep = Camera2D {
            half_height: 1e-8,
            ..Default::default()
        };
        let s1 = shallow.format_complex(0.123456789012, -0.5);
        let s2 = deep.format_complex(0.123456789012, -0.5);
        assert!(s2.len() > s1.len());
        assert!(s2.contains("0.12345678901"));
    }

    #[test]
    fn screen_and_complex_round_trip() {
        let cam = Camera2D {
            center_x: -0.5,
            center_y: 0.75,
            half_height: 1.5,
            ..Default::default()
        };
        let rect = test_rect();
        let p = egui::pos2(235.0, 310.0);
        let (re, im) = cam.screen_to_complex(p, rect);
        let back = cam.complex_to_screen(re, im, rect);
        assert!((back.x - p.x).abs() < 1e-3);
        assert!((back.y - p.y).abs() < 1e-3);
    }

    #[test]
    fn double_double_preserves_sub_f64_center_shift() {
        let mut cam = Camera2D {
            center_x: 1.0,
            center_x_lo: 0.0,
            center_y: 0.0,
            center_y_lo: 0.0,
            half_height: 1e-18,
        };
        cam.pan_pixels(egui::vec2(-100.0, 0.0), 400.0);
        let limbs = split_dd_to_3xf32((cam.center_x, cam.center_x_lo));
        assert_eq!(limbs[0], 1.0);
        assert!((f64::from(limbs[1]) + f64::from(limbs[2]) - 5e-19).abs() < 1e-21);
    }
}
