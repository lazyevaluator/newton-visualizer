use crate::camera::{split_dd_to_3xf32, Camera2D};
#[cfg(not(target_arch = "wasm32"))]
use crate::export::export_fractal_png;
use crate::expr::{parse_expr, Expr};
use crate::orbit::{compute_newton_orbit, OrbitResult};
use crate::renderer::{
    FractalPaintCallback, FractalRenderResources, FractalUniforms, LightingUniforms,
};
use crate::roots::find_finite_roots;
use crate::shader_gen::generate_wgsl;
#[cfg(target_arch = "wasm32")]
use crate::share::decode_hash;
use crate::share::{encode_hash, ShareState};
use eframe::egui;
use eframe::egui_wgpu;
#[cfg(not(target_arch = "wasm32"))]
use eframe::egui_wgpu::wgpu;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

const PRESETS: &[(&str, &str)] = &[
    ("z³ - 1", "z^3 - 1"),
    ("z³ - c", "z^3 - c"),
    ("z⁵ - 1", "z^5 - 1"),
    ("(z²-1)/(z-2)", "(z^2 - 1)/(z - 2)"),
    ("sin(z)", "sin(z)"),
    ("asin(z)", "asin(z)"),
    ("cos(z) - z", "cos(z) - z"),
    ("exp(z) - 1", "exp(z) - 1"),
    ("sin(exp(z)) - 1", "sin(exp(z)) - 1"),
    ("z⁴ + 0.5sin(z) - 1", "z^4 + 0.5*sin(z) - 1"),
];

const PALETTE_NAMES: &[&str] = &[
    "Classic HSV",
    "Ocean",
    "Cyberpunk",
    "Solar Fire",
    "Pastel",
    "Monochrome",
    "Aurora",
    "Inferno",
    "Twilight",
    "Emerald",
    "Synthwave",
    "Copper & Ice",
    "Rainbow Silk",
    "Midnight Gold",
    "Custom",
];

#[derive(Clone, Copy, PartialEq)]
struct OrbitCacheKey {
    z0: (f64, f64),
    shader_version: u64,
    c_re: f32,
    c_im: f32,
    damp_re: f32,
    damp_im: f32,
    max_iter: u32,
    tol_exp: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrecisionMode {
    Auto,
    FastF32,
    DeepDf64,
    DeepQf96,
}

pub struct NewtonFractalApp {
    function_input: String,
    parsed_expr: Expr,
    parse_error: Option<String>,
    wgsl_source: Arc<String>,
    shader_version: u64,
    finite_roots: Option<Vec<(f64, f64)>>,
    show_roots: bool,
    show_orbit: bool,
    locked_orbit_z0: Option<(f64, f64)>,
    orbit_cache: Option<(OrbitCacheKey, OrbitResult)>,
    show_orbit_inspector: bool,
    show_grid: bool,
    share_copied_until_secs: f64,

    camera: Camera2D,

    // Fractal parameters
    max_iterations: u32,
    tolerance_exp: f32,
    damping_re: f32,
    damping_im: f32,
    param_c_re: f32,
    param_c_im: f32,
    palette_id: u32,
    custom_colors: [[f32; 3]; 4],
    rng_state: u64,
    domain_coloring: bool,
    band_strength: f32,
    basin_glow: f32,
    bloom: f32,
    conv_order_mix: f32,
    glow: f32,
    hue_deg: f32,
    vivid: f32,
    density: f32,
    offset: f32,
    precision_mode: PrecisionMode,

    // Dynamic resolution
    interactive_scale: f32,
    idle_scale: f32,
    aa_enabled: bool,
    last_interaction_secs: f64,
    current_time_secs: f64,
    hovered_z: Option<(f64, f64)>,
    has_more_tiles: Arc<AtomicBool>,

    // Floating panel visibility
    show_function: bool,
    show_colors: bool,
    show_convergence: bool,
    show_resolution: bool,

    #[cfg(not(target_arch = "wasm32"))]
    wgpu_device: Option<wgpu::Device>,
    #[cfg(not(target_arch = "wasm32"))]
    wgpu_queue: Option<wgpu::Queue>,
    #[cfg(not(target_arch = "wasm32"))]
    export_status: Option<String>,
}

impl NewtonFractalApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::light());

        #[cfg(not(target_arch = "wasm32"))]
        let mut wgpu_device = None;
        #[cfg(not(target_arch = "wasm32"))]
        let mut wgpu_queue = None;
        if let Some(wgpu_state) = &cc.wgpu_render_state {
            let resources =
                FractalRenderResources::new(&wgpu_state.device, wgpu_state.target_format);
            wgpu_state
                .renderer
                .write()
                .callback_resources
                .insert(resources);
            #[cfg(not(target_arch = "wasm32"))]
            {
                wgpu_device = Some(wgpu_state.device.clone());
                wgpu_queue = Some(wgpu_state.queue.clone());
            }
        }

        #[cfg(target_arch = "wasm32")]
        let init_share = web_sys::window()
            .and_then(|w| w.location().hash().ok())
            .and_then(|h| decode_hash(&h));
        #[cfg(not(target_arch = "wasm32"))]
        let init_share: Option<ShareState> = None;

        let mut initial = ShareState::default();
        if let Some(s) = init_share {
            if parse_expr(&s.f).is_ok() {
                initial = s;
            }
        }
        initial.p = initial.p.min((PALETTE_NAMES.len() - 1) as u32);

        let expr = parse_expr(&initial.f).expect("initial function must parse");
        let wgsl = generate_wgsl(&expr);
        let finite_roots = find_finite_roots(&expr, (initial.cr as f64, initial.ci as f64));

        Self {
            function_input: initial.f,
            parsed_expr: expr,
            parse_error: None,
            wgsl_source: Arc::new(wgsl),
            shader_version: 1,
            finite_roots,
            show_roots: true,
            show_orbit: false,
            locked_orbit_z0: None,
            orbit_cache: None,
            show_orbit_inspector: false,
            show_grid: false,
            share_copied_until_secs: -1.0,
            camera: Camera2D {
                center_x: initial.cx,
                center_x_lo: 0.0,
                center_y: initial.cy,
                center_y_lo: 0.0,
                half_height: initial.hh.clamp(Camera2D::MIN_HALF_HEIGHT, Camera2D::MAX_HALF_HEIGHT),
            },
            max_iterations: initial.mi,
            tolerance_exp: initial.te,
            damping_re: initial.dr,
            damping_im: initial.di,
            param_c_re: initial.cr,
            param_c_im: initial.ci,
            palette_id: initial.p,
            custom_colors: [
                [0.12, 0.14, 0.48],
                [0.95, 0.28, 0.45],
                [0.98, 0.78, 0.22],
                [0.12, 0.85, 0.80],
            ],
            rng_state: 0x5EED_CAFE_1234_5678,
            domain_coloring: initial.dc,
            band_strength: initial.bs,
            basin_glow: initial.bg,
            bloom: initial.bl,
            conv_order_mix: initial.co,
            glow: initial.g,
            hue_deg: initial.h,
            vivid: initial.v,
            density: initial.d,
            offset: initial.o,
            precision_mode: PrecisionMode::Auto,
            interactive_scale: 0.5,
            idle_scale: 1.5,
            aa_enabled: true,
            last_interaction_secs: -1.0,
            current_time_secs: 0.0,
            hovered_z: None,
            has_more_tiles: Arc::new(AtomicBool::new(false)),
            show_function: true,
            show_colors: false,
            show_convergence: false,
            show_resolution: false,
            #[cfg(not(target_arch = "wasm32"))]
            wgpu_device,
            #[cfg(not(target_arch = "wasm32"))]
            wgpu_queue,
            #[cfg(not(target_arch = "wasm32"))]
            export_status: None,
        }
    }

    fn apply_function_input(&mut self) {
        match parse_expr(&self.function_input) {
            Ok(expr) => {
                self.parse_error = None;
                self.wgsl_source = Arc::new(generate_wgsl(&expr));
                self.shader_version = self.shader_version.wrapping_add(1);
                self.finite_roots =
                    find_finite_roots(&expr, (self.param_c_re as f64, self.param_c_im as f64));
                self.parsed_expr = expr;
                self.mark_interaction();
            }
            Err(err) => {
                self.parse_error = Some(err.to_string());
            }
        }
    }

    fn mark_interaction(&mut self) {
        self.last_interaction_secs = self.current_time_secs;
    }

    fn recalibrate_origin(&mut self) {
        self.camera.reset_to_origin();
        self.mark_interaction();
    }

    fn copy_share_link(&mut self, ctx: &egui::Context) {
        let state = ShareState {
            f: self.function_input.clone(),
            cx: self.camera.center_x + self.camera.center_x_lo,
            cy: self.camera.center_y + self.camera.center_y_lo,
            hh: self.camera.half_height,
            p: self.palette_id,
            g: self.glow,
            h: self.hue_deg,
            v: self.vivid,
            d: self.density,
            o: self.offset,
            bs: self.band_strength,
            bg: self.basin_glow,
            bl: self.bloom,
            co: self.conv_order_mix,
            mi: self.max_iterations,
            te: self.tolerance_exp,
            dr: self.damping_re,
            di: self.damping_im,
            cr: self.param_c_re,
            ci: self.param_c_im,
            dc: self.domain_coloring,
        };
        let hash = encode_hash(&state);

        #[cfg(target_arch = "wasm32")]
        let url = {
            if let Some(win) = web_sys::window() {
                let loc = win.location();
                let _ = loc.set_hash(&format!("#{hash}"));
                loc.href()
                    .unwrap_or_else(|_| format!("https://lazyevaluator.github.io/newton-visualizer/#{hash}"))
            } else {
                format!("https://lazyevaluator.github.io/newton-visualizer/#{hash}")
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let url = format!("https://lazyevaluator.github.io/newton-visualizer/#{hash}");

        ctx.copy_text(url);
        self.share_copied_until_secs = self.current_time_secs + 2.0;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn run_export(&mut self, width: u32, height: u32) {
        let (Some(device), Some(queue)) = (&self.wgpu_device, &self.wgpu_queue) else {
            self.export_status = Some("wgpu device unavailable".to_owned());
            return;
        };

        let [cx0, cx1, cx2] = split_dd_to_3xf32((self.camera.center_x, self.camera.center_x_lo));
        let [cy0, cy1, cy2] = split_dd_to_3xf32((self.camera.center_y, self.camera.center_y_lo));
        let [hh0, hh1, hh2] = split_dd_to_3xf32((self.camera.half_height, 0.0));
        let prec_code = self.precision_code();

        let fractal_uniforms = FractalUniforms {
            center: [cx0, cx1, cy0, cy1],
            view: [hh0, hh1, width as f32 / height as f32, self.damping_re],
            params_u: [
                self.max_iterations,
                0,
                u32::from(self.domain_coloring),
                prec_code,
            ],
            params_f: [
                10.0_f32.powf(self.tolerance_exp),
                width as f32,
                height as f32,
                0.0,
            ],
            extra_c: [self.param_c_re, self.param_c_im, self.damping_im, 0.0],
            qf_lo: [cx2, cy2, hh2, 0.0],
        };

        let lighting_uniforms = LightingUniforms {
            mode: [
                self.palette_id,
                u32::from(self.aa_enabled),
                u32::from(self.domain_coloring),
                0,
            ],
            color_params: [
                self.glow,
                self.hue_deg.to_radians(),
                self.vivid,
                self.density,
            ],
            extra: [
                self.offset,
                self.band_strength,
                self.basin_glow,
                self.conv_order_mix,
            ],
            custom_colors: self.custom_colors_rgba(),
            bloom_params: [self.bloom, 0.65, 0.0, 0.0],
        };

        match export_fractal_png(
            device,
            queue,
            &self.wgsl_source,
            fractal_uniforms,
            lighting_uniforms,
            width,
            height,
        ) {
            Ok(path) => {
                self.export_status = Some(format!("Saved: {}", path.display()));
            }
            Err(err) => {
                self.export_status = Some(format!("Export failed: {err}"));
            }
        }
    }

    fn custom_colors_rgba(&self) -> [[f32; 4]; 4] {
        self.custom_colors
            .map(|[r, g, b]| [r, g, b, 1.0])
    }

    fn randomize_custom_colors(&mut self) {
        for slot in &mut self.custom_colors {
            for ch in slot.iter_mut() {
                self.rng_state = self
                    .rng_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((self.rng_state >> 33) as f32) / (u32::MAX as f32 * 0.5);
                *ch = v.clamp(0.05, 0.98);
            }
        }
    }

    fn precision_code(&self) -> u32 {
        match self.precision_mode {
            PrecisionMode::Auto => {
                let z = self.camera.zoom_factor();
                if z >= 1e11 {
                    2
                } else if z >= 5_000.0 {
                    1
                } else {
                    0
                }
            }
            PrecisionMode::FastF32 => 0,
            PrecisionMode::DeepDf64 => 1,
            PrecisionMode::DeepQf96 => 2,
        }
    }

    fn translucent_frame() -> egui::Frame {
        egui::Frame::NONE
            .fill(egui::Color32::from_rgba_unmultiplied(255, 255, 255, 215))
            .stroke(egui::Stroke::new(
                1.0,
                egui::Color32::from_rgba_unmultiplied(0, 0, 0, 38),
            ))
            .corner_radius(10.0)
            .inner_margin(egui::Margin::same(12))
    }

    fn hud_frame() -> egui::Frame {
        egui::Frame::NONE
            .fill(egui::Color32::from_rgba_unmultiplied(255, 255, 255, 215))
            .stroke(egui::Stroke::new(
                1.0,
                egui::Color32::from_rgba_unmultiplied(0, 0, 0, 35),
            ))
            .corner_radius(10.0)
            .inner_margin(egui::Margin::symmetric(10, 6))
    }

    fn draw_orbit_path(
        painter: &egui::Painter,
        orbit: &[(f64, f64)],
        camera: &Camera2D,
        rect: egui::Rect,
        is_locked: bool,
    ) {
        if orbit.len() < 2 {
            return;
        }
        let line_color = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 225);
        let stroke = egui::Stroke::new(1.2, line_color);
        let clip = rect.expand(2000.0);

        for pair in orbit.windows(2) {
            let p0 = camera.complex_to_screen(pair[0].0, pair[0].1, rect);
            let p1 = camera.complex_to_screen(pair[1].0, pair[1].1, rect);
            if !clip.contains(p0) && !clip.contains(p1) {
                continue;
            }
            let delta = p1 - p0;
            let len = delta.length();
            if len < 1.0 {
                continue;
            }
            painter.line_segment([p0, p1], stroke);

            // Tiny white arrowhead scaled proportionally with segment/zoom
            let head_len = (len * 0.22).clamp(2.5, 6.0);
            let dir = delta / len;
            let perp = egui::vec2(-dir.y, dir.x);
            let w1 = p1 - dir * head_len + perp * (head_len * 0.45);
            let w2 = p1 - dir * head_len - perp * (head_len * 0.45);
            painter.line_segment([p1, w1], stroke);
            painter.line_segment([p1, w2], stroke);
        }

        for (idx, &(zx, zy)) in orbit.iter().enumerate() {
            let p = camera.complex_to_screen(zx, zy, rect);
            if rect.expand(8.0).contains(p) {
                let r = if idx == 0 { 3.2 } else { 2.0 };
                painter.circle_filled(p, r, egui::Color32::WHITE);
                if idx == 0 && is_locked {
                    painter.circle_stroke(p, 6.5, egui::Stroke::new(1.5, egui::Color32::WHITE));
                }
            }
        }
    }

    fn draw_grid(painter: &egui::Painter, camera: &Camera2D, rect: egui::Rect) {
        let raw_step = (camera.half_height * 0.45).max(1e-12);
        let pow10 = 10.0_f64.powf(raw_step.log10().floor());
        let ratio = raw_step / pow10;
        let step = if ratio < 2.0 {
            pow10
        } else if ratio < 5.0 {
            2.0 * pow10
        } else {
            5.0 * pow10
        };

        let (min_x, min_y) = camera.screen_to_complex(rect.left_bottom(), rect);
        let (max_x, max_y) = camera.screen_to_complex(rect.right_top(), rect);

        let grid_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 36));
        let axis_stroke = egui::Stroke::new(1.3, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 95));
        let label_color = egui::Color32::from_rgba_unmultiplied(245, 248, 255, 175);
        let font = egui::FontId::monospace(10.0);

        let start_kx = (min_x / step).floor() as i64;
        let end_kx = (max_x / step).ceil() as i64;
        for kx in start_kx..=end_kx {
            let x = kx as f64 * step;
            let p = camera.complex_to_screen(x, camera.center_y, rect);
            let stroke = if kx == 0 { axis_stroke } else { grid_stroke };
            painter.line_segment(
                [egui::pos2(p.x, rect.top()), egui::pos2(p.x, rect.bottom())],
                stroke,
            );
            if kx != 0 {
                painter.text(
                    egui::pos2(p.x + 3.0, rect.top() + 44.0),
                    egui::Align2::LEFT_TOP,
                    format!("{x:.3}"),
                    font.clone(),
                    label_color,
                );
            }
        }

        let start_ky = (min_y / step).floor() as i64;
        let end_ky = (max_y / step).ceil() as i64;
        for ky in start_ky..=end_ky {
            let y = ky as f64 * step;
            let p = camera.complex_to_screen(camera.center_x, y, rect);
            let stroke = if ky == 0 { axis_stroke } else { grid_stroke };
            painter.line_segment(
                [egui::pos2(rect.left(), p.y), egui::pos2(rect.right(), p.y)],
                stroke,
            );
            if ky != 0 {
                painter.text(
                    egui::pos2(rect.left() + 8.0, p.y - 2.0),
                    egui::Align2::LEFT_BOTTOM,
                    format!("{y:.3}i"),
                    font.clone(),
                    label_color,
                );
            }
        }
    }
}

impl eframe::App for NewtonFractalApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.current_time_secs = ctx.input(|i| i.time);

        let mut active_orbit: Option<((f64, f64), OrbitResult)> = None;

        // 1. Full-screen fractal canvas
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                let (rect, response) =
                    ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());

                if response.dragged_by(egui::PointerButton::Primary) {
                    let delta = response.drag_delta();
                    if delta != egui::Vec2::ZERO {
                        self.camera.pan_pixels(delta, rect.height());
                        self.mark_interaction();
                    }
                }

                if response.double_clicked() {
                    if let Some(pos) = response.interact_pointer_pos() {
                        self.camera.zoom_at(pos, rect, 0.4);
                        self.mark_interaction();
                    }
                }

                self.hovered_z = response
                    .hover_pos()
                    .filter(|p| rect.contains(*p))
                    .map(|p| self.camera.screen_to_complex(p, rect));

                if response.hovered() {
                    let (pinch, scroll) = ui.input(|i| (i.zoom_delta(), i.smooth_scroll_delta.y));
                    let anchor = response.hover_pos().unwrap_or_else(|| rect.center());
                    if (pinch - 1.0).abs() > 1e-4 {
                        self.camera.zoom_at(anchor, rect, 1.0 / pinch as f64);
                        self.mark_interaction();
                    } else if scroll.abs() > 0.0 {
                        let zoom_factor = (1.0_f64 - scroll as f64 * 0.0025).clamp(0.5, 2.0);
                        self.camera.zoom_at(anchor, rect, zoom_factor);
                        self.mark_interaction();
                    }
                }

                let is_interacting =
                    (self.current_time_secs - self.last_interaction_secs) < 0.16;
                if is_interacting {
                    ctx.request_repaint_after(Duration::from_millis(40));
                }
                let res_scale = if is_interacting {
                    self.interactive_scale
                } else {
                    self.idle_scale
                };

                let ppp = ctx.pixels_per_point();
                let target_w = ((rect.width() * ppp * res_scale).round() as u32).max(1);
                let target_h = ((rect.height() * ppp * res_scale).round() as u32).max(1);

                let [cx0, cx1, cx2] =
                    split_dd_to_3xf32((self.camera.center_x, self.camera.center_x_lo));
                let [cy0, cy1, cy2] =
                    split_dd_to_3xf32((self.camera.center_y, self.camera.center_y_lo));
                let [hh0, hh1, hh2] = split_dd_to_3xf32((self.camera.half_height, 0.0));
                let aspect = rect.width() / rect.height().max(1.0);
                let prec_code = self.precision_code();

                let uniforms = FractalUniforms {
                    center: [cx0, cx1, cy0, cy1],
                    view: [hh0, hh1, aspect, self.damping_re],
                    params_u: [
                        self.max_iterations,
                        0,
                        u32::from(self.domain_coloring),
                        prec_code,
                    ],
                    params_f: [
                        10.0_f32.powf(self.tolerance_exp),
                        target_w as f32,
                        target_h as f32,
                        0.0,
                    ],
                    extra_c: [self.param_c_re, self.param_c_im, self.damping_im, 0.0],
                    qf_lo: [cx2, cy2, hh2, 0.0],
                };

                let lighting_uniforms = LightingUniforms {
                    mode: [
                        self.palette_id,
                        u32::from(self.aa_enabled && !is_interacting),
                        u32::from(self.domain_coloring),
                        0,
                    ],
                    color_params: [
                        self.glow,
                        self.hue_deg.to_radians(),
                        self.vivid,
                        self.density,
                    ],
                    extra: [
                        self.offset,
                        self.band_strength,
                        self.basin_glow,
                        self.conv_order_mix,
                    ],
                    custom_colors: self.custom_colors_rgba(),
                    bloom_params: [self.bloom, 0.65, 0.0, 0.0],
                };

                let (tile_grid, tiles_per_frame) = if is_interacting {
                    (1, 1)
                } else if prec_code > 0 || self.max_iterations > 128 {
                    (4, 1)
                } else {
                    (4, 2)
                };

                if self.has_more_tiles.load(Ordering::Relaxed) {
                    ctx.request_repaint();
                }

                let callback = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    FractalPaintCallback {
                        uniforms,
                        lighting_uniforms,
                        target_size: [target_w, target_h],
                        shader_version: self.shader_version,
                        wgsl_source: Arc::clone(&self.wgsl_source),
                        tile_grid,
                        tiles_per_frame,
                        has_more_tiles: Arc::clone(&self.has_more_tiles),
                    },
                );
                ui.painter().add(callback);

                let overlay_painter = ui.painter().with_clip_rect(rect);

                if self.show_grid {
                    Self::draw_grid(&overlay_painter, &self.camera, rect);
                }

                if response.secondary_clicked() {
                    if self.locked_orbit_z0.is_some() {
                        self.locked_orbit_z0 = None;
                    } else if let Some(pos) = response.interact_pointer_pos() {
                        let z0 = self.camera.screen_to_complex(pos, rect);
                        self.locked_orbit_z0 = Some(z0);
                        self.show_orbit = true;
                        self.show_orbit_inspector = true;
                    }
                }

                if !ctx.egui_wants_keyboard_input() && ui.input(|i| i.key_pressed(egui::Key::L)) {
                    if self.locked_orbit_z0.is_some() {
                        self.locked_orbit_z0 = None;
                    } else if let Some(z0) = self.hovered_z {
                        self.locked_orbit_z0 = Some(z0);
                        self.show_orbit = true;
                        self.show_orbit_inspector = true;
                    }
                }

                let orbit_z0 = self.locked_orbit_z0.or(if self.show_orbit && !self.domain_coloring {
                    self.hovered_z
                } else {
                    None
                });
                if (self.show_orbit || self.locked_orbit_z0.is_some()) && !self.domain_coloring {
                    if let Some(z0) = orbit_z0 {
                        let key = OrbitCacheKey {
                            z0,
                            shader_version: self.shader_version,
                            c_re: self.param_c_re,
                            c_im: self.param_c_im,
                            damp_re: self.damping_re,
                            damp_im: self.damping_im,
                            max_iter: self.max_iterations,
                            tol_exp: self.tolerance_exp,
                        };
                        let res = if let Some((cached_key, cached_res)) = &self.orbit_cache {
                            if *cached_key == key {
                                cached_res.clone()
                            } else {
                                let tol = 10.0_f64.powf(self.tolerance_exp as f64);
                                let computed = compute_newton_orbit(
                                    &self.parsed_expr,
                                    z0,
                                    (self.param_c_re as f64, self.param_c_im as f64),
                                    (self.damping_re as f64, self.damping_im as f64),
                                    self.max_iterations,
                                    tol,
                                );
                                self.orbit_cache = Some((key, computed.clone()));
                                computed
                            }
                        } else {
                            let tol = 10.0_f64.powf(self.tolerance_exp as f64);
                            let computed = compute_newton_orbit(
                                &self.parsed_expr,
                                z0,
                                (self.param_c_re as f64, self.param_c_im as f64),
                                (self.damping_re as f64, self.damping_im as f64),
                                self.max_iterations,
                                tol,
                            );
                            self.orbit_cache = Some((key, computed.clone()));
                            computed
                        };
                        Self::draw_orbit_path(
                            &overlay_painter,
                            &res.points,
                            &self.camera,
                            rect,
                            self.locked_orbit_z0.is_some(),
                        );
                        active_orbit = Some((z0, res));
                    }
                }

                if self.show_roots {
                    if let Some(roots) = &self.finite_roots {
                        let hover_pos = response.hover_pos().filter(|p| rect.contains(*p));
                        let mut hovered_root: Option<((f64, f64), egui::Pos2)> = None;
                        for &(rx, ry) in roots {
                            let pos = self.camera.complex_to_screen(rx, ry, rect);
                            if rect.expand(8.0).contains(pos) {
                                overlay_painter.circle_filled(
                                    pos,
                                    5.0,
                                    egui::Color32::from_rgba_unmultiplied(15, 18, 25, 220),
                                );
                                overlay_painter.circle_filled(pos, 3.0, egui::Color32::WHITE);
                                if let Some(hp) = hover_pos {
                                    if hp.distance(pos) <= 12.0 {
                                        hovered_root = Some(((rx, ry), pos));
                                    }
                                }
                            }
                        }
                        if let Some(((rx, ry), pos)) = hovered_root {
                            overlay_painter.circle_stroke(
                                pos,
                                8.0,
                                egui::Stroke::new(1.5, egui::Color32::WHITE),
                            );
                            let label = format!("Root: {}", self.camera.format_complex(rx, ry));
                            let galley = ui.fonts_mut(|f| {
                                f.layout_no_wrap(
                                    label,
                                    egui::FontId::monospace(11.5),
                                    egui::Color32::from_rgb(20, 24, 34),
                                )
                            });
                            let tip_pos = pos + egui::vec2(12.0, -24.0);
                            let tip_rect = egui::Rect::from_min_size(
                                tip_pos,
                                galley.size() + egui::vec2(12.0, 8.0),
                            );
                            overlay_painter.rect_filled(
                                tip_rect,
                                6.0,
                                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 230),
                            );
                            overlay_painter.galley(
                                tip_pos + egui::vec2(6.0, 4.0),
                                galley,
                                egui::Color32::from_rgb(20, 24, 34),
                            );
                        }
                    }
                }

                // Bottom-right render status badge
                let prec_label = match prec_code {
                    2 => "qf96",
                    1 => "df64",
                    _ => "f32",
                };
                let badge_text = format!(
                    "{target_w}x{target_h} | {} | {prec_label}",
                    if is_interacting {
                        "Interactive"
                    } else {
                        "Hi-Res"
                    }
                );
                ui.painter().text(
                    rect.right_bottom() - egui::vec2(14.0, 12.0),
                    egui::Align2::RIGHT_BOTTOM,
                    badge_text,
                    egui::FontId::monospace(11.0),
                    egui::Color32::from_rgba_unmultiplied(235, 240, 250, 200),
                );
            });

        // 2. Compact top toggle bar + recalibrate button
        egui::Area::new(ui.make_persistent_id("top_toggle_bar"))
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 10.0))
            .show(&ctx, |ui| {
                Self::hud_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.toggle_value(&mut self.show_function, "f(z) Function");
                        ui.toggle_value(&mut self.show_colors, "Colors & Glow");
                        ui.toggle_value(&mut self.show_convergence, "Convergence");
                        ui.toggle_value(&mut self.show_resolution, "Resolution");
                        ui.toggle_value(&mut self.show_orbit_inspector, "Orbit");
                        ui.separator();
                        if ui
                            .toggle_value(&mut self.domain_coloring, "Domain f(z)")
                            .changed()
                        {
                            self.mark_interaction();
                        }
                        if ui.button(" + ").on_hover_text("Zoom in").clicked() {
                            self.camera
                                .zoom_at(ctx.content_rect().center(), ctx.content_rect(), 0.6);
                            self.mark_interaction();
                        }
                        if ui.button(" - ").on_hover_text("Zoom out").clicked() {
                            self.camera
                                .zoom_at(ctx.content_rect().center(), ctx.content_rect(), 1.6);
                            self.mark_interaction();
                        }
                        if ui.button("Recalibrate (0, 0)").clicked() {
                            self.recalibrate_origin();
                        }
                        let share_label = if self.current_time_secs < self.share_copied_until_secs {
                            "Copied!"
                        } else {
                            "Share URL"
                        };
                        if ui
                            .button(share_label)
                            .on_hover_text("Copy shareable link with current function, zoom & colors")
                            .clicked()
                        {
                            self.copy_share_link(&ctx);
                        }
                    });
                });
            });

        // 3. Bottom-left live coordinate HUD
        egui::Area::new(ui.make_persistent_id("coord_hud"))
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -12.0))
            .interactable(false)
            .show(&ctx, |ui| {
                Self::hud_frame().show(ui, |ui| {
                    let cursor_str = match self.hovered_z {
                        Some((zx, zy)) => self.camera.format_complex(zx, zy),
                        None => "—".to_owned(),
                    };
                    let center_str = self
                        .camera
                        .format_complex(self.camera.center_x, self.camera.center_y);
                    ui.label(
                        egui::RichText::new(format!(
                            "Cursor: {cursor_str}   |   Center: {center_str}   |   Zoom: {:.2e}x",
                            self.camera.zoom_factor()
                        ))
                        .monospace()
                        .size(11.5)
                        .color(egui::Color32::from_rgb(20, 24, 34)),
                    );
                });
            });

        let window_frame = Self::translucent_frame();

        // 4. Separate floating translucent windows by function
        let mut show_function = self.show_function;
        egui::Window::new("Function f(z)")
            .open(&mut show_function)
            .default_pos([16.0, 58.0])
            .default_width(300.0)
            .resizable(false)
            .frame(window_frame)
            .show(&ctx, |ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.function_input)
                        .desired_width(f32::INFINITY)
                        .hint_text("e.g. z^3 - 1, sin(exp(z)) - 1"),
                );
                if resp.changed() {
                    self.apply_function_input();
                }
                if let Some(err) = &self.parse_error {
                    ui.colored_label(egui::Color32::from_rgb(190, 25, 25), err);
                } else {
                    ui.small("z, c, i, pi, e, + - * / ^, sin/cos/tan/asin/acos/atan, sinh/cosh/tanh/asinh/acosh/atanh, exp, ln, sqrt");
                }
                ui.add_space(4.0);
                let c_changed_re = ui
                    .add(
                        egui::Slider::new(&mut self.param_c_re, -2.0..=2.0)
                            .step_by(0.02)
                            .text("c.re"),
                    )
                    .changed();
                let c_changed_im = ui
                    .add(
                        egui::Slider::new(&mut self.param_c_im, -2.0..=2.0)
                            .step_by(0.02)
                            .text("c.im"),
                    )
                    .changed();
                if c_changed_re || c_changed_im {
                    if let Ok(expr) = parse_expr(&self.function_input) {
                        self.finite_roots =
                            find_finite_roots(&expr, (self.param_c_re as f64, self.param_c_im as f64));
                    }
                    self.mark_interaction();
                }
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for &(label, expr_str) in PRESETS {
                        if ui.small_button(label).clicked() {
                            self.function_input = expr_str.to_owned();
                            self.apply_function_input();
                        }
                    }
                });
            });
        self.show_function = show_function;

        let mut show_colors = self.show_colors;
        egui::Window::new("Shading & Coloring")
            .open(&mut show_colors)
            .default_pos([16.0, 240.0])
            .default_width(270.0)
            .resizable(false)
            .frame(window_frame)
            .show(&ctx, |ui| {
                egui::ComboBox::from_label("Palette")
                    .selected_text(PALETTE_NAMES[self.palette_id as usize])
                    .show_ui(ui, |ui| {
                        for (idx, name) in PALETTE_NAMES.iter().enumerate() {
                            ui.selectable_value(&mut self.palette_id, idx as u32, *name);
                        }
                    });

                if self.palette_id == 14 {
                    ui.horizontal(|ui| {
                        for c in &mut self.custom_colors {
                            ui.color_edit_button_rgb(c);
                        }
                        if ui.small_button("Random").clicked() {
                            self.randomize_custom_colors();
                        }
                    });
                }

                ui.add_space(4.0);
                ui.strong("Shading Layers");
                ui.small("Base is Smooth (set sliders to 0 for pure Smooth)");
                ui.add(
                    egui::Slider::new(&mut self.band_strength, 0.0..=1.0)
                        .step_by(0.05)
                        .text("Band Strength"),
                );
                ui.add(
                    egui::Slider::new(&mut self.basin_glow, 0.0..=1.0)
                        .step_by(0.05)
                        .text("Basin Glow"),
                );
                ui.add(
                    egui::Slider::new(&mut self.conv_order_mix, 0.0..=1.0)
                        .step_by(0.05)
                        .text("Conv. Order"),
                );
                ui.separator();

                ui.add(
                    egui::Slider::new(&mut self.glow, 0.0..=2.0)
                        .step_by(0.05)
                        .text("Glow"),
                );
                ui.add(
                    egui::Slider::new(&mut self.bloom, 0.0..=2.0)
                        .step_by(0.05)
                        .text("Bloom"),
                );
                ui.add(
                    egui::Slider::new(&mut self.hue_deg, -180.0..=180.0)
                        .step_by(2.0)
                        .text("Hue"),
                );
                ui.add(
                    egui::Slider::new(&mut self.vivid, 0.0..=2.0)
                        .step_by(0.05)
                        .text("Vivid"),
                );
                ui.add(
                    egui::Slider::new(&mut self.density, 0.1..=25.0)
                        .logarithmic(true)
                        .text("Density"),
                );
                ui.add(
                    egui::Slider::new(&mut self.offset, 0.0..=1.0)
                        .step_by(0.01)
                        .text("Offset"),
                );
                if ui.small_button("Reset Colors").clicked() {
                    self.band_strength = 0.0;
                    self.basin_glow = 0.0;
                    self.bloom = 0.45;
                    self.conv_order_mix = 0.0;
                    self.glow = 0.85;
                    self.hue_deg = 0.0;
                    self.vivid = 1.0;
                    self.density = 1.0;
                    self.offset = 0.0;
                }

                ui.add_space(4.0);
                if ui
                    .checkbox(&mut self.domain_coloring, "Domain Coloring f(z)")
                    .changed()
                {
                    self.mark_interaction();
                }
                ui.checkbox(&mut self.show_roots, "Highlight finite roots");
                ui.checkbox(&mut self.show_orbit, "Newton Orbit Path (Hover)");
                ui.checkbox(&mut self.show_grid, "Coordinate Axes & Grid");
                match &self.finite_roots {
                    Some(roots) => {
                        ui.small(format!("Detected {} distinct root(s)", roots.len()));
                    }
                    None => {
                        ui.small("Non-polynomial: root dots hidden");
                    }
                }
            });
        self.show_colors = show_colors;

        let mut show_convergence = self.show_convergence;
        egui::Window::new("Convergence")
            .open(&mut show_convergence)
            .default_pos([16.0, 400.0])
            .default_width(270.0)
            .resizable(false)
            .frame(window_frame)
            .show(&ctx, |ui| {
                if ui
                    .add(
                        egui::Slider::new(&mut self.max_iterations, 8..=512).text("Max iterations"),
                    )
                    .changed()
                {
                    self.mark_interaction();
                }
                if ui
                    .add(
                        egui::Slider::new(&mut self.tolerance_exp, -8.0..=-2.0)
                            .step_by(0.5)
                            .text("Log10 tol"),
                    )
                    .changed()
                {
                    self.mark_interaction();
                }
                if ui
                    .add(
                        egui::Slider::new(&mut self.damping_re, 0.1..=2.0)
                            .step_by(0.05)
                            .text("Damping Re"),
                    )
                    .changed()
                {
                    self.mark_interaction();
                }
                if ui
                    .add(
                        egui::Slider::new(&mut self.damping_im, -1.5..=1.5)
                            .step_by(0.05)
                            .text("Damping Im"),
                    )
                    .changed()
                {
                    self.mark_interaction();
                }
            });
        self.show_convergence = show_convergence;

        let mut show_resolution = self.show_resolution;
        egui::Window::new("Resolution & Precision")
            .open(&mut show_resolution)
            .default_pos([960.0, 58.0])
            .default_width(290.0)
            .resizable(false)
            .frame(window_frame)
            .show(&ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Interactive:");
                    for &(label, scale) in &[("0.25x", 0.25_f32), ("0.5x", 0.5), ("1.0x", 1.0)] {
                        ui.selectable_value(&mut self.interactive_scale, scale, label);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Idle Hi-Res:");
                    for &(label, scale) in &[("1.0x", 1.0_f32), ("1.5x", 1.5), ("2.0x", 2.0)] {
                        if ui
                            .selectable_value(&mut self.idle_scale, scale, label)
                            .changed()
                        {
                            self.mark_interaction();
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Precision:");
                    ui.selectable_value(&mut self.precision_mode, PrecisionMode::Auto, "Auto");
                    ui.selectable_value(&mut self.precision_mode, PrecisionMode::FastF32, "f32");
                    ui.selectable_value(&mut self.precision_mode, PrecisionMode::DeepDf64, "df64");
                    ui.selectable_value(&mut self.precision_mode, PrecisionMode::DeepQf96, "qf96");
                });
                ui.checkbox(&mut self.aa_enabled, "Smooth Edges (4x AA when idle)");
                ui.add_space(4.0);
                if ui.button("Recalibrate to (0, 0)").clicked() {
                    self.recalibrate_origin();
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Export 1080p PNG").clicked() {
                            self.run_export(1920, 1080);
                        }
                        if ui.button("Export 4K PNG").clicked() {
                            self.run_export(3840, 2160);
                        }
                    });
                    if let Some(status) = &self.export_status {
                        ui.small(status);
                    }
                }
            });
        self.show_resolution = show_resolution;

        let mut show_orbit_inspector = self.show_orbit_inspector;
        egui::Window::new("Orbit Inspector")
            .open(&mut show_orbit_inspector)
            .default_pos([960.0, 260.0])
            .default_width(300.0)
            .resizable(false)
            .frame(window_frame)
            .show(&ctx, |ui| {
                ui.small("Right-click canvas or press L to lock/unlock an orbit.");
                ui.add_space(4.0);
                if let Some((z0, res)) = &active_orbit {
                    let status = if self.locked_orbit_z0.is_some() {
                        "Locked"
                    } else {
                        "Hovering"
                    };
                    let conv = if res.converged {
                        "Converged"
                    } else {
                        "Did not converge"
                    };
                    ui.horizontal(|ui| {
                        ui.strong(format!("{status} | {conv} ({} steps)", res.steps.len()));
                        if self.locked_orbit_z0.is_some() && ui.small_button("Unlock").clicked() {
                            self.locked_orbit_z0 = None;
                        }
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "z0 = {}",
                            self.camera.format_complex(z0.0, z0.1)
                        ))
                        .monospace()
                        .size(11.0),
                    );
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .max_height(200.0)
                        .show(ui, |ui| {
                            for step in &res.steps {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{:>2}: {}  (|dz| {:.2e})",
                                        step.iter + 1,
                                        self.camera.format_complex(step.z.0, step.z.1),
                                        step.step_mag
                                    ))
                                    .monospace()
                                    .size(10.5),
                                );
                            }
                        });
                } else {
                    ui.label("Enable Newton Orbit Path or right-click the canvas to inspect.");
                }
            });
        self.show_orbit_inspector = show_orbit_inspector;
    }
}
