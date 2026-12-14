use crate::camera::Camera2D;
use crate::expr::parse_expr;
use crate::renderer::{
    FractalPaintCallback, FractalRenderResources, FractalUniforms, LightingUniforms,
};
use crate::roots::find_finite_roots;
use crate::shader_gen::generate_wgsl;
use eframe::egui;
use eframe::egui_wgpu;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const PRESETS: &[(&str, &str)] = &[
    ("z³ - 1", "z^3 - 1"),
    ("z⁵ - 1", "z^5 - 1"),
    ("z³ - 2z + 2", "z^3 - 2*z + 2"),
    ("sin(z)", "sin(z)"),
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
];

const SHADING_NAMES: &[&str] = &[
    "Smooth",
    "Classic Bands",
    "Basin Glow",
    "Convergence Order (Quad vs Lin)",
    "3D Frax Relief",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrecisionMode {
    Auto,
    FastF32,
    DeepDf64,
}

pub struct NewtonFractalApp {
    function_input: String,
    parse_error: Option<String>,
    wgsl_source: Arc<String>,
    shader_version: u64,
    finite_roots: Option<Vec<(f64, f64)>>,
    show_roots: bool,

    camera: Camera2D,

    // Fractal parameters
    max_iterations: u32,
    tolerance_exp: f32,
    damping: f32,
    palette_id: u32,
    shading_mode: u32,
    glow: f32,
    height_scale: f32,
    gloss: f32,
    shininess: f32,
    light_azimuth_deg: f32,
    light_elevation_deg: f32,
    surface_tex: f32,
    complex_tex: f32,
    precision_mode: PrecisionMode,

    // Dynamic resolution
    interactive_scale: f32,
    idle_scale: f32,
    last_interaction: Instant,
    hovered_z: Option<(f64, f64)>,
    has_more_tiles: Arc<AtomicBool>,

    // Floating panel visibility
    show_function: bool,
    show_colors: bool,
    show_convergence: bool,
    show_resolution: bool,
}

impl NewtonFractalApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::light());

        if let Some(wgpu_state) = &cc.wgpu_render_state {
            let resources =
                FractalRenderResources::new(&wgpu_state.device, wgpu_state.target_format);
            wgpu_state
                .renderer
                .write()
                .callback_resources
                .insert(resources);
        }

        let default_fn = "z^3 - 1";
        let expr = parse_expr(default_fn).expect("default function must parse");
        let wgsl = generate_wgsl(&expr);
        let finite_roots = find_finite_roots(&expr);

        Self {
            function_input: default_fn.to_owned(),
            parse_error: None,
            wgsl_source: Arc::new(wgsl),
            shader_version: 1,
            finite_roots,
            show_roots: true,
            camera: Camera2D::default(),
            max_iterations: 64,
            tolerance_exp: -5.0,
            damping: 1.0,
            palette_id: 0,
            shading_mode: 4,
            glow: 0.65,
            height_scale: 1.25,
            gloss: 0.95,
            shininess: 48.0,
            light_azimuth_deg: 45.0,
            light_elevation_deg: 45.0,
            surface_tex: 0.25,
            complex_tex: 0.30,
            precision_mode: PrecisionMode::Auto,
            interactive_scale: 0.5,
            idle_scale: 1.5,
            last_interaction: Instant::now() - Duration::from_secs(1),
            hovered_z: None,
            has_more_tiles: Arc::new(AtomicBool::new(false)),
            show_function: true,
            show_colors: false,
            show_convergence: false,
            show_resolution: false,
        }
    }

    fn apply_function_input(&mut self) {
        match parse_expr(&self.function_input) {
            Ok(expr) => {
                self.parse_error = None;
                self.wgsl_source = Arc::new(generate_wgsl(&expr));
                self.shader_version = self.shader_version.wrapping_add(1);
                self.finite_roots = find_finite_roots(&expr);
                self.mark_interaction();
            }
            Err(err) => {
                self.parse_error = Some(err.to_string());
            }
        }
    }

    fn mark_interaction(&mut self) {
        self.last_interaction = Instant::now();
    }

    fn recalibrate_origin(&mut self) {
        self.camera.reset_to_origin();
        self.mark_interaction();
    }

    fn split_f64(val: f64) -> (f32, f32) {
        let hi = val as f32;
        let lo = (val - f64::from(hi)) as f32;
        (hi, lo)
    }

    fn use_df64(&self) -> bool {
        match self.precision_mode {
            PrecisionMode::Auto => self.camera.zoom_factor() >= 5_000.0,
            PrecisionMode::FastF32 => false,
            PrecisionMode::DeepDf64 => true,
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
}

impl eframe::App for NewtonFractalApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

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

                let is_interacting = self.last_interaction.elapsed() < Duration::from_millis(160);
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

                let (cx_hi, cx_lo) = Self::split_f64(self.camera.center_x);
                let (cy_hi, cy_lo) = Self::split_f64(self.camera.center_y);
                let (hh_hi, hh_lo) = Self::split_f64(self.camera.half_height);
                let aspect = rect.width() / rect.height().max(1.0);
                let use_df64 = self.use_df64();

                let uniforms = FractalUniforms {
                    center: [cx_hi, cx_lo, cy_hi, cy_lo],
                    view: [hh_hi, hh_lo, aspect, self.damping],
                    params_u: [
                        self.max_iterations,
                        0,
                        u32::from(self.shading_mode == 1),
                        u32::from(use_df64),
                    ],
                    params_f: [
                        10.0_f32.powf(self.tolerance_exp),
                        target_w as f32,
                        target_h as f32,
                        0.0,
                    ],
                };

                let lighting_uniforms = LightingUniforms {
                    mode: [self.palette_id, self.shading_mode, 0, 0],
                    surface: [self.glow, self.height_scale, self.gloss, self.shininess],
                    lighting: [
                        self.light_azimuth_deg.to_radians(),
                        self.light_elevation_deg.to_radians(),
                        self.surface_tex,
                        self.complex_tex,
                    ],
                };

                let (tile_grid, tiles_per_frame) = if is_interacting {
                    (1, 1)
                } else if use_df64 || self.max_iterations > 128 {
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

                if self.show_roots {
                    if let Some(roots) = &self.finite_roots {
                        let root_painter = ui.painter().with_clip_rect(rect);
                        for &(rx, ry) in roots {
                            let pos = self.camera.complex_to_screen(rx, ry, rect);
                            if rect.expand(8.0).contains(pos) {
                                root_painter.circle_filled(
                                    pos,
                                    5.0,
                                    egui::Color32::from_rgba_unmultiplied(15, 18, 25, 220),
                                );
                                root_painter.circle_filled(pos, 3.0, egui::Color32::WHITE);
                            }
                        }
                    }
                }

                // Bottom-right render status badge
                let badge_text = format!(
                    "{target_w}x{target_h} | {} | {}",
                    if is_interacting {
                        "Interactive"
                    } else {
                        "Hi-Res"
                    },
                    if use_df64 { "df64" } else { "f32" }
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
                        ui.separator();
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
                    ui.small("z, i, pi, e, + - * / ^, sin, cos, tan, sinh, cosh, exp, ln, sqrt");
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
                            if ui
                                .selectable_value(&mut self.palette_id, idx as u32, *name)
                                .changed()
                            {
                                self.mark_interaction();
                            }
                        }
                    });

                egui::ComboBox::from_label("Shading")
                    .selected_text(SHADING_NAMES[self.shading_mode as usize])
                    .show_ui(ui, |ui| {
                        for (idx, name) in SHADING_NAMES.iter().enumerate() {
                            if ui
                                .selectable_value(&mut self.shading_mode, idx as u32, *name)
                                .changed()
                            {
                                self.mark_interaction();
                            }
                        }
                    });

                if ui
                    .add(
                        egui::Slider::new(&mut self.glow, 0.0..=2.0)
                            .step_by(0.05)
                            .text("Glow"),
                    )
                    .changed()
                {
                    self.mark_interaction();
                }

                if self.shading_mode == 4 {
                    ui.separator();
                    ui.strong("3D Lighting & Textures");
                    ui.add(
                        egui::Slider::new(&mut self.height_scale, -3.0..=3.0)
                            .step_by(0.05)
                            .text("3D Height"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.gloss, 0.0..=2.0)
                            .step_by(0.05)
                            .text("Gloss"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.shininess, 8.0..=128.0)
                            .step_by(2.0)
                            .text("Shininess"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.light_azimuth_deg, 0.0..=360.0)
                            .step_by(5.0)
                            .text("Light Angle"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.light_elevation_deg, 5.0..=85.0)
                            .step_by(2.0)
                            .text("Light Elev"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.surface_tex, 0.0..=1.0)
                            .step_by(0.05)
                            .text("Surface Tex"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.complex_tex, 0.0..=1.0)
                            .step_by(0.05)
                            .text("Complex Tex"),
                    );
                }

                ui.add_space(4.0);
                ui.checkbox(&mut self.show_roots, "Highlight finite roots");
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
                        egui::Slider::new(&mut self.damping, 0.1..=2.0)
                            .step_by(0.05)
                            .text("Damping (a)"),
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
                });
                ui.add_space(4.0);
                if ui.button("Recalibrate to (0, 0)").clicked() {
                    self.recalibrate_origin();
                }
            });
        self.show_resolution = show_resolution;
    }
}
