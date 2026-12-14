mod app;
mod camera;
mod export;
mod expr;
mod orbit;
mod renderer;
mod roots;
mod shader_gen;

use app::NewtonFractalApp;
use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("Newton Fractal Explorer"),
        ..Default::default()
    };

    eframe::run_native(
        "Newton Fractal Explorer",
        options,
        Box::new(|cc| Ok(Box::new(NewtonFractalApp::new(cc)))),
    )
}
