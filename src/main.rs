mod app;
mod camera;
#[cfg(not(target_arch = "wasm32"))]
mod export;
mod expr;
mod orbit;
mod renderer;
mod roots;
mod shader_gen;
mod share;

use app::NewtonFractalApp;
#[cfg(not(target_arch = "wasm32"))]
use eframe::egui;

#[cfg(not(target_arch = "wasm32"))]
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

#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast as _;

    let web_options = eframe::WebOptions::default();
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .expect("no window")
            .document()
            .expect("no document");
        let canvas = document
            .get_element_by_id("fractal_canvas")
            .expect("missing #fractal_canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("not a canvas");

        let _ = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(NewtonFractalApp::new(cc)))),
            )
            .await;
    });
}
