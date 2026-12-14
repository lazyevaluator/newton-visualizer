use eframe::egui;

struct NewtonFractalApp {
    function_input: String,
    max_iterations: u32,
}

impl Default for NewtonFractalApp {
    fn default() -> Self {
        Self {
            function_input: "z^3 - 1".to_owned(),
            max_iterations: 64,
        }
    }
}

impl eframe::App for NewtonFractalApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::left("controls")
            .default_size(260.0)
            .show(ui, |ui| {
                ui.heading("Newton Fractal Explorer");
                ui.separator();

                ui.label("Complex function f(z):");
                ui.text_edit_singleline(&mut self.function_input);

                ui.add_space(8.0);
                ui.add(
                    egui::Slider::new(&mut self.max_iterations, 8..=256).text("Max iterations"),
                );
            });

        egui::CentralPanel::default().show(ui, |ui| {
            ui.centered_and_justified(|ui| {
                ui.label("wgpu fractal canvas will render here");
            });
        });
    }
}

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
        Box::new(|_cc| Ok(Box::new(NewtonFractalApp::default()))),
    )
}
