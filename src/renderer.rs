use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, wgpu};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FractalUniforms {
    /// (center_x.hi, center_x.lo, center_y.hi, center_y.lo)
    pub center: [f32; 4],
    /// (half_h.hi, half_h.lo, aspect, damping)
    pub view: [f32; 4],
    /// (max_iter, palette_id, shading_mode, precision_mode)
    pub params_u: [u32; 4],
    /// (tolerance, width, height, glow)
    pub params_f: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RenderKey {
    uniforms: FractalUniforms,
    target_size: [u32; 2],
    shader_version: u64,
    tile_grid: u32,
}

pub struct FractalRenderResources {
    uniform_buffer: wgpu::Buffer,
    fractal_bind_group_layout: wgpu::BindGroupLayout,
    fractal_bind_group: wgpu::BindGroup,
    fractal_pipeline: Option<wgpu::RenderPipeline>,

    work_size: [u32; 2],
    work_texture: Option<wgpu::Texture>,
    work_view: Option<wgpu::TextureView>,
    display_size: [u32; 2],
    display_texture: Option<wgpu::Texture>,

    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_bind_group: Option<wgpu::BindGroup>,
    blit_sampler: wgpu::Sampler,

    last_shader_version: u64,
    last_render_key: Option<RenderKey>,
    next_tile: u32,
}

const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const BLIT_WGSL: &str = r#"
struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) idx: u32) -> BlitOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = positions[idx];
    var out: BlitOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@group(0) @binding(0)
var tex: texture_2d<f32>;
@group(0) @binding(1)
var samp: sampler;

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv);
}
"#;

impl FractalRenderResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fractal_uniform_buffer"),
            size: std::mem::size_of::<FractalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let fractal_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("fractal_bind_group_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let fractal_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fractal_bind_group"),
            layout: &fractal_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fractal_blit_shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("blit_bind_group_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit_pipeline_layout"),
            bind_group_layouts: &[Some(&blit_bind_group_layout)],
            immediate_size: 0,
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_pipeline"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fractal_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        Self {
            uniform_buffer,
            fractal_bind_group_layout,
            fractal_bind_group,
            fractal_pipeline: None,
            work_size: [0, 0],
            work_texture: None,
            work_view: None,
            display_size: [0, 0],
            display_texture: None,
            blit_pipeline,
            blit_bind_group_layout,
            blit_bind_group: None,
            blit_sampler,
            last_shader_version: 0,
            last_render_key: None,
            next_tile: 0,
        }
    }

    fn ensure_fractal_pipeline(
        &mut self,
        device: &wgpu::Device,
        wgsl_source: &str,
        shader_version: u64,
    ) {
        if self.fractal_pipeline.is_some() && self.last_shader_version == shader_version {
            return;
        }

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("newton_fractal_shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fractal_pipeline_layout"),
            bind_group_layouts: &[Some(&self.fractal_bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fractal_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OFFSCREEN_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        self.fractal_pipeline = Some(pipeline);
        self.last_shader_version = shader_version;
        self.last_render_key = None;
        self.next_tile = 0;
    }

    fn ensure_work_texture(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if self.work_texture.is_some() && self.work_size == [w, h] {
            return;
        }

        let work_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fractal_work_texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OFFSCREEN_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let work_view = work_texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.work_size = [w, h];
        self.work_texture = Some(work_texture);
        self.work_view = Some(work_view);
        self.last_render_key = None;
        self.next_tile = 0;
    }

    fn ensure_display_texture(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if self.display_texture.is_some() && self.display_size == [w, h] {
            return;
        }

        let display_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fractal_display_texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OFFSCREEN_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let display_view = display_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit_bind_group"),
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&display_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });

        self.display_size = [w, h];
        self.display_texture = Some(display_texture);
        self.blit_bind_group = Some(blit_bind_group);
    }
}

pub struct FractalPaintCallback {
    pub uniforms: FractalUniforms,
    pub target_size: [u32; 2],
    pub shader_version: u64,
    pub wgsl_source: Arc<String>,
    pub tile_grid: u32,
    pub tiles_per_frame: u32,
    pub has_more_tiles: Arc<AtomicBool>,
}

impl egui_wgpu::CallbackTrait for FractalPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<FractalRenderResources>() else {
            return Vec::new();
        };

        res.ensure_fractal_pipeline(device, &self.wgsl_source, self.shader_version);
        res.ensure_work_texture(device, self.target_size);

        let grid = self.tile_grid.max(1);
        let total_tiles = grid * grid;

        let key = RenderKey {
            uniforms: self.uniforms,
            target_size: res.work_size,
            shader_version: self.shader_version,
            tile_grid: grid,
        };

        if res.last_render_key != Some(key) {
            res.last_render_key = Some(key);
            res.next_tile = 0;
            queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
        }

        if res.next_tile >= total_tiles {
            self.has_more_tiles.store(false, Ordering::Relaxed);
            return Vec::new();
        }

        if let (Some(pipeline), Some(view)) = (&res.fractal_pipeline, &res.work_view) {
            {
                let mut pass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("newton_fractal_offscreen_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &res.fractal_bind_group, &[]);

                let [tex_w, tex_h] = res.work_size;
                let end_tile = (res.next_tile + self.tiles_per_frame.max(1)).min(total_tiles);
                for tile_idx in res.next_tile..end_tile {
                    let tx = tile_idx % grid;
                    let ty = tile_idx / grid;
                    let x0 = (tx * tex_w) / grid;
                    let x1 = ((tx + 1) * tex_w) / grid;
                    let y0 = (ty * tex_h) / grid;
                    let y1 = ((ty + 1) * tex_h) / grid;
                    let w = x1.saturating_sub(x0);
                    let h = y1.saturating_sub(y0);
                    if w > 0 && h > 0 {
                        pass.set_scissor_rect(x0, y0, w, h);
                        pass.draw(0..3, 0..1);
                    }
                }
                res.next_tile = end_tile;
            }

            if res.next_tile >= total_tiles {
                res.ensure_display_texture(device, res.work_size);
                if let (Some(src), Some(dst)) = (&res.work_texture, &res.display_texture) {
                    egui_encoder.copy_texture_to_texture(
                        src.as_image_copy(),
                        dst.as_image_copy(),
                        wgpu::Extent3d {
                            width: res.work_size[0],
                            height: res.work_size[1],
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }

        self.has_more_tiles
            .store(res.next_tile < total_tiles, Ordering::Relaxed);
        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<FractalRenderResources>() else {
            return;
        };
        let Some(bind_group) = &res.blit_bind_group else {
            return;
        };

        render_pass.set_pipeline(&res.blit_pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_match_wgsl_64_byte_layout() {
        assert_eq!(std::mem::size_of::<FractalUniforms>(), 64);
    }
}
