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

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LightingUniforms {
    /// (palette_id, shading_mode, _pad0, _pad1)
    pub mode: [u32; 4],
    /// (glow, height_scale, gloss, shininess)
    pub surface: [f32; 4],
    /// (light_azimuth_rad, light_elevation_rad, surface_tex, complex_tex)
    pub lighting: [f32; 4],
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
    lighting_buffer: wgpu::Buffer,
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

const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

const BLIT_WGSL: &str = r#"
struct LightingUniforms {
    mode: vec4<u32>,
    surface: vec4<f32>,
    lighting: vec4<f32>,
};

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
@group(0) @binding(2)
var<uniform> lu: LightingUniforms;

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
    return v * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

fn cosine_palette(t: f32, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return a + b * cos(6.2831853 * (c * t + d));
}

fn base_palette_color(root_t: f32, palette_id: u32) -> vec3<f32> {
    if (palette_id == 0u) {
        return hsv_to_rgb(root_t, 0.85, 1.0);
    } else if (palette_id == 1u) {
        return cosine_palette(
            root_t,
            vec3<f32>(0.45, 0.58, 0.70),
            vec3<f32>(0.42, 0.38, 0.30),
            vec3<f32>(1.0, 1.0, 1.0),
            vec3<f32>(0.15, 0.35, 0.55)
        );
    } else if (palette_id == 2u) {
        return cosine_palette(
            root_t,
            vec3<f32>(0.52, 0.44, 0.62),
            vec3<f32>(0.50, 0.48, 0.42),
            vec3<f32>(1.0, 1.0, 1.0),
            vec3<f32>(0.80, 0.10, 0.45)
        );
    } else if (palette_id == 3u) {
        return cosine_palette(
            root_t,
            vec3<f32>(0.62, 0.40, 0.25),
            vec3<f32>(0.42, 0.40, 0.28),
            vec3<f32>(1.0, 1.0, 1.0),
            vec3<f32>(0.00, 0.12, 0.32)
        );
    } else if (palette_id == 4u) {
        return hsv_to_rgb(root_t, 0.48, 1.0);
    }
    let shade = 0.30 + 0.70 * root_t;
    return vec3<f32>(shade, shade, shade);
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + 45.32);
    return fract(d * (q.x + q.y));
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v = v + amp * value_noise(q);
        q = q * 2.03 + vec2<f32>(17.1, 31.7);
        amp = amp * 0.5;
    }
    return v;
}

fn eval_height(uv: vec2<f32>, height_scale: f32, surface_tex: f32, complex_tex: f32) -> f32 {
    let data = textureSample(tex, samp, uv);
    let iter_norm = data.y;
    let orbit_phase = data.w;

    var base_h = 0.0;
    if (iter_norm >= 0.0) {
        if (height_scale >= 0.0) {
            base_h = 1.0 - exp(-2.8 * iter_norm);
        } else {
            base_h = exp(-2.8 * iter_norm);
        }
    }

    let surf = (fbm(uv * 22.0) - 0.5) * 0.22 * surface_tex;
    let comp = sin(orbit_phase * 25.1327 + max(iter_norm, 0.0) * 14.0) * 0.08 * complex_tex;
    return base_h + surf + comp;
}

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    let palette_id = lu.mode.x;
    let shading_mode = lu.mode.y;
    let glow = lu.surface.x;
    let height_scale = lu.surface.y;
    let gloss = lu.surface.z;
    let shininess = lu.surface.w;
    let azimuth = lu.lighting.x;
    let elevation = lu.lighting.y;
    let surface_tex = lu.lighting.z;
    let complex_tex = lu.lighting.w;

    let data = textureSample(tex, samp, in.uv);
    let root_t = data.x;
    let iter_norm = data.y;
    let conv_order = data.z;
    let orbit_phase = data.w;

    if (iter_norm < 0.0) {
        return vec4<f32>(0.04, 0.04, 0.06, 1.0);
    }

    let base = base_palette_color(root_t, palette_id);
    var color = base;

    if (shading_mode == 0u) {
        // Smooth exponential shading + luminous filament glow
        let brightness = exp(-1.55 * iter_norm);
        let filament = pow(clamp(iter_norm * 2.2, 0.0, 1.0), 1.4) * exp(-2.2 * iter_norm);
        color = base * (0.20 + 0.85 * brightness) + (base * 0.85 + vec3<f32>(0.25)) * filament * glow * 1.4;
    } else if (shading_mode == 1u) {
        // Discrete bands
        let brightness = 1.0 - 0.78 * iter_norm;
        color = base * clamp(brightness, 0.15, 1.0) + base * glow * 0.22 * (1.0 - iter_norm);
    } else if (shading_mode == 2u) {
        // Basin glow
        let halo = clamp(pow(iter_norm, 0.58) * 1.45, 0.0, 1.0);
        let tinted_white = mix(base, vec3<f32>(1.0, 0.99, 0.96), 0.55);
        color = mix(base * 0.88, tinted_white * (1.0 + 0.65 * glow), halo * (0.65 + 0.35 * clamp(glow, 0.0, 1.0)));
    } else if (shading_mode == 3u) {
        // Convergence order: linear (orange-red) vs quadratic (cyan-blue)
        let t_quad = clamp(conv_order - 1.0, 0.0, 1.0);
        let linear_col = vec3<f32>(1.0, 0.32, 0.15);
        let quad_col = vec3<f32>(0.15, 0.78, 1.0);
        let order_col = mix(linear_col, quad_col, t_quad);
        let brightness = exp(-1.25 * iter_norm);
        color = mix(order_col, base, 0.22) * (0.28 + 0.72 * brightness);
    } else {
        // 3D Frax-style Relief, Glossy Lighting & Complex Texturing
        let dims = vec2<f32>(textureDimensions(tex, 0));
        let texel = 1.0 / max(dims, vec2<f32>(1.0, 1.0));

        let h_l = eval_height(in.uv - vec2<f32>(texel.x, 0.0), height_scale, surface_tex, complex_tex);
        let h_r = eval_height(in.uv + vec2<f32>(texel.x, 0.0), height_scale, surface_tex, complex_tex);
        let h_u = eval_height(in.uv - vec2<f32>(0.0, texel.y), height_scale, surface_tex, complex_tex);
        let h_d = eval_height(in.uv + vec2<f32>(0.0, texel.y), height_scale, surface_tex, complex_tex);

        let relief = abs(height_scale) * 16.0;
        let dx = (h_r - h_l) * relief;
        let dy = (h_d - h_u) * relief;
        let n = normalize(vec3<f32>(-dx, -dy, 1.0));

        let cos_el = cos(elevation);
        let l1 = normalize(vec3<f32>(cos(azimuth) * cos_el, sin(azimuth) * cos_el, sin(elevation)));
        let v = vec3<f32>(0.0, 0.0, 1.0);
        let h1 = normalize(l1 + v);

        let l2 = normalize(vec3<f32>(-l1.x, -l1.y, 0.45));
        let h2 = normalize(l2 + v);

        let diff1 = max(dot(n, l1), 0.0);
        let diff2 = max(dot(n, l2), 0.0) * 0.24;
        let spec1 = pow(max(dot(n, h1), 0.0), shininess) * gloss;
        let spec2 = pow(max(dot(n, h2), 0.0), shininess * 0.6) * gloss * 0.35;

        let tex_tint = 1.0 + (fbm(in.uv * 22.0) - 0.5) * 0.25 * surface_tex
            + sin(orbit_phase * 25.1327 + iter_norm * 14.0) * 0.14 * complex_tex;
        let ao = 1.0 - 0.32 * clamp(iter_norm, 0.0, 1.0);

        let lit_base = base * tex_tint * (0.18 * ao + 0.88 * diff1 + diff2);
        let spec_col1 = vec3<f32>(1.0, 0.98, 0.95) * spec1;
        let spec_col2 = mix(base, vec3<f32>(0.72, 0.86, 1.0), 0.5) * spec2;
        color = lit_base + spec_col1 + spec_col2;
    }

    let boosted = color * (1.0 + 0.32 * glow);
    let mapped = boosted / (vec3<f32>(1.0) + 0.22 * boosted);
    return vec4<f32>(mapped, 1.0);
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

        let lighting_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting_uniform_buffer"),
            size: std::mem::size_of::<LightingUniforms>() as u64,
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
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
            lighting_buffer,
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
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.lighting_buffer.as_entire_binding(),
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
    pub lighting_uniforms: LightingUniforms,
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

        queue.write_buffer(
            &res.lighting_buffer,
            0,
            bytemuck::bytes_of(&self.lighting_uniforms),
        );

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
    fn uniforms_match_wgsl_layout() {
        assert_eq!(std::mem::size_of::<FractalUniforms>(), 64);
        assert_eq!(std::mem::size_of::<LightingUniforms>(), 48);
    }
}
