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
    /// (c_re, c_im, damp_im, _pad)
    pub extra_c: [f32; 4],
    /// 3rd limbs for qf96: (center_x.l2, center_y.l2, half_h.l2, _pad)
    pub qf_lo: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct LightingUniforms {
    /// (palette_id, aa_enabled, domain_coloring, _pad1)
    pub mode: [u32; 4],
    /// (glow, hue_shift, vivid, density)
    pub color_params: [f32; 4],
    /// (offset, band_strength, basin_glow, conv_order_mix)
    pub extra: [f32; 4],
    /// 4 custom RGB stops (w unused) for palette_id == 14
    pub custom_colors: [[f32; 4]; 4],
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

pub(crate) const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub(crate) const BLIT_WGSL: &str = r#"
struct LightingUniforms {
    mode: vec4<u32>,
    color_params: vec4<f32>,
    extra: vec4<f32>,
    custom0: vec4<f32>,
    custom1: vec4<f32>,
    custom2: vec4<f32>,
    custom3: vec4<f32>,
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

fn shift_hue(col: vec3<f32>, angle: f32) -> vec3<f32> {
    let k = vec3<f32>(0.57735027);
    let cos_a = cos(angle);
    return col * cos_a + cross(k, col) * sin(angle) + k * dot(k, col) * (1.0 - cos_a);
}

fn grad4(t: f32, c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32>) -> vec3<f32> {
    let x = fract(t) * 4.0;
    let f = smoothstep(0.0, 1.0, fract(x));
    if (x < 1.0) {
        return mix(c0, c1, f);
    } else if (x < 2.0) {
        return mix(c1, c2, f);
    } else if (x < 3.0) {
        return mix(c2, c3, f);
    }
    return mix(c3, c0, f);
}

fn base_palette_color(t: f32, palette_id: u32) -> vec3<f32> {
    if (palette_id == 0u) {
        // Classic HSV
        return hsv_to_rgb(t, 0.85, 1.0);
    } else if (palette_id == 1u) {
        // Ocean (navy -> cobalt -> teal -> seafoam)
        return grad4(
            t,
            vec3<f32>(0.05, 0.16, 0.45),
            vec3<f32>(0.08, 0.44, 0.80),
            vec3<f32>(0.06, 0.76, 0.74),
            vec3<f32>(0.62, 0.95, 0.88)
        );
    } else if (palette_id == 2u) {
        // Cyberpunk (violet -> hot magenta -> electric cyan -> neon indigo)
        return grad4(
            t,
            vec3<f32>(0.22, 0.05, 0.48),
            vec3<f32>(0.95, 0.10, 0.58),
            vec3<f32>(0.05, 0.90, 0.98),
            vec3<f32>(0.38, 0.20, 0.95)
        );
    } else if (palette_id == 3u) {
        // Solar Fire (ember -> crimson -> blazing orange -> solar gold)
        return grad4(
            t,
            vec3<f32>(0.26, 0.05, 0.03),
            vec3<f32>(0.85, 0.14, 0.05),
            vec3<f32>(1.00, 0.52, 0.05),
            vec3<f32>(1.00, 0.92, 0.45)
        );
    } else if (palette_id == 4u) {
        // Pastel
        return hsv_to_rgb(t, 0.48, 1.0);
    } else if (palette_id == 5u) {
        // Monochrome
        let shade = 0.30 + 0.70 * t;
        return vec3<f32>(shade, shade, shade);
    } else if (palette_id == 6u) {
        // Aurora (cosine loop)
        return cosine_palette(t, vec3<f32>(0.35, 0.62, 0.55), vec3<f32>(0.35, 0.35, 0.42), vec3<f32>(1.0), vec3<f32>(0.45, 0.15, 0.65));
    } else if (palette_id == 7u) {
        // Inferno (obsidian purple -> ruby -> tangerine -> pale yellow)
        return grad4(
            t,
            vec3<f32>(0.14, 0.04, 0.24),
            vec3<f32>(0.70, 0.08, 0.30),
            vec3<f32>(0.96, 0.42, 0.08),
            vec3<f32>(0.99, 0.95, 0.58)
        );
    } else if (palette_id == 8u) {
        // Twilight (cosine loop)
        return cosine_palette(t, vec3<f32>(0.48, 0.40, 0.60), vec3<f32>(0.40, 0.32, 0.35), vec3<f32>(1.0), vec3<f32>(0.72, 0.52, 0.22));
    } else if (palette_id == 9u) {
        // Emerald (forest -> jade -> mint -> pale gold)
        return grad4(
            t,
            vec3<f32>(0.05, 0.24, 0.13),
            vec3<f32>(0.06, 0.58, 0.32),
            vec3<f32>(0.35, 0.90, 0.58),
            vec3<f32>(0.88, 0.94, 0.55)
        );
    } else if (palette_id == 10u) {
        // Synthwave (plum -> neon pink -> sunset coral -> electric blue)
        return grad4(
            t,
            vec3<f32>(0.18, 0.05, 0.32),
            vec3<f32>(0.98, 0.18, 0.62),
            vec3<f32>(0.98, 0.52, 0.24),
            vec3<f32>(0.20, 0.58, 0.98)
        );
    } else if (palette_id == 11u) {
        // Copper & Ice (bronze -> copper -> slate -> ice blue)
        return grad4(
            t,
            vec3<f32>(0.30, 0.15, 0.09),
            vec3<f32>(0.82, 0.45, 0.24),
            vec3<f32>(0.48, 0.62, 0.72),
            vec3<f32>(0.76, 0.92, 1.00)
        );
    } else if (palette_id == 12u) {
        // Rainbow Silk (cosine loop)
        return cosine_palette(t, vec3<f32>(0.55, 0.55, 0.55), vec3<f32>(0.45, 0.45, 0.45), vec3<f32>(1.0), vec3<f32>(0.00, 0.33, 0.67));
    } else if (palette_id == 13u) {
        // Midnight Gold (midnight blue -> royal blue -> warm amber -> champagne)
        return grad4(
            t,
            vec3<f32>(0.07, 0.11, 0.30),
            vec3<f32>(0.14, 0.30, 0.72),
            vec3<f32>(0.88, 0.65, 0.22),
            vec3<f32>(0.98, 0.90, 0.62)
        );
    }
    // Custom 4-stop palette
    return grad4(t, lu.custom0.xyz, lu.custom1.xyz, lu.custom2.xyz, lu.custom3.xyz);
}

fn shade_data(data: vec4<f32>) -> vec3<f32> {
    let palette_id = lu.mode.x;
    let glow = lu.color_params.x;
    let hue_shift = lu.color_params.y;
    let vivid = lu.color_params.z;
    let density = lu.color_params.w;
    let offset = lu.extra.x;
    let band_strength = lu.extra.y;
    let basin_glow = lu.extra.z;
    let conv_order_mix = lu.extra.w;

    let root_t = data.x;
    let iter_norm = data.y;
    let conv_order = data.z;

    if (lu.mode.z == 1u) {
        // Domain Coloring f(z): data = (phase_t, log2|f(z)|, mag_shade, 2.0)
        let color_t = fract(root_t + offset);
        var base = base_palette_color(color_t, palette_id);
        if (abs(hue_shift) > 1e-4) {
            base = clamp(shift_hue(base, hue_shift), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        let ring = 1.0 - (0.35 + 0.55 * band_strength) * (1.0 - fract(iter_norm * density));
        let mag_shade = 0.22 + 0.78 * conv_order;
        var color = base * ring * mag_shade;
        let luma = dot(color, vec3<f32>(0.299, 0.587, 0.114));
        color = max(mix(vec3<f32>(luma), color, vivid), vec3<f32>(0.0));
        let boosted = color * (1.0 + 0.25 * glow);
        return boosted / (vec3<f32>(1.0) + 0.20 * boosted);
    }

    if (iter_norm < 0.0) {
        return vec3<f32>(0.04, 0.04, 0.06);
    }

    let d_iter = iter_norm * density;
    let color_t = fract(root_t + offset + 0.18 * max(density - 1.0, 0.0) * iter_norm);
    var base = base_palette_color(color_t, palette_id);
    if (abs(hue_shift) > 1e-4) {
        base = clamp(shift_hue(base, hue_shift), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Layer 1: Convergence order overlay (linear orange-red vs quadratic cyan-blue)
    if (conv_order_mix > 1e-4) {
        let t_quad = clamp(conv_order - 1.0, 0.0, 1.0);
        let order_col = mix(vec3<f32>(1.0, 0.32, 0.15), vec3<f32>(0.15, 0.78, 1.0), t_quad);
        base = mix(base, order_col, conv_order_mix);
    }

    // Layer 2: Smooth exponential brightness + blendable contour bands
    let smooth_b = 0.20 + 0.85 * exp(-1.55 * d_iter);
    let band_b = clamp(1.0 - 0.78 * fract(d_iter), 0.15, 1.0);
    let brightness = mix(smooth_b, band_b, band_strength);
    let filament = pow(clamp(d_iter * 2.2, 0.0, 1.0), 1.4) * exp(-2.2 * d_iter);
    var color = base * brightness + (base * 0.85 + vec3<f32>(0.25)) * filament * glow * 1.4 * (1.0 - 0.5 * band_strength);

    // Layer 3: Basin boundary glow
    if (basin_glow > 1e-4) {
        let halo = clamp(pow(clamp(d_iter, 0.0, 1.0), 0.58) * 1.45, 0.0, 1.0);
        let tinted_white = mix(base, vec3<f32>(1.0, 0.99, 0.96), 0.55);
        color = mix(
            color,
            tinted_white * (1.0 + 0.65 * glow),
            halo * basin_glow * (0.65 + 0.35 * clamp(glow, 0.0, 1.0))
        );
    }

    let luma = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    color = max(mix(vec3<f32>(luma), color, vivid), vec3<f32>(0.0));

    let boosted = color * (1.0 + 0.32 * glow);
    return boosted / (vec3<f32>(1.0) + 0.22 * boosted);
}

fn tex_coord(uv: vec2<f32>, dims: vec2<f32>, max_coord: vec2<i32>) -> vec2<i32> {
    return clamp(vec2<i32>(uv * dims), vec2<i32>(0, 0), max_coord);
}

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let max_coord = vec2<i32>(dims) - vec2<i32>(1, 1);

    if (lu.mode.y == 1u) {
        let texel = 1.0 / max(dims, vec2<f32>(1.0, 1.0));
        let p0 = tex_coord(in.uv + texel * vec2<f32>(0.45, 0.15), dims, max_coord);
        let p1 = tex_coord(in.uv + texel * vec2<f32>(-0.45, -0.15), dims, max_coord);
        let p2 = tex_coord(in.uv + texel * vec2<f32>(-0.15, 0.45), dims, max_coord);
        let p3 = tex_coord(in.uv + texel * vec2<f32>(0.15, -0.45), dims, max_coord);

        let c0 = shade_data(textureLoad(tex, p0, 0));
        if (all(p1 == p0) && all(p2 == p0) && all(p3 == p0)) {
            return vec4<f32>(c0, 1.0);
        }
        var c1 = c0;
        if (!all(p1 == p0)) {
            c1 = shade_data(textureLoad(tex, p1, 0));
        }
        var c2 = c0;
        if (!all(p2 == p0)) {
            if (all(p2 == p1)) {
                c2 = c1;
            } else {
                c2 = shade_data(textureLoad(tex, p2, 0));
            }
        }
        var c3 = c0;
        if (!all(p3 == p0)) {
            if (all(p3 == p1)) {
                c3 = c1;
            } else if (all(p3 == p2)) {
                c3 = c2;
            } else {
                c3 = shade_data(textureLoad(tex, p3, 0));
            }
        }
        return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
    }

    let coord = tex_coord(in.uv, dims, max_coord);
    return vec4<f32>(shade_data(textureLoad(tex, coord, 0)), 1.0);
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
        assert_eq!(std::mem::size_of::<FractalUniforms>(), 96);
        assert_eq!(std::mem::size_of::<LightingUniforms>(), 112);
    }
}
