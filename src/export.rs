use crate::renderer::{FractalUniforms, LightingUniforms, BLIT_WGSL, OFFSCREEN_FORMAT};
use eframe::egui_wgpu::wgpu;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Renders the current fractal & Pass 2 shading to an offscreen 4K/HD texture and saves a PNG.
pub fn export_fractal_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wgsl_source: &str,
    mut fractal_uniforms: FractalUniforms,
    mut lighting_uniforms: LightingUniforms,
    width: u32,
    height: u32,
) -> Result<PathBuf, String> {
    fractal_uniforms.view[2] = width as f32 / height.max(1) as f32;
    fractal_uniforms.params_f[1] = width as f32;
    fractal_uniforms.params_f[2] = height as f32;
    lighting_uniforms.mode[1] = 1; // Enable 4x AA for export

    let gbuffer_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("export_gbuffer_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let gbuffer_view = gbuffer_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let out_format = wgpu::TextureFormat::Rgba8Unorm;
    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("export_rgba_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: out_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let fractal_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("export_fractal_uniforms"),
        size: std::mem::size_of::<FractalUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&fractal_buf, 0, bytemuck::bytes_of(&fractal_uniforms));

    let lighting_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("export_lighting_uniforms"),
        size: std::mem::size_of::<LightingUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&lighting_buf, 0, bytemuck::bytes_of(&lighting_uniforms));

    let f_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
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
    let f_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &f_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: fractal_buf.as_entire_binding(),
        }],
    });
    let f_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("export_fractal_shader"),
        source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
    });
    let f_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&f_bgl)],
        immediate_size: 0,
    });
    let f_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("export_fractal_pipeline"),
        layout: Some(&f_pl),
        vertex: wgpu::VertexState {
            module: &f_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &f_shader,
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

    // Pass 1 in 4x4 separate submissions so 4K never triggers GPU TDR
    let grid = 4u32;
    for ty in 0..grid {
        for tx in 0..grid {
            let x0 = (tx * width) / grid;
            let x1 = ((tx + 1) * width) / grid;
            let y0 = (ty * height) / grid;
            let y1 = ((ty + 1) * height) / grid;
            let w = x1.saturating_sub(x0);
            let h = y1.saturating_sub(y0);
            if w == 0 || h == 0 {
                continue;
            }
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer_view,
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
                pass.set_pipeline(&f_pipe);
                pass.set_bind_group(0, &f_bg, &[]);
                pass.set_scissor_rect(x0, y0, w, h);
                pass.draw(0..3, 0..1);
            }
            queue.submit(Some(enc.finish()));
        }
    }

    // Pass 2: shade & copy to staging buffer
    let b_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("export_blit_shader"),
        source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
    });
    let b_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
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
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let b_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &b_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&gbuffer_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: lighting_buf.as_entire_binding(),
            },
        ],
    });
    let b_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&b_bgl)],
        immediate_size: 0,
    });
    let b_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("export_blit_pipeline"),
        layout: Some(&b_pl),
        vertex: wgpu::VertexState {
            module: &b_shader,
            entry_point: Some("vs_blit"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &b_shader,
            entry_point: Some("fs_blit"),
            targets: &[Some(wgpu::ColorTargetState {
                format: out_format,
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

    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("export_staging_buffer"),
        size: (padded_bpr as u64) * (height as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &out_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&b_pipe);
        pass.set_bind_group(0, &b_bg, &[]);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        out_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));

    let slice = staging_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .map_err(|e| format!("Map channel error: {e}"))?
        .map_err(|e| format!("Buffer map failed: {e}"))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("Map range failed: {e}"))?;
    let pixels = strip_row_padding(&mapped, width, height, padded_bpr);
    drop(mapped);
    staging_buf.unmap();

    fs::create_dir_all("exports").map_err(|e| format!("Failed to create exports/: {e}"))?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = PathBuf::from(format!("exports/fractal_{width}x{height}_{ts}.png"));
    let file = File::create(&path).map_err(|e| format!("Failed to create PNG file: {e}"))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("PNG header error: {e}"))?;
    writer
        .write_image_data(&pixels)
        .map_err(|e| format!("PNG write error: {e}"))?;

    Ok(path)
}

pub fn strip_row_padding(data: &[u8], width: u32, height: u32, padded_bpr: u32) -> Vec<u8> {
    let unpadded = (width * 4) as usize;
    let padded = padded_bpr as usize;
    let mut out = Vec::with_capacity(unpadded * height as usize);
    for row in 0..height as usize {
        let start = row * padded;
        out.extend_from_slice(&data[start..start + unpadded]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_256_byte_row_padding_correctly() {
        let mut raw = vec![0u8; 256 * 2];
        raw[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        raw[256..264].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        let stripped = strip_row_padding(&raw, 2, 2, 256);
        assert_eq!(stripped, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    }
}
