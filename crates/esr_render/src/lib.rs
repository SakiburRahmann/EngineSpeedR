pub mod geometry;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use esr_core::{EngineWorld, Material, MeshShape, QualityPreset, Transform};
use glam::{Mat4, Vec3};
use std::path::Path;
use wgpu::util::DeviceExt;

use geometry::{
    build_unit_box, build_unit_cylinder, build_unit_plane, build_unit_sphere, shape_scale,
    MeshData, Vertex,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    light_dir: [f32; 4],
    light_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    fog_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    base_color: [f32; 4],
    emissive: [f32; 4],
    checker: [f32; 4],
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

impl GpuMesh {
    fn upload(device: &wgpu::Device, data: &MeshData) -> Self {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("esr_vb"),
            contents: bytemuck::cast_slice(&data.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("esr_ib"),
            contents: bytemuck::cast_slice(&data.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vb,
            ib,
            index_count: data.indices.len() as u32,
        }
    }
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb3_to_linear(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_channel(rgb[0]),
        srgb_to_linear_channel(rgb[1]),
        srgb_to_linear_channel(rgb[2]),
    ]
}

struct DrawItem {
    mesh_kind: u8, // 0=box, 1=sphere, 2=cylinder, 3=plane
    uniform: ObjectUniform,
}

pub struct Renderer {
    pub adapter_name: String,
    pub backend_name: String,
    pub quality: QualityPreset,
    pub width: u32,
    pub height: u32,
    pub color_format: wgpu::TextureFormat,

    global_buf: wgpu::Buffer,
    global_bgl: wgpu::BindGroupLayout,
    shadow_global_bg: wgpu::BindGroup,
    object_bgl: wgpu::BindGroupLayout,
    global_bg: wgpu::BindGroup,

    shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    shadow_size: u32,

    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

    shadow_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,

    box_mesh: GpuMesh,
    sphere_mesh: GpuMesh,
    cylinder_mesh: GpuMesh,
    plane_mesh: GpuMesh,

    // Reusable per-object GPU uniform buffers/bind groups
    obj_pool: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        adapter_info: &wgpu::AdapterInfo,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        quality: QualityPreset,
    ) -> Self {
        let shadow_size = quality.shadow_map_size();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("esr_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let global_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_global_uniform"),
            size: std::mem::size_of::<GlobalUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (shadow_tex, shadow_view) = create_shadow_tex(device, shadow_size);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("esr_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_global_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let object_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_object_bgl"),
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

        let shadow_global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("esr_shadow_global_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let shadow_global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("esr_shadow_global_bg"),
            layout: &shadow_global_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: global_buf.as_entire_binding(),
            }],
        });

        let global_bg = make_global_bg(device, &global_bgl, &global_buf, &shadow_view, &shadow_sampler);

        let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_shadow_layout"),
            bind_group_layouts: &[&shadow_global_bgl, &object_bgl],
            push_constant_ranges: &[],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_main_layout"),
            bind_group_layouts: &[&global_bgl, &object_bgl],
            push_constant_ranges: &[],
        });

        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("esr_sky_layout"),
            bind_group_layouts: &[&global_bgl],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_shadow_pipeline"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc()],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_main_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Vertex::desc()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("esr_sky_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (depth_tex, depth_view) = create_depth_tex(device, width.max(1), height.max(1));

        let box_mesh = GpuMesh::upload(device, &build_unit_box());
        let sphere_mesh = GpuMesh::upload(device, &build_unit_sphere(20, 32));
        let cylinder_mesh = GpuMesh::upload(device, &build_unit_cylinder(28));
        let plane_mesh = GpuMesh::upload(device, &build_unit_plane());

        Self {
            adapter_name: adapter_info.name.clone(),
            backend_name: format!("{:?}", adapter_info.backend),
            quality,
            width: width.max(1),
            height: height.max(1),
            color_format,
            global_buf,
            global_bgl,
            shadow_global_bg,
            object_bgl,
            global_bg,
            shadow_tex,
            shadow_view,
            shadow_sampler,
            shadow_size,
            depth_tex,
            depth_view,
            shadow_pipeline,
            main_pipeline,
            sky_pipeline,
            box_mesh,
            sphere_mesh,
            cylinder_mesh,
            plane_mesh,
            obj_pool: Vec::new(),
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.width = width;
        self.height = height;
        let (t, v) = create_depth_tex(device, width, height);
        self.depth_tex = t;
        self.depth_view = v;
    }

    pub fn set_quality(&mut self, device: &wgpu::Device, quality: QualityPreset) {
        self.quality = quality;
        let new_size = quality.shadow_map_size();
        if new_size != self.shadow_size {
            self.shadow_size = new_size;
            let (t, v) = create_shadow_tex(device, new_size);
            self.shadow_tex = t;
            self.shadow_view = v;
            self.global_bg = make_global_bg(
                device,
                &self.global_bgl,
                &self.global_buf,
                &self.shadow_view,
                &self.shadow_sampler,
            );
        }
    }

    fn ensure_pool(&mut self, device: &wgpu::Device, count: usize) {
        while self.obj_pool.len() < count {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("esr_obj_uniform"),
                size: std::mem::size_of::<ObjectUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("esr_obj_bg"),
                layout: &self.object_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            self.obj_pool.push((buf, bg));
        }
    }

    fn mesh_by_kind(&self, kind: u8) -> &GpuMesh {
        match kind {
            0 => &self.box_mesh,
            1 => &self.sphere_mesh,
            2 => &self.cylinder_mesh,
            _ => &self.plane_mesh,
        }
    }

    pub fn render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        world: &mut EngineWorld,
    ) -> usize {
        let aspect = (self.width as f32) / (self.height.max(1) as f32);
        let cam_pos = Vec3::from_array(world.camera.position);
        let cam_target = Vec3::from_array(world.camera.target);
        let view = Mat4::look_at_rh(cam_pos, cam_target, Vec3::Y);
        let proj = Mat4::perspective_rh(
            world.camera.fov_deg.to_radians(),
            aspect,
            world.camera.near,
            world.camera.far,
        );
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        // Direction TOWARD the sun
        let to_light = (-Vec3::from_array(world.light.direction)).normalize_or_zero();
        let to_light = if to_light.length_squared() < 0.001 {
            Vec3::new(0.4, 0.85, 0.35).normalize()
        } else {
            to_light
        };
        let shadow_center = Vec3::new(0.0, 0.0, 0.0);
        let shadow_eye = shadow_center + to_light * 36.0;
        let light_view = Mat4::look_at_rh(shadow_eye, shadow_center, Vec3::Y);
        let extent = 22.0;
        let light_proj = Mat4::orthographic_rh(-extent, extent, -extent, extent, 1.0, 85.0);
        let light_view_proj = light_proj * light_view;

        let lc = srgb3_to_linear(world.light.color);
        let asky = srgb3_to_linear(world.light.ambient_sky);
        let agnd = srgb3_to_linear(world.light.ambient_ground);
        let szen = srgb3_to_linear(world.environment.sky_zenith);
        let shor = srgb3_to_linear(world.environment.sky_horizon);
        let fogc = srgb3_to_linear(world.environment.fog_color);
        let g = GlobalUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            light_dir: [
                to_light.x,
                to_light.y,
                to_light.z,
                if self.quality.pcf_enabled() { 1.0 } else { 0.0 },
            ],
            light_color: [lc[0], lc[1], lc[2], world.light.intensity],
            ambient_sky: [asky[0], asky[1], asky[2], world.light.ambient_intensity],
            ambient_ground: [agnd[0], agnd[1], agnd[2], world.environment.exposure],
            sky_zenith: [szen[0], szen[1], szen[2], world.environment.fog_density],
            sky_horizon: [shor[0], shor[1], shor[2], 1.0 / (self.shadow_size as f32)],
            fog_color: [fogc[0], fogc[1], fogc[2], 1.0],
        };
        queue.write_buffer(&self.global_buf, 0, bytemuck::bytes_of(&g));

        let mut items: Vec<DrawItem> = Vec::new();
        let mut q = world.ecs.query::<(&Transform, &MeshShape, Option<&Material>)>();
        for (tf, shape, mat_opt) in q.iter(&world.ecs) {
            let mesh_kind = match shape {
                MeshShape::Box { .. } => 0,
                MeshShape::Sphere { .. } => 1,
                MeshShape::Cylinder { .. } => 2,
                MeshShape::Plane { .. } => 3,
            };
            let mat = mat_opt.cloned().unwrap_or_default();
            let s = shape_scale(*shape);
            let model = tf.matrix() * Mat4::from_scale(s);
            let normal_mat = model.inverse().transpose();
            let bc = srgb3_to_linear(mat.color);
            let em = srgb3_to_linear(mat.emissive);
            let cc = srgb3_to_linear(mat.checker_color);
            items.push(DrawItem {
                mesh_kind,
                uniform: ObjectUniform {
                    model: model.to_cols_array_2d(),
                    normal_mat: normal_mat.to_cols_array_2d(),
                    base_color: [bc[0], bc[1], bc[2], mat.metallic],
                    emissive: [
                        em[0] * mat.emissive_strength,
                        em[1] * mat.emissive_strength,
                        em[2] * mat.emissive_strength,
                        mat.roughness,
                    ],
                    checker: [
                        cc[0],
                        cc[1],
                        cc[2],
                        if mat.checker { mat.checker_scale } else { 0.0 },
                    ],
                },
            });
        }

        self.ensure_pool(device, items.len());
        for (i, item) in items.iter().enumerate() {
            queue.write_buffer(&self.obj_pool[i].0, 0, bytemuck::bytes_of(&item.uniform));
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("esr_frame_encoder"),
        });

        // 1. Directional Shadow Pass (own submission ensures crisp depth barrier on every GPU driver)
        {
            let mut shadow_draws = 0usize;
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.shadow_pipeline);
            rp.set_bind_group(0, &self.shadow_global_bg, &[]);
            for (i, item) in items.iter().enumerate() {
                if item.mesh_kind == 3 || (item.mesh_kind == 0 && item.uniform.model[0][0].abs() > 20.0) {
                    continue;
                }
                let mesh = self.mesh_by_kind(item.mesh_kind);
                rp.set_bind_group(1, &self.obj_pool[i].1, &[]);
                rp.set_vertex_buffer(0, mesh.vb.slice(..));
                rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..mesh.index_count, 0, 0..1);
                shadow_draws += 1;
            }
            drop(rp);
            let _ = shadow_draws;
        }
        queue.submit(std::iter::once(encoder.finish()));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("esr_main_encoder"),
        });

        // 2. Main PBR Pass + Procedural Sky Dome
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("esr_main_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: world.environment.sky_horizon[0] as f64,
                            g: world.environment.sky_horizon[1] as f64,
                            b: world.environment.sky_horizon[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rp.set_pipeline(&self.main_pipeline);
            rp.set_bind_group(0, &self.global_bg, &[]);
            for (i, item) in items.iter().enumerate() {
                let mesh = self.mesh_by_kind(item.mesh_kind);
                rp.set_bind_group(1, &self.obj_pool[i].1, &[]);
                rp.set_vertex_buffer(0, mesh.vb.slice(..));
                rp.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..mesh.index_count, 0, 0..1);
            }

            // Sky dome drawn last with depth test <= 1.0 to save fill rate on low-end GPUs
            rp.set_pipeline(&self.sky_pipeline);
            rp.set_bind_group(0, &self.global_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));
        items.len()
    }
}

fn create_shadow_tex(device: &wgpu::Device, size: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_shadow_map"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_depth_tex(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("esr_depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn make_global_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("esr_global_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
        ],
    })
}

pub fn default_backends() -> wgpu::Backends {
    if let Some(env_b) = wgpu::Backends::from_env() {
        return env_b;
    }
    if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::PRIMARY
    }
}

pub struct HeadlessContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub renderer: Renderer,
    target_tex: wgpu::Texture,
    target_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

impl HeadlessContext {
    pub fn new(width: u32, height: u32, quality: QualityPreset) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: default_backends(),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .context("No compatible GPU adapter found")?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("esr_headless_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .context("Failed to create GPU device")?;

        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let renderer = Renderer::new(&device, &adapter_info, format, width, height, quality);
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("esr_headless_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("esr_readback"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            renderer,
            target_tex,
            target_view,
            readback_buf,
            padded_bytes_per_row,
        })
    }

    pub fn render_to_png(&mut self, world: &mut EngineWorld, output: impl AsRef<Path>) -> Result<usize> {
        let draws = self
            .renderer
            .render_to_view(&self.device, &self.queue, &self.target_view, world);

        let w = self.renderer.width;
        let h = self.renderer.height;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("esr_copy_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("GPU readback channel closed")??;

        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        let row_bytes = (w * 4) as usize;
        for row in 0..h as usize {
            let start = row * self.padded_bytes_per_row as usize;
            pixels.extend_from_slice(&data[start..start + row_bytes]);
        }
        drop(data);
        self.readback_buf.unmap();

        let out_path = output.as_ref();
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        image::save_buffer(out_path, &pixels, w, h, image::ColorType::Rgba8)
            .with_context(|| format!("Failed to save screenshot '{}'", out_path.display()))?;
        Ok(draws)
    }
}
