use crate::fft::features::AudioFeatures;
use crate::renderer::RenderConfig;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeInput {
    // Reads from the current frame's output of another pass
    Texture(String),
    // Reads from the previous frame's output of a pass (feedback)
    Feedback(String),
    // Reads from an external texture (e.g. "audio" or "sampler")
    External(String),
}

pub enum PassLoadOp {
    Clear(wgpu::Color),
    Load,
}

pub trait RenderGraphDraw: Send + Sync {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, features: &AudioFeatures);
}

pub struct FullscreenQuadDraw;
impl RenderGraphDraw for FullscreenQuadDraw {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {
        pass.draw(0..3, 0..1);
    }
}

/// Draws the 32x24 composite grid mesh used by MilkDrop presets.
/// Each vertex has position, UV, and rad/ang polar coordinates.
pub struct CompositeGridDraw {
    pub vertex_buffer: Arc<wgpu::Buffer>,
    pub index_buffer: Arc<wgpu::Buffer>,
    pub index_count: u32,
}
impl RenderGraphDraw for CompositeGridDraw {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}

pub struct RenderGraphNode {
    pub name: String,
    pub pipeline: Option<wgpu::RenderPipeline>,
    pub bind_group: Option<wgpu::BindGroup>,
    pub output: Option<String>, // None means final output target view
    pub inputs: Vec<NodeInput>,
    pub load_op: PassLoadOp,
    pub draw_call: Box<dyn RenderGraphDraw>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetSpec {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

#[derive(Default)]
pub struct RenderGraph {
    pub nodes: Vec<RenderGraphNode>,
    pub execution_order: Vec<usize>,
    pub textures: HashMap<String, wgpu::Texture>,
    pub texture_views: HashMap<String, wgpu::TextureView>,

    // Optional per-target size/format overrides (e.g., 1x1 Rgba32Float ISF state buffers).
    pub target_specs: HashMap<String, TargetSpec>,

    // For feedback textures: tuple of (texture_a, texture_b)
    pub feedback_textures: HashMap<String, (wgpu::Texture, wgpu::Texture)>,
    pub feedback_texture_views: HashMap<String, (wgpu::TextureView, wgpu::TextureView)>,
    pub feedback_swapped: std::cell::RefCell<HashMap<String, bool>>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, node: RenderGraphNode) {
        self.nodes.push(node);
    }

    /// Override the allocated dimensions and pixel format of a named
    /// intermediate or feedback target texture.
    pub fn set_target_spec(
        &mut self,
        name: impl Into<String>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) {
        self.target_specs.insert(
            name.into(),
            TargetSpec {
                width: width.max(1),
                height: height.max(1),
                format,
            },
        );
    }

    /// Compile the graph: schedule nodes in topological order and allocate intermediate textures.
    pub fn compile(&mut self, device: &wgpu::Device, config: &RenderConfig) -> Result<(), String> {
        // 1. Topological sort
        self.execution_order = topological_sort(&self.nodes)?;

        // 2. Identify resource allocations
        let mut intermediate_outputs = HashSet::new();
        let mut feedback_targets = HashSet::new();

        for node in &self.nodes {
            if let Some(out_name) = &node.output {
                intermediate_outputs.insert(out_name.clone());
            }
            for input in &node.inputs {
                if let NodeInput::Feedback(feed_name) = input {
                    feedback_targets.insert(feed_name.clone());
                }
            }
        }

        // Clean up previous allocations
        self.textures.clear();
        self.texture_views.clear();
        self.feedback_textures.clear();
        self.feedback_texture_views.clear();
        self.feedback_swapped.borrow_mut().clear();

        // 3. Allocate textures
        for name in intermediate_outputs {
            let (tex_w, tex_h, tex_fmt) = self
                .target_specs
                .get(&name)
                .map(|s| (s.width, s.height, s.format))
                .unwrap_or((config.width, config.height, config.texture_format));

            if feedback_targets.contains(&name) {
                // Allocate two textures for feedback ping-pong
                let tex_a = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&format!("RG Feedback Tex A: {}", name)),
                    size: wgpu::Extent3d {
                        width: tex_w,
                        height: tex_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: tex_fmt,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let tex_b = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&format!("RG Feedback Tex B: {}", name)),
                    size: wgpu::Extent3d {
                        width: tex_w,
                        height: tex_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: tex_fmt,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view_a = tex_a.create_view(&wgpu::TextureViewDescriptor::default());
                let view_b = tex_b.create_view(&wgpu::TextureViewDescriptor::default());

                self.feedback_textures.insert(name.clone(), (tex_a, tex_b));
                self.feedback_texture_views
                    .insert(name.clone(), (view_a, view_b));
                self.feedback_swapped.borrow_mut().insert(name, false);
            } else {
                // Standard intermediate texture
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&format!("RG Intermediate Tex: {}", name)),
                    size: wgpu::Extent3d {
                        width: tex_w,
                        height: tex_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: tex_fmt,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.textures.insert(name.clone(), tex);
                self.texture_views.insert(name, view);
            }
        }

        Ok(())
    }

    /// Run the graph: execute nodes in topological order using the command encoder.
    pub fn execute(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        external_textures: &[(String, &wgpu::TextureView)],
        features: &AudioFeatures,
    ) {
        self.execute_with_callback(encoder, target_view, external_textures, features, |_, _| {});
    }

    /// Run the graph: execute nodes in topological order using the command encoder,
    /// triggering a callback before each node's render pass is started.
    pub fn execute_with_callback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        _external_textures: &[(String, &wgpu::TextureView)],
        features: &AudioFeatures,
        mut pre_node_callback: impl FnMut(&mut wgpu::CommandEncoder, &str),
    ) {
        // Execute sorted passes
        for &node_idx in &self.execution_order {
            let node = &self.nodes[node_idx];

            pre_node_callback(encoder, &node.name);

            // Resolve target view
            let render_target = if let Some(out_name) = &node.output {
                if self.feedback_textures.contains_key(out_name) {
                    let views = &self.feedback_texture_views[out_name];
                    let swapped = self.feedback_swapped.borrow()[out_name];
                    if swapped {
                        &views.1 // write to B
                    } else {
                        &views.0 // write to A
                    }
                } else {
                    &self.texture_views[out_name]
                }
            } else {
                target_view
            };

            let load_op = match node.load_op {
                PassLoadOp::Clear(color) => wgpu::LoadOp::Clear(color),
                PassLoadOp::Load => wgpu::LoadOp::Load,
            };

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(&node.name),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: render_target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                if let Some(ref pipeline) = node.pipeline {
                    pass.set_pipeline(pipeline);
                }
                if let Some(ref bind_group) = node.bind_group {
                    pass.set_bind_group(0, bind_group, &[]);
                }

                // Draw call execution
                node.draw_call.draw(&mut pass, features);
            }
        }
    }

    /// Helper to get the correct texture view for a node input during bind group creation.
    pub fn get_input_view<'a>(
        &'a self,
        input: &NodeInput,
        external_textures: &[(String, &'a wgpu::TextureView)],
    ) -> Result<&'a wgpu::TextureView, String> {
        match input {
            NodeInput::External(ext_name) => external_textures
                .iter()
                .find(|(k, _)| k == ext_name)
                .map(|(_, v)| *v)
                .ok_or_else(|| format!("External texture '{}' not found in arguments", ext_name)),
            NodeInput::Texture(name) => {
                if self.feedback_texture_views.contains_key(name) {
                    let views = &self.feedback_texture_views[name];
                    let swapped = self.feedback_swapped.borrow()[name];
                    if swapped {
                        Ok(&views.1) // current write view
                    } else {
                        Ok(&views.0) // current write view
                    }
                } else {
                    self.texture_views.get(name).ok_or_else(|| {
                        format!("Intermediate texture '{}' not found in graph", name)
                    })
                }
            }
            NodeInput::Feedback(name) => {
                let views = self
                    .feedback_texture_views
                    .get(name)
                    .ok_or_else(|| format!("Feedback texture '{}' not found in graph", name))?;
                let swapped = self.feedback_swapped.borrow()[name];
                if swapped {
                    Ok(&views.0) // read from A (which was previous write view)
                } else {
                    Ok(&views.1) // read from B
                }
            }
        }
    }
}

/// Helper to sort nodes in topological order based on inputs/outputs.
fn topological_sort(nodes: &[RenderGraphNode]) -> Result<Vec<usize>, String> {
    let num_nodes = nodes.len();
    let mut state = vec![0u8; num_nodes]; // 0 = unvisited, 1 = visiting, 2 = visited
    let mut order = Vec::with_capacity(num_nodes);

    // Build adjacency list: adj[i] = list of node indices that node i depends on (must run before i)
    let mut adj = vec![Vec::new(); num_nodes];
    for (i, node) in nodes.iter().enumerate() {
        for input in &node.inputs {
            if let NodeInput::Texture(name) = input {
                // Find the closest preceding node that outputs this texture
                if let Some(dep_idx) = nodes[..i]
                    .iter()
                    .rposition(|n| n.output.as_ref() == Some(name))
                {
                    adj[i].push(dep_idx);
                } else if let Some(dep_idx) =
                    nodes.iter().position(|n| n.output.as_ref() == Some(name))
                {
                    // Fallback to any node if none precedes
                    adj[i].push(dep_idx);
                }
            }
        }
    }

    fn dfs(
        u: usize,
        adj: &[Vec<usize>],
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), String> {
        state[u] = 1; // visiting
        for &v in &adj[u] {
            if state[v] == 1 {
                return Err("Cycle detected in RenderGraph!".to_string());
            } else if state[v] == 0 {
                dfs(v, adj, state, order)?;
            }
        }
        state[u] = 2; // visited
        order.push(u);
        Ok(())
    }

    for u in 0..num_nodes {
        if state[u] == 0 {
            dfs(u, &adj, &mut state, &mut order)?;
        }
    }

    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mock pipeline, bind group and draw call for test purposes
    struct DummyDraw;
    impl RenderGraphDraw for DummyDraw {
        fn draw<'a>(&'a self, _pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {}
    }

    #[test]
    fn test_topological_sort_success() {
        // Node 0: outputs A
        let node0 = RenderGraphNode {
            name: "Pass0".to_string(),
            pipeline: None,
            bind_group: None,
            output: Some("A".to_string()),
            inputs: vec![],
            load_op: PassLoadOp::Load,
            draw_call: Box::new(DummyDraw),
        };
        // Node 1: inputs A, outputs B
        let node1 = RenderGraphNode {
            name: "Pass1".to_string(),
            pipeline: None,
            bind_group: None,
            output: Some("B".to_string()),
            inputs: vec![NodeInput::Texture("A".to_string())],
            load_op: PassLoadOp::Load,
            draw_call: Box::new(DummyDraw),
        };
        // Node 2: inputs B, outputs None (screen)
        let node2 = RenderGraphNode {
            name: "Pass2".to_string(),
            pipeline: None,
            bind_group: None,
            output: None,
            inputs: vec![NodeInput::Texture("B".to_string())],
            load_op: PassLoadOp::Load,
            draw_call: Box::new(DummyDraw),
        };

        let nodes = vec![node2, node1, node0]; // unsorted order
        let order = topological_sort(&nodes).unwrap();

        // Assert node0 (Pass0, index 2) runs before node1 (Pass1, index 1) which runs before node2 (Pass2, index 0)
        let pos_pass0 = order.iter().position(|&x| x == 2).unwrap();
        let pos_pass1 = order.iter().position(|&x| x == 1).unwrap();
        let pos_pass2 = order.iter().position(|&x| x == 0).unwrap();

        assert!(pos_pass0 < pos_pass1);
        assert!(pos_pass1 < pos_pass2);
    }

    #[test]
    fn test_topological_sort_cycle() {
        // Node 0: inputs B, outputs A
        let node0 = RenderGraphNode {
            name: "Pass0".to_string(),
            pipeline: None,
            bind_group: None,
            output: Some("A".to_string()),
            inputs: vec![NodeInput::Texture("B".to_string())],
            load_op: PassLoadOp::Load,
            draw_call: Box::new(DummyDraw),
        };
        // Node 1: inputs A, outputs B
        let node1 = RenderGraphNode {
            name: "Pass1".to_string(),
            pipeline: None,
            bind_group: None,
            output: Some("B".to_string()),
            inputs: vec![NodeInput::Texture("A".to_string())],
            load_op: PassLoadOp::Load,
            draw_call: Box::new(DummyDraw),
        };

        let nodes = vec![node0, node1];
        let result = topological_sort(&nodes);
        assert!(result.is_err());
    }

    #[test]
    fn test_topological_sort_feedback_ignored() {
        // Node 0: inputs Feedback B, outputs A
        let node0 = RenderGraphNode {
            name: "Pass0".to_string(),
            pipeline: None,
            bind_group: None,
            output: Some("A".to_string()),
            inputs: vec![NodeInput::Feedback("B".to_string())],
            load_op: PassLoadOp::Load,
            draw_call: Box::new(DummyDraw),
        };
        // Node 1: inputs A, outputs B
        let node1 = RenderGraphNode {
            name: "Pass1".to_string(),
            pipeline: None,
            bind_group: None,
            output: Some("B".to_string()),
            inputs: vec![NodeInput::Texture("A".to_string())],
            load_op: PassLoadOp::Load,
            draw_call: Box::new(DummyDraw),
        };

        let nodes = vec![node0, node1];
        // This is a feedback cycle, which should NOT be considered a DAG dependency cycle.
        let order = topological_sort(&nodes).unwrap();

        let pos_pass0 = order.iter().position(|&x| x == 0).unwrap();
        let pos_pass1 = order.iter().position(|&x| x == 1).unwrap();
        assert!(pos_pass0 < pos_pass1);
    }
}
