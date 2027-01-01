//! What a node is and what it reads, for the graph's node info window and the agents'
//! `node_details`: its type, format, bounding box, channels, frame range, and the files it and the
//! nodes upstream of it read.

use crate::{Engine, Graph, NodeKind};
use serde_json::Value;

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct NodeInfo {
    pub name: String,
    /// The node's type, as the graph and the agents name it.
    pub class: String,
    /// Width and height in pixels.
    pub format: (u32, u32),
    /// Left, bottom, right, top in pixels. The engine computes whole images: the bounding box is
    /// the format.
    pub bbox: [u32; 4],
    /// The layers at the node's output, with their channels.
    pub channels: Vec<(String, Vec<String>)>,
    /// First and last frame of what the node reads (None: no sequence or clip upstream).
    pub frame_range: Option<(i32, i32)>,
    /// The files read by the node and the nodes upstream of it: (node name, file as this
    /// workstation opens it), the node's own first.
    pub reads: Vec<(String, String)>,
    /// A Write: the file it writes (as this workstation opens it).
    pub writes: Option<String>,
}

/// The node and every node upstream of it, following all the inputs, the node first, then
/// nearest first.
pub fn upstream(graph: &Graph, id: usize) -> Vec<usize> {
    let mut out = vec![id];
    let mut k = 0;
    while k < out.len() {
        if let Some(n) = graph.get(out[k]) {
            for &i in n.inputs.iter().flatten() {
                if graph.get(i).is_some() && !out.contains(&i) {
                    out.push(i);
                }
            }
        }
        k += 1;
    }
    out
}

/// The file paths a node's settings name for reading (a Read's file, a ReadGeo's or a camera's
/// scene, a Kernel's source, an OCIO config…), as written in the scene. A Write's path is what
/// it writes, not what it reads: none.
pub fn files_read(kind: &NodeKind) -> Vec<String> {
    if matches!(kind, NodeKind::Write { .. }) {
        return Vec::new();
    }
    let Ok(v) = serde_json::to_value(kind) else { return Vec::new() };
    // externally tagged: {"Read": {...}}; a boxed settings struct serialises as the struct
    let Some(Value::Object(fields)) = v.as_object().and_then(|o| o.values().next()) else { return Vec::new() };
    ["path", "file", "usd"]
        .iter()
        .filter_map(|k| fields.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

impl Engine {
    /// The node info of `id` (None: no such node).
    pub fn node_info(&mut self, id: usize) -> Option<NodeInfo> {
        let n = self.graph.get(id)?;
        let name = n.name.clone();
        let class = crate::agent::node_type(n);
        let writes = match &n.kind {
            NodeKind::Write { path, .. } if !path.trim().is_empty() => Some(self.resolve_path(path)),
            _ => None,
        };
        let format = self.graph.size(id, &self.sources);
        let channels = self.graph.layers(id, &self.sources).into_iter().map(|l| (l.name, l.channels)).collect();
        let mut reads: Vec<(String, String)> = Vec::new();
        for i in upstream(&self.graph, id) {
            let Some(u) = self.graph.get(i) else { continue };
            for f in files_read(&u.kind) {
                let f = self.resolve_path(&f);
                if !reads.iter().any(|(_, g)| *g == f) {
                    reads.push((u.name.clone(), f));
                }
            }
        }
        let frame_range = self.frame_range_of(id);
        Some(NodeInfo { name, class, format, bbox: [0, 0, format.0, format.1], channels, frame_range, reads, writes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_walks_every_input_once() {
        let mut g = Graph::default();
        let a = g.add("A", NodeKind::Blur, vec![], [0.0, 0.0]);
        let b = g.add("B", NodeKind::Blur, vec![], [0.0, 0.0]);
        let m = g.add("M", NodeKind::Merge, vec![Some(a), Some(b)], [0.0, 0.0]);
        let x = g.add("X", NodeKind::Blur, vec![Some(m)], [0.0, 0.0]);
        let other = g.add("O", NodeKind::Blur, vec![Some(a)], [0.0, 0.0]);
        let up = upstream(&g, x);
        assert_eq!(up[0], x);
        assert_eq!(up.len(), 4);
        for i in [a, b, m] {
            assert!(up.contains(&i));
        }
        assert!(!up.contains(&other));
    }

    #[test]
    fn a_read_names_its_file_a_write_none() {
        assert_eq!(files_read(&NodeKind::read(0, "shots/a.####.exr")), vec!["shots/a.####.exr".to_string()]);
        assert!(files_read(&NodeKind::read(0, "  ")).is_empty());
        assert!(files_read(&NodeKind::Blur).is_empty());
        let write: NodeKind = serde_json::from_value(serde_json::json!({"Write": {"path": "out/a.exr", "format": "exr", "display": "", "view": ""}})).unwrap();
        assert!(files_read(&write).is_empty());
    }

    #[test]
    fn a_write_keeping_its_source_has_a_source_and_a_mask_input() {
        // a scene saved before the option: one input, and the option left out when saved again
        let off: NodeKind = serde_json::from_value(serde_json::json!({"Write": {"path": "out/a", "format": "png16", "display": "", "view": ""}})).unwrap();
        assert_eq!(off.input_names(), &[""]);
        assert!(!serde_json::to_string(&off).unwrap().contains("keep_source"));
        let on: NodeKind = serde_json::from_value(serde_json::json!({"Write": {"path": "out/a", "format": "png16", "display": "", "view": "", "keep_source": true}})).unwrap();
        assert_eq!(on.input_names(), &["", "source", "mask"]);
        let mut g = Graph::default();
        let plate = g.add("plate", NodeKind::Blur, vec![], [0.0, 0.0]);
        let w = g.add("Write", off.clone(), vec![Some(plate)], [0.0, 0.0]);
        // turned on (panel, agent): its two inputs added, the image input kept
        let n = g.get_mut(w).unwrap();
        n.kind = on;
        crate::sync_write_inputs(n);
        assert_eq!(n.inputs, vec![Some(plate), None, None]);
        n.inputs[1] = Some(plate);
        // turned off: they go, with their wires
        n.kind = off;
        crate::sync_write_inputs(n);
        assert_eq!(n.inputs, vec![Some(plate)]);
    }
}
