//! What a node's image would decode on the spot: the layers of still EXR files its branch reads
//! that are not in memory. Decoding one takes seconds on an 8K render of dozens of passes, so
//! what can wait (the thumbnails) asks first.

use super::*;

/// The layers of still EXR files the graph reads and that are not in memory, and which nodes
/// need them (`Engine::undecoded`).
#[derive(Default)]
pub struct Undecoded {
    /// (source, layer), each once.
    layers: Vec<(usize, usize)>,
    /// By node, one bit a layer of `layers`; a node that needs none is absent.
    nodes: HashMap<usize, Vec<u64>>,
}

impl Undecoded {
    /// Whether evaluating node `n` decodes a file on the spot.
    pub fn needs(&self, n: usize) -> bool {
        self.nodes.contains_key(&n)
    }

    /// The layers node `n` needs: (source, layer).
    pub fn of(&self, n: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let bits = self.nodes.get(&n);
        self.layers.iter().enumerate().filter(move |(i, _)| bits.is_some_and(|b| b[i / 64] >> (i % 64) & 1 == 1)).map(|(_, l)| *l)
    }

    /// The layers any node needs in the files node `n` needs: (source, layer), a source's layers
    /// together. What one pass over each of these files brings for the whole graph.
    pub fn around(&self, n: usize) -> Vec<(usize, usize)> {
        let files: HashSet<usize> = self.of(n).map(|l| l.0).collect();
        let mut wanted = vec![0u64; self.layers.len().div_ceil(64)];
        for b in self.nodes.values() {
            wanted.iter_mut().zip(b).for_each(|(x, y)| *x |= y);
        }
        self.layers.iter().enumerate().filter(|(i, l)| wanted[i / 64] >> (i % 64) & 1 == 1 && files.contains(&l.0)).map(|(_, l)| *l).collect()
    }
}

impl Engine {
    /// The layers of still EXR files that are not in memory, not even reduced, and the nodes that
    /// need them. One pass over the graph, whatever its size.
    pub fn undecoded(&self) -> Undecoded {
        let mut out = Undecoded::default();
        // by source: the names of its missing layers, their place in `layers`
        let mut missing: HashMap<usize, Vec<(&str, usize)>> = HashMap::new();
        for id in self.graph.ids() {
            let Some(NodeKind::Read { source, .. }) = self.graph.get(id).map(|n| &n.kind) else { continue };
            let Some(src) = self.sources.get(*source).filter(|s| matches!(s.kind, SourceKind::Exr { .. }) && !s.is_seq()) else { continue };
            if missing.contains_key(source) {
                continue;
            }
            let held = |l: usize| src.is_loaded(l) || src.pyr.get(l).is_some_and(|p| p.lock().is_ok_and(|v| !v.is_empty()));
            let names = missing.entry(*source).or_default();
            for (l, layer) in src.layers.iter().enumerate().filter(|(l, _)| !held(*l)) {
                names.push((layer.name.as_str(), out.layers.len()));
                out.layers.push((*source, l));
            }
        }
        missing.retain(|_, names| !names.is_empty());
        if missing.is_empty() {
            return out;
        }
        let words = out.layers.len().div_ceil(64);
        // each node after the ones upstream: the sources above it that miss layers, and the
        // layers it needs (its inputs', and those it names in these sources)
        let mut done: HashMap<usize, (Vec<usize>, Vec<u64>)> = HashMap::new();
        let mut opened: HashSet<usize> = HashSet::new();
        let mut stack: Vec<usize> = self.graph.ids().collect();
        while let Some(&n) = stack.last() {
            let Some(node) = self.graph.get(n).filter(|_| !done.contains_key(&n)) else {
                stack.pop();
                continue;
            };
            if opened.insert(n) {
                // (an input already opened and not done closes a loop: left out)
                stack.extend(node.inputs.iter().flatten().filter(|i| !opened.contains(i)));
                continue;
            }
            stack.pop();
            let (mut above, mut bits) = (Vec::new(), vec![0u64; words]);
            for (s, b) in node.inputs.iter().flatten().filter_map(|i| done.get(i)) {
                above.extend_from_slice(s);
                bits.iter_mut().zip(b).for_each(|(x, y)| *x |= y);
            }
            if let NodeKind::Read { source, .. } = &node.kind {
                above.extend(missing.contains_key(source).then_some(*source));
            }
            above.sort_unstable();
            above.dedup();
            if !above.is_empty() {
                let names = self.wanted_names_in(std::iter::once(n));
                for &(name, at) in above.iter().flat_map(|s| &missing[s]) {
                    if names.contains(name) {
                        bits[at / 64] |= 1 << (at % 64);
                    }
                }
            }
            if bits.iter().any(|w| *w != 0) {
                out.nodes.insert(n, bits.clone());
            }
            done.insert(n, (above, bits));
        }
        out
    }
}
