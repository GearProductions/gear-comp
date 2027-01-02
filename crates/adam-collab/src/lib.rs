//! Adam Corpo: several people working on the same scene, in real time.
//!
//! - Only changes travel (serialized nodes, identified by their `uid`); the
//!   images stay on the studio share and each workstation computes on its own GPU.
//! - Locking unit: the **shot** = a Read and everything below it. The first one to
//!   modify a free shot takes it; they keep it until they release it. The others see it
//!   move, can copy its nodes (detached copy), request the shot (the owner
//!   accepts), take it back if the owner is disconnected; a master user can force.
//!   A node shared by two shots is locked as soon as one of them is taken by someone else. A node outside
//!   any shot is free, except while someone else is modifying it (20 s lock).
//! - The server is the arbiter: a change to a shot taken by someone else is refused and
//!   the author receives the correct version. It saves continuously (autosave), publishes versions
//!   and keeps a `.session` marker next to the scene (plain Gear Comp does not overwrite it).
//! - Protocol: one JSON line per message, over TCP.

pub mod server;

use adam_engine::{Graph, Node, NodeKind, StickyNote};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{channel, Receiver, Sender};

pub const DEFAULT_PORT: u16 = 7878;

/// A node as it travels: its inputs referenced by uid (positions in the list differ
/// from one workstation to another).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireNode {
    pub uid: u64,
    pub name: String,
    pub kind: NodeKind,
    pub inputs: Vec<Option<u64>>,
    pub params: [f32; 16],
    pub disabled: bool,
    pub pos: [f32; 2],
    pub thumb: bool,
    pub hide_input: bool,
    #[serde(default)]
    pub hide_mask: bool,
    #[serde(default)]
    pub color: Option<[u8; 3]>,
    #[serde(default)]
    pub mask_ch: adam_engine::MaskChannel,
}

impl WireNode {
    pub fn is_read(&self) -> bool {
        matches!(self.kind, NodeKind::Read { .. })
    }

    /// Whether the node can become an Adam node: a number that is not finite (a `1e39` read as a
    /// 32-bit float is infinite) cannot, and would otherwise stop whoever builds the graph.
    pub fn is_valid(&self) -> bool {
        node_from_wire(self, &HashMap::new()).is_ok()
    }
}

/// Node `idx` of the graph, ready to travel.
pub fn wire_node(g: &Graph, idx: usize) -> Option<WireNode> {
    let n = g.get(idx)?;
    let uid_of = |i: usize| g.get(i).map(|m| m.uid);
    let mut kind = n.kind.clone();
    // the source number is local: only the path matters
    if let NodeKind::Read { source, .. } = &mut kind {
        *source = 0;
    }
    Some(WireNode {
        uid: n.uid,
        name: n.name.clone(),
        kind,
        inputs: n.inputs.iter().map(|i| i.and_then(uid_of)).collect(),
        params: n.params,
        disabled: n.disabled,
        pos: n.pos,
        thumb: n.thumb,
        hide_input: n.hide_input,
        hide_mask: n.hide_mask,
        color: n.color,
        mask_ch: n.mask_ch.clone(),
    })
}

/// The whole graph, by uid.
pub fn wire_graph(g: &Graph) -> HashMap<u64, WireNode> {
    g.ids().filter_map(|i| wire_node(g, i)).map(|w| (w.uid, w)).collect()
}

/// A Gear Comp graph made of received nodes (to save the scene; Read sources
/// are found again by their path on load).
pub fn graph_from_wire(nodes: &HashMap<u64, WireNode>, notes: &[StickyNote]) -> Graph {
    let mut g = Graph::default();
    let mut order: Vec<&WireNode> = nodes.values().collect();
    order.sort_by_key(|w| w.uid);
    let index: HashMap<u64, usize> = order.iter().enumerate().map(|(k, w)| (w.uid, k)).collect();
    for w in &order {
        // a node that cannot be built leaves its slot empty, so the other nodes keep their positions
        g.nodes.push(node_from_wire(w, &index).ok());
    }
    g.notes = notes.to_vec();
    // a session that holds a loop (each wire of it made by someone else, before the server refused one): the
    // walks up the inputs would never end in the window
    g.cut_loops();
    g
}

/// Whether a received node reads itself through its inputs and the session's nodes: a loop, which
/// `Graph::connect` refuses on one workstation but two people can close, each making one wire of it.
pub fn closes_loop(nodes: &HashMap<u64, WireNode>, w: &WireNode) -> bool {
    let mut seen = HashSet::new();
    let mut stack: Vec<u64> = w.inputs.iter().flatten().copied().collect();
    while let Some(u) = stack.pop() {
        if u == w.uid {
            return true;
        }
        if seen.insert(u) {
            if let Some(n) = nodes.get(&u) {
                stack.extend(n.inputs.iter().flatten().copied());
            }
        }
    }
    false
}

/// Gear Comp node from a received node; `index`: uid → position in the local graph.
pub fn node_from_wire(w: &WireNode, index: &HashMap<u64, usize>) -> Result<Node, serde_json::Error> {
    let mut n: Node = serde_json::from_value(serde_json::json!({
        "name": w.name, "kind": w.kind, "inputs": [], "params": w.params, "disabled": w.disabled,
        "pos": w.pos, "thumb": w.thumb, "hide_input": w.hide_input, "hide_mask": w.hide_mask, "uid": w.uid, "color": w.color, "mask_ch": w.mask_ch
    }))?;
    n.inputs = w.inputs.iter().map(|u| u.and_then(|u| index.get(&u).copied())).collect();
    n.inputs.resize(n.kind.input_names().len(), None);
    Ok(n)
}

/// Shots: Read uid → uids of everything below it (Read included).
pub fn shots(nodes: &HashMap<u64, WireNode>) -> HashMap<u64, HashSet<u64>> {
    let mut down: HashMap<u64, Vec<u64>> = HashMap::new();
    for w in nodes.values() {
        for i in w.inputs.iter().flatten() {
            down.entry(*i).or_default().push(w.uid);
        }
    }
    let mut out = HashMap::new();
    for r in nodes.values().filter(|w| w.is_read()) {
        let mut set = HashSet::new();
        let mut stack = vec![r.uid];
        while let Some(u) = stack.pop() {
            if set.insert(u) {
                if let Some(ds) = down.get(&u) {
                    stack.extend(ds.iter().copied());
                }
            }
        }
        out.insert(r.uid, set);
    }
    out
}

/// Shots that contain a node.
pub fn shots_of(uid: u64, shots: &HashMap<u64, HashSet<u64>>) -> Vec<u64> {
    let mut v: Vec<u64> = shots.iter().filter(|(_, m)| m.contains(&uid)).map(|(r, _)| *r).collect();
    v.sort();
    v
}

/// Lock: a shot (key = Read uid) or a node outside any shot (key = its uid).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lock {
    pub key: u64,
    pub owner: String,
    pub shot: bool,
    /// Taken at (Unix seconds), last change.
    pub since: u64,
    pub touched: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct User {
    pub name: String,
    pub online: bool,
    pub master: bool,
    pub last_seen: u64,
}

/// Who blocks a node for `me` (owners of the shots containing it, or of the node lock).
pub fn blockers(uid: u64, me: &str, shots: &HashMap<u64, HashSet<u64>>, locks: &HashMap<u64, Lock>) -> Vec<Lock> {
    let mut v: Vec<Lock> = shots_of(uid, shots).iter().filter_map(|r| locks.get(r)).filter(|l| l.owner != me).cloned().collect();
    if let Some(l) = locks.get(&uid) {
        if !l.shot && l.owner != me {
            v.push(l.clone());
        }
    }
    v
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Upsert(WireNode),
    Delete(u64),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ClientMsg {
    /// `seed`: the first arrival's scene if the server has none. `key`: the session code the
    /// server printed (the join code, or the master code for the master's rights).
    Hello {
        user: String,
        seed: Option<Vec<WireNode>>,
        notes: Vec<StickyNote>,
        #[serde(default)]
        key: String,
    },
    Ops { ops: Vec<Op> },
    Notes { notes: Vec<StickyNote> },
    Release { key: u64 },
    ReleaseAll,
    Request { key: u64 },
    Answer { key: u64, to: String, accept: bool },
    /// Take back the shot of a disconnected owner.
    Take { key: u64 },
    /// Master user: force.
    Force { key: u64 },
    Publish,
    Ping,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ServerMsg {
    Welcome { you: String, master: bool, scene: String, nodes: Vec<WireNode>, notes: Vec<StickyNote>, locks: Vec<Lock>, users: Vec<User> },
    Ops { from: String, ops: Vec<Op> },
    Notes { from: String, notes: Vec<StickyNote> },
    Locks { locks: Vec<Lock> },
    Users { users: Vec<User> },
    /// Someone requests one of your shots.
    Request { key: u64, from: String },
    Notice { text: String },
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Session log (diagnostics): console and `%LOCALAPPDATA%/GearComp/corpo.log`.
pub fn trace(msg: &str) {
    use std::io::Write as _;
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let line = format!("{t:.3} {msg}");
    eprintln!("{line}");
    let dir = adam_core::platform::data_dir();
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("corpo.log")) {
        let _ = writeln!(f, "{line}");
    }
}

/// JSON line of a message.
pub fn encode<T: Serialize>(m: &T) -> String {
    let mut s = match serde_json::to_string(m) {
        Ok(s) => s,
        Err(e) => {
            trace(&format!("message cannot be sent: {e}"));
            String::new()
        }
    };
    s.push('\n');
    s
}

/// A workstation sends `Ping` when it has sent nothing for this long, so the server can tell a
/// silent workstation from one that vanished (`server::IDLE_TIMEOUT`).
pub const PING_EVERY: std::time::Duration = if cfg!(test) { std::time::Duration::from_millis(300) } else { std::time::Duration::from_secs(15) };

/// What the sending thread is given: a message, or a request to say when all that came before it is written.
enum Outgoing {
    Msg(ClientMsg),
    Flush(Sender<()>),
}

/// Workstation connection to the server: one thread reads messages, another sends them.
pub struct Client {
    tx: Sender<Outgoing>,
    rx: Receiver<ServerMsg>,
    pub user: String,
    pub addr: String,
}

impl Client {
    pub fn connect(addr: &str, user: &str, key: &str, seed: Option<Vec<WireNode>>, notes: Vec<StickyNote>) -> anyhow::Result<Client> {
        let addr_full = if addr.contains(':') { addr.to_string() } else { format!("{addr}:{DEFAULT_PORT}") };
        // short timeout: an unreachable server (firewall) does not freeze Gear Comp for 20 seconds
        use std::net::ToSocketAddrs;
        let sock = addr_full.to_socket_addrs()?.next().ok_or_else(|| anyhow::anyhow!("unknown address {addr_full}"))?;
        let stream = TcpStream::connect_timeout(&sock, std::time::Duration::from_secs(4)).map_err(|e| anyhow::anyhow!("server {addr_full} unreachable: {e}"))?;
        trace(&format!("connected to {addr_full} ({user})"));
        stream.set_nodelay(true).ok();
        let mut writer = stream.try_clone()?;
        let (tx, wrx) = channel::<Outgoing>();
        let (stx, rx) = channel::<ServerMsg>();
        std::thread::spawn(move || loop {
            let m = match wrx.recv_timeout(PING_EVERY) {
                Ok(Outgoing::Msg(m)) => m,
                Ok(Outgoing::Flush(ack)) => {
                    let _ = ack.send(());
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => ClientMsg::Ping,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            };
            if writer.write_all(encode(&m).as_bytes()).is_err() {
                // the reading thread ends too, and says the connection is lost
                let _ = writer.shutdown(std::net::Shutdown::Both);
                break;
            }
        });
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stream);
            while let Ok(Some(line)) = read_line_capped(&mut reader) {
                match serde_json::from_str::<ServerMsg>(&line) {
                    Ok(m) => {
                        if stx.send(m).is_err() {
                            break;
                        }
                    }
                    Err(e) => trace(&format!("unreadable message from the server ({} bytes): {e}", line.len())),
                }
            }
            let _ = stx.send(ServerMsg::Notice { text: "connection to the server lost".into() });
        });
        let c = Client { tx, rx, user: user.to_string(), addr: addr_full };
        c.send(ClientMsg::Hello { user: user.to_string(), seed, notes, key: key.to_string() });
        Ok(c)
    }

    pub fn send(&self, m: ClientMsg) {
        let _ = self.tx.send(Outgoing::Msg(m));
    }

    /// Waits, at most `timeout`, until everything sent so far has been written to the connection
    /// (before the program exits). Returns false if it was not (connection stalled or lost).
    pub fn flush(&self, timeout: std::time::Duration) -> bool {
        let (ack, done) = channel::<()>();
        if self.tx.send(Outgoing::Flush(ack)).is_err() {
            return false;
        }
        done.recv_timeout(timeout).is_ok()
    }

    /// Messages received since the last call.
    pub fn poll(&self) -> Vec<ServerMsg> {
        self.rx.try_iter().collect()
    }
}

/// Path of the next version: …_v22… → …_v23… (zeros kept), otherwise _v001 appended.
pub fn next_version_path(scene: &std::path::Path) -> std::path::PathBuf {
    let scene = adam_core::scene::renewed(scene);
    let dir = scene.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let name = scene.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let bytes: Vec<char> = name.chars().collect();
    // last "v" followed by digits
    let mut best: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < bytes.len() {
        if (bytes[i] == 'v' || bytes[i] == 'V') && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            best = Some((i + 1, j));
            i = j;
        } else {
            i += 1;
        }
    }
    match best {
        Some((a, b)) => {
            let digits: String = bytes[a..b].iter().collect();
            let n: u64 = digits.parse().unwrap_or(0) + 1;
            let w = digits.len();
            let new: String = bytes[..a].iter().collect::<String>() + &format!("{n:0w$}") + &bytes[b..].iter().collect::<String>();
            dir.join(new)
        }
        None => {
            let (stem, ext) = match name.find('.') {
                Some(k) => (&name[..k], &name[k..]),
                None => (name.as_str(), ""),
            };
            dir.join(format!("{stem}_v001{ext}"))
        }
    }
}

/// User name of the Windows session.
pub fn default_user() -> String {
    std::env::var("USERNAME").or_else(|_| std::env::var("USER")).unwrap_or_else(|_| "user".into())
}

/// Session marker next to a scene: (connected users) if it is recent (< 30 s).
pub fn session_marker(scene: &std::path::Path) -> Option<Vec<String>> {
    let p = marker_path(scene);
    let text = std::fs::read_to_string(&p).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let t = v.get("updated")?.as_u64()?;
    if now().saturating_sub(t) > 30 {
        return None;
    }
    Some(v.get("users")?.as_array()?.iter().filter_map(|u| u.as_str().map(String::from)).collect())
}

pub fn marker_path(scene: &std::path::Path) -> std::path::PathBuf {
    let mut s = scene.as_os_str().to_owned();
    s.push(".session");
    std::path::PathBuf::from(s)
}

/// Longest message line read from the network (a whole scene fits, a flood does not).
pub const MAX_LINE: usize = 64 << 20;

/// Reads one line (without its end) of at most `MAX_LINE` bytes: None at the end of the stream;
/// an error past the limit, so a peer cannot fill this computer's memory.
pub fn read_line_capped<R: BufRead>(r: &mut R) -> std::io::Result<Option<String>> {
    let mut buf = Vec::new();
    let n = r.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.last() != Some(&b'\n') && buf.len() > MAX_LINE {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "message line too long"));
    }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    String::from_utf8(buf).map(Some).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// The session's codes: `join` lets a workstation in, `master` also gives that connection the
/// master's rights (taking any shot back). The server makes them at start unless given.
#[derive(Clone, Debug)]
pub struct Keys {
    pub join: String,
    pub master: String,
}

impl Keys {
    /// Two new random codes.
    pub fn new() -> Keys {
        Keys { join: new_code(), master: new_code() }
    }
}

impl Default for Keys {
    fn default() -> Keys {
        Keys::new()
    }
}

/// A session code: 12 characters without look-alikes (O/0, I/1), about 60 random bits, written
/// in three groups of four.
pub fn new_code() -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    let mut r = adam_engine::bridge::rand_u128();
    let mut s = String::new();
    for i in 0..12 {
        if i > 0 && i % 4 == 0 {
            s.push('-');
        }
        s.push(ALPHABET[(r % 32) as usize] as char);
        r /= 32;
    }
    s
}

/// The code a person typed equals `code` (case, spaces and dashes ignored), compared in a time
/// that does not depend on where they differ.
pub fn same_code(given: &str, code: &str) -> bool {
    let norm = |s: &str| s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_uppercase()).collect::<String>();
    let (a, b) = (norm(given), norm(code));
    !b.is_empty() && a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes() {
        let k = Keys::new();
        assert_eq!(k.join.len(), 14);
        assert_ne!(k.join, k.master);
        assert!(same_code(&k.join.to_lowercase().replace('-', " "), &k.join), "typed in lower case with spaces");
        assert!(!same_code("", &k.join));
        assert!(!same_code(&k.master, &k.join));
        assert!(!same_code("anything", ""), "an empty code never matches");
    }

    #[test]
    fn a_node_with_a_number_too_large_for_32_bits_does_not_panic() {
        let mut g = Graph::default();
        let c = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let ok = wire_node(&g, c).unwrap();
        assert!(ok.is_valid());
        // as it arrives from the network: 1e39 does not fit in an f32
        let mut v = serde_json::to_value(&ok).unwrap();
        v["params"][0] = serde_json::json!(1e39);
        let bad: WireNode = serde_json::from_value(v).unwrap();
        assert!(!bad.is_valid());
        assert!(node_from_wire(&bad, &HashMap::new()).is_err());
        // the session graph drops that node and keeps the other
        let mut nodes = HashMap::new();
        nodes.insert(ok.uid, ok.clone());
        let mut bad2 = bad.clone();
        bad2.uid = ok.uid + 1;
        nodes.insert(bad2.uid, bad2);
        let back = graph_from_wire(&nodes, &[]);
        assert_eq!(back.ids().count(), 1);
    }

    #[test]
    fn flush_returns_once_the_messages_are_written() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let c = Client::connect(&addr, "me", "k", None, vec![]).unwrap();
        let (s, _) = l.accept().unwrap();
        c.send(ClientMsg::ReleaseAll);
        assert!(c.flush(std::time::Duration::from_secs(5)));
        let mut r = BufReader::new(s);
        let hello = read_line_capped(&mut r).unwrap().unwrap();
        assert!(hello.contains("Hello"), "{hello}");
        let rel = read_line_capped(&mut r).unwrap().unwrap();
        assert!(rel.contains("ReleaseAll"), "{rel}");
    }

    #[test]
    fn long_lines_are_refused() {
        let mut ok = std::io::Cursor::new(b"{\"a\":1}\r\nnext\n".to_vec());
        assert_eq!(read_line_capped(&mut ok).unwrap().as_deref(), Some("{\"a\":1}"));
        assert_eq!(read_line_capped(&mut ok).unwrap().as_deref(), Some("next"));
        assert_eq!(read_line_capped(&mut ok).unwrap(), None);
        let mut flood = std::io::Cursor::new(vec![b'x'; MAX_LINE + 10]);
        assert!(read_line_capped(&mut flood).is_err());
    }

    #[test]
    fn versions() {
        let p = next_version_path(std::path::Path::new("X:/a/seq_SHB_v22.adam"));
        assert_eq!(p.file_name().unwrap(), "seq_SHB_v23.gcomp");
        let p = next_version_path(std::path::Path::new("X:/a/seq_SHB_v009.adam.ron"));
        assert_eq!(p.file_name().unwrap(), "seq_SHB_v010.gcomp");
        let p = next_version_path(std::path::Path::new("X:/a/scene.adam"));
        assert_eq!(p.file_name().unwrap(), "scene_v001.gcomp");
        assert_eq!(next_version_path(std::path::Path::new("scene")).file_name().unwrap(), "scene_v001.gcomp");
        assert_eq!(next_version_path(std::path::Path::new("s_v01.GCOMP")).file_name().unwrap(), "s_v02.gcomp");
    }

    #[test]
    fn aller_retour_et_shots() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(3, "X:/a.exr"), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::Grade, vec![Some(r)], [0.0, 80.0]);
        let c = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [200.0, 0.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![Some(c), Some(gr)], [0.0, 160.0]);
        let w = wire_graph(&g);
        let back = graph_from_wire(&w, &[]);
        assert_eq!(wire_graph(&back), w);
        let sh = shots(&w);
        let ru = g.get(r).unwrap().uid;
        assert!(sh[&ru].contains(&g.get(m).unwrap().uid));
        assert!(!sh[&ru].contains(&g.get(c).unwrap().uid));
    }

    #[test]
    fn a_session_with_a_loop_gives_a_graph_without_it() {
        // two Constants reading each other through a Merge each: one wire made on each of two workstations
        let mut g = Graph::default();
        let a = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let b = g.add("Constant2", NodeKind::Constant(Box::default()), vec![], [200.0, 0.0]);
        let ma = g.add("Merge1", NodeKind::Merge, vec![Some(a), None], [0.0, 80.0]);
        let mb = g.add("Merge2", NodeKind::Merge, vec![Some(b), Some(ma)], [200.0, 80.0]);
        let mut w = wire_graph(&g);
        let (ua, ub) = (g.get(ma).unwrap().uid, g.get(mb).unwrap().uid);
        // Merge1 reading Merge2 closes the loop; reading Constant2 does not
        let mut close = w[&ua].clone();
        close.inputs[1] = Some(ub);
        assert!(closes_loop(&w, &close));
        let mut open = w[&ua].clone();
        open.inputs[1] = Some(g.get(b).unwrap().uid);
        assert!(!closes_loop(&w, &open));
        assert!(w.values().all(|n| !closes_loop(&w, n)));
        // a node reading itself
        let mut own = w[&ua].clone();
        own.inputs[1] = Some(ua);
        assert!(closes_loop(&w, &own));
        // the graph made of a session holding it has no loop left: one wire of it emptied
        w.insert(ua, close);
        let mut back = graph_from_wire(&w, &[]);
        assert!(back.cut_loops().is_empty());
        let top = back.ids().find(|&i| back.get(i).unwrap().uid == ub).unwrap();
        let _ = back.layers(top, &[]);
    }
}
