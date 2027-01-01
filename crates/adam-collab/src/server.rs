//! Adam Corpo server: the reference scene, shot locks, users.

use crate::*;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

/// Duration of a lock on a node outside any shot after the last change (seconds).
const FREE_LOCK_S: u64 = 20;

struct Conn {
    id: usize,
    user: String,
    tx: Sender<ServerMsg>,
    /// This connection gave the master code (rights follow the connection, never the name).
    master: bool,
}

/// Versions already on disk a publish steps over, at most, to find a free one.
const MAX_VERSION_SKIP: usize = 1000;

/// Most connections at once; more are closed at once (a flood of idle connections).
const MAX_CONNS: usize = 64;

/// Time a new connection has to send its whole Hello line.
const HELLO_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// A connection silent for this long after its Hello is dropped and its name freed: a workstation
/// that vanished without closing its socket (network cut, power cut, sleep) can join again under
/// its name. Workstations send `Ping` every `PING_EVERY`, well within it.
pub const IDLE_TIMEOUT: std::time::Duration = if cfg!(test) { std::time::Duration::from_secs(2) } else { std::time::Duration::from_secs(60) };

/// Connections that have not given a session code yet, at most: each may send one Hello line
/// (up to `MAX_LINE`, a seed scene) before it is checked.
const MAX_UNCHECKED: usize = 8;

/// A reader that fails once `until` has passed, each read waiting at most what remains: a peer
/// sending its Hello a byte at a time cannot hold the connection open.
struct Deadline {
    inner: TcpStream,
    /// None once the Hello is read: reads wait as long as needed.
    until: Option<std::time::Instant>,
}

impl std::io::Read for Deadline {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let Some(until) = self.until else { return self.inner.read(buf) };
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "Hello too slow"));
        }
        self.inner.set_read_timeout(Some(left))?;
        self.inner.read(buf)
    }
}

pub struct State {
    pub nodes: HashMap<u64, WireNode>,
    pub notes: Vec<StickyNote>,
    pub locks: HashMap<u64, Lock>,
    pub users: HashMap<String, User>,
    conns: Vec<Conn>,
    /// Messages kept for an absent user (shot taken back during their absence…).
    pending: HashMap<String, Vec<String>>,
    pub scene: PathBuf,
    /// The session codes (join, master).
    pub keys: Keys,
    dirty: bool,
    next_id: usize,
}

impl State {
    pub fn new(scene: PathBuf, keys: Keys) -> anyhow::Result<State> {
        // Keep existing extensionless sessions and their autosaves reachable.
        let scene =
            if scene.exists() || scene.with_added_extension("autosave").exists() { scene } else { adam_core::scene::with_default_extension(scene) };
        let auto = scene.with_added_extension("autosave");
        let mtime = |p: &std::path::Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        let from = if mtime(&auto).is_some() && mtime(&auto) > mtime(&scene) { auto } else { scene.clone() };
        // a scene that does not exist yet starts an empty session; one that exists and cannot be loaded
        // does not (the first autosave would overwrite it with an empty scene)
        let (nodes, notes) = match Graph::load(&from) {
            Ok(g) => (wire_graph(&g), g.notes.clone()),
            Err(_) if mtime(&from).is_none() => (HashMap::new(), Vec::new()),
            Err(e) => anyhow::bail!("cannot load {}: {e}", from.display()),
        };
        Ok(State { nodes, notes, locks: HashMap::new(), users: HashMap::new(), conns: Vec::new(), pending: HashMap::new(), scene, keys, dirty: false, next_id: 0 })
    }

    fn send_to(&self, user: &str, m: ServerMsg) {
        for c in self.conns.iter().filter(|c| c.user == user) {
            let _ = c.tx.send(m.clone());
        }
    }

    fn broadcast(&self, m: ServerMsg, except: Option<usize>) {
        for c in &self.conns {
            if Some(c.id) != except {
                let _ = c.tx.send(m.clone());
            }
        }
    }

    fn locks_msg(&self) -> ServerMsg {
        ServerMsg::Locks { locks: self.locks.values().cloned().collect() }
    }

    fn users_msg(&self) -> ServerMsg {
        let mut v: Vec<User> = self.users.values().cloned().collect();
        v.sort_by(|a, b| a.name.cmp(&b.name));
        ServerMsg::Users { users: v }
    }

    /// Notifies a user, right away or when they come back.
    fn notify(&mut self, user: &str, text: String) {
        if self.users.get(user).is_some_and(|u| u.online) {
            self.send_to(user, ServerMsg::Notice { text });
        } else {
            self.pending.entry(user.to_string()).or_default().push(text);
        }
    }

    /// Applies a user's changes; returns (accepted, corrections for them).
    pub fn apply_ops(&mut self, user: &str, ops: Vec<Op>) -> (Vec<Op>, Vec<Op>) {
        let t = now();
        let mut ok = Vec::new();
        let mut fix = Vec::new();
        // a node holding a number that is not finite is dropped on arrival
        let ops: Vec<Op> = ops.into_iter().filter(|op| !matches!(op, Op::Upsert(w) if !valid_or_trace(w))).collect();
        // a wire that closes a loop with the session's wires waits for the rest of the batch: a node moved
        // along its chain arrives as two changed wires in any order, and the first can close a loop with
        // the wire the second takes away. It is tried again as long as other changes of the batch go in
        let mut waiting = ops;
        loop {
            let before = waiting.len();
            let mut loops = Vec::new();
            for op in waiting {
                if matches!(&op, Op::Upsert(w) if closes_loop(&self.nodes, w)) {
                    loops.push(op);
                } else {
                    self.apply_op(user, t, op, &mut ok, &mut fix);
                }
            }
            if loops.is_empty() || loops.len() == before {
                // what still closes a loop with the session's other wires (each made by someone else):
                // refused, the author receives the session's version
                for op in loops {
                    let Op::Upsert(w) = op else { continue };
                    match self.nodes.get(&w.uid) {
                        Some(n) => fix.push(Op::Upsert(n.clone())),
                        None => fix.push(Op::Delete(w.uid)),
                    }
                }
                break;
            }
            waiting = loops;
        }
        (ok, fix)
    }

    /// One change of `apply_ops`, the locks checked and taken: accepted (`ok`) or sent back (`fix`).
    fn apply_op(&mut self, user: &str, t: u64, op: Op, ok: &mut Vec<Op>, fix: &mut Vec<Op>) {
        let uid = match &op {
            Op::Upsert(w) => w.uid,
            Op::Delete(u) => *u,
        };
        // affected shots: those of the current node, and for an added or reconnected node, those of
        // its new inputs
        let sh = shots(&self.nodes);
        let mut touched: Vec<u64> = shots_of(uid, &sh);
        if let Op::Upsert(w) = &op {
            for i in w.inputs.iter().flatten() {
                touched.extend(shots_of(*i, &sh));
            }
            if w.is_read() {
                touched.push(w.uid);
            }
        }
        touched.sort();
        touched.dedup();
        let blocked = touched.iter().any(|k| self.locks.get(k).is_some_and(|l| l.owner != user))
            || self.locks.get(&uid).is_some_and(|l| !l.shot && l.owner != user && t.saturating_sub(l.touched) < FREE_LOCK_S);
        if blocked {
            // the author receives the correct version
            match self.nodes.get(&uid) {
                Some(w) => fix.push(Op::Upsert(w.clone())),
                None => fix.push(Op::Delete(uid)),
            }
            return;
        }
        // locks: the touched shots become theirs; outside shots, short node lock
        for k in &touched {
            self.locks.entry(*k).or_insert(Lock { key: *k, owner: user.to_string(), shot: true, since: t, touched: t }).touched = t;
        }
        if touched.is_empty() {
            let l = self.locks.entry(uid).or_insert(Lock { key: uid, owner: user.to_string(), shot: false, since: t, touched: t });
            l.owner = user.to_string();
            l.touched = t;
        }
        match &op {
            Op::Upsert(w) => {
                self.nodes.insert(w.uid, w.clone());
            }
            Op::Delete(u) => {
                self.nodes.remove(u);
                if self.locks.get(u).is_some_and(|l| l.shot) {
                    self.locks.remove(u);
                }
            }
        }
        self.dirty = true;
        ok.push(op);
    }

    /// Expired locks on nodes outside shots.
    fn expire(&mut self) -> bool {
        let t = now();
        let before = self.locks.len();
        self.locks.retain(|_, l| l.shot || t.saturating_sub(l.touched) < FREE_LOCK_S);
        before != self.locks.len()
    }

    fn handle(&mut self, id: usize, m: ClientMsg) {
        let Some((user, is_master)) = self.conns.iter().find(|c| c.id == id).map(|c| (c.user.clone(), c.master)) else { return };
        match m {
            ClientMsg::Hello { .. } | ClientMsg::Ping => {}
            ClientMsg::Ops { ops } => {
                let (ok, fix) = self.apply_ops(&user, ops);
                if !ok.is_empty() {
                    self.broadcast(ServerMsg::Ops { from: user.clone(), ops: ok }, Some(id));
                    self.broadcast(self.locks_msg(), None);
                }
                if !fix.is_empty() {
                    let owner = fix.first().and_then(|op| {
                        let u = match op {
                            Op::Upsert(w) => w.uid,
                            Op::Delete(u) => *u,
                        };
                        blockers(u, &user, &shots(&self.nodes), &self.locks).first().map(|l| l.owner.clone())
                    });
                    self.send_to(&user, ServerMsg::Ops { from: "server".into(), ops: fix });
                    if let Some(o) = owner {
                        self.send_to(&user, ServerMsg::Notice { text: format!("shot locked by {o}: change cancelled (you can copy its nodes or ask for the shot)") });
                    }
                }
            }
            ClientMsg::Notes { notes } => {
                self.notes = notes.clone();
                self.dirty = true;
                self.broadcast(ServerMsg::Notes { from: user, notes }, Some(id));
            }
            ClientMsg::Release { key } => {
                if self.locks.get(&key).is_some_and(|l| l.owner == user) {
                    self.locks.remove(&key);
                    self.broadcast(self.locks_msg(), None);
                }
            }
            ClientMsg::ReleaseAll => {
                self.locks.retain(|_, l| l.owner != user);
                self.broadcast(self.locks_msg(), None);
            }
            ClientMsg::Request { key } => {
                if let Some(l) = self.locks.get(&key).cloned() {
                    if self.users.get(&l.owner).is_some_and(|u| u.online) {
                        self.send_to(&l.owner, ServerMsg::Request { key, from: user.clone() });
                        self.send_to(&user, ServerMsg::Notice { text: format!("request sent to {}", l.owner) });
                    } else {
                        self.send_to(&user, ServerMsg::Notice { text: format!("{} is disconnected: you can take the shot", l.owner) });
                    }
                }
            }
            ClientMsg::Answer { key, to, accept } => {
                if self.locks.get(&key).is_some_and(|l| l.owner == user) {
                    if accept {
                        let t = now();
                        self.locks.insert(key, Lock { key, owner: to.clone(), shot: true, since: t, touched: t });
                        self.broadcast(self.locks_msg(), None);
                        self.notify(&to, format!("{user} gave you the shot"));
                    } else {
                        self.notify(&to, format!("{user} keeps the shot"));
                    }
                }
            }
            ClientMsg::Take { key } => {
                if let Some(l) = self.locks.get(&key).cloned() {
                    let offline = !self.users.get(&l.owner).is_some_and(|u| u.online);
                    if offline || is_master {
                        let t = now();
                        self.locks.insert(key, Lock { key, owner: user.clone(), shot: true, since: t, touched: t });
                        self.broadcast(self.locks_msg(), None);
                        self.notify(&l.owner, format!("{user} took the shot back while you were away ({})", hm(t)));
                        eprintln!("{}: {user} takes over the shot of {} (disconnected)", hm(t), l.owner);
                    } else {
                        self.send_to(&user, ServerMsg::Notice { text: format!("{} is connected: ask them for the shot", l.owner) });
                    }
                }
            }
            ClientMsg::Force { key } => {
                if !is_master {
                    self.send_to(&user, ServerMsg::Notice { text: "reserved to the master user".into() });
                } else if let Some(l) = self.locks.get(&key).cloned() {
                    let t = now();
                    self.locks.insert(key, Lock { key, owner: user.clone(), shot: true, since: t, touched: t });
                    self.broadcast(self.locks_msg(), None);
                    self.notify(&l.owner, format!("{user} (master) took the shot back ({})", hm(t)));
                    eprintln!("{}: {user} (master) forces the shot of {}", hm(t), l.owner);
                }
            }
            ClientMsg::Publish => {
                // the next version not on disk yet: one already beside the scene (saved as a new
                // version on a workstation, published by an earlier session) is never written over
                let mut path = next_version_path(&self.scene);
                for _ in 0..MAX_VERSION_SKIP {
                    if adam_core::scene::taken(&path).is_none() {
                        break;
                    }
                    path = next_version_path(&path);
                }
                if let Some(there) = adam_core::scene::taken(&path) {
                    self.send_to(&user, ServerMsg::Notice { text: format!("cannot publish: {} already exists", there.display()) });
                    return;
                }
                let g = graph_from_wire(&self.nodes, &self.notes);
                match g.save(&path) {
                    Ok(()) => {
                        self.scene = path.clone();
                        self.broadcast(ServerMsg::Notice { text: format!("{user} published {}", path.display()) }, None);
                    }
                    Err(e) => self.send_to(&user, ServerMsg::Notice { text: format!("cannot publish: {e}") }),
                }
            }
        }
    }

    /// Continuous save (separate file, the published scene is not touched) and marker.
    fn autosave(&mut self) {
        if self.dirty {
            let g = graph_from_wire(&self.nodes, &self.notes);
            if g.save(&self.scene.with_added_extension("autosave")).is_ok() {
                self.dirty = false;
            }
        }
        let users: Vec<&str> = self.users.values().filter(|u| u.online).map(|u| u.name.as_str()).collect();
        let _ = std::fs::write(marker_path(&self.scene), serde_json::json!({ "updated": now(), "users": users }).to_string());
    }
}

/// Whether a received node can be used; says so on the log when not.
fn valid_or_trace(w: &WireNode) -> bool {
    let ok = w.is_valid();
    if !ok {
        eprintln!("node {} ({}) dropped: it holds a number that is not finite", w.uid, w.name);
    }
    ok
}

fn hm(t: u64) -> String {
    // approximate UTC time is enough for traces; local time is shown on the workstation side
    format!("{:02}:{:02}", (t / 3600) % 24, (t / 60) % 60)
}

/// Starts the server (blocking). `addr`: "0.0.0.0:7878". Reports the port actually opened to the
/// `on_ready` callback (tests: port 0). Only workstations giving one of `keys` get in.
pub fn run(addr: &str, scene: PathBuf, keys: Keys, on_ready: impl FnOnce(u16)) -> anyhow::Result<()> {
    // the scene first: a scene that cannot be loaded stops the server before anyone connects
    let state = Arc::new(Mutex::new(State::new(scene, keys)?));
    let listener = TcpListener::bind(addr)?;
    on_ready(listener.local_addr()?.port());
    // tick: short locks, save, marker
    {
        let st = state.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            let mut s = st.lock().unwrap_or_else(PoisonError::into_inner);
            if s.expire() {
                let m = s.locks_msg();
                s.broadcast(m, None);
            }
            s.autosave();
        });
    }
    let open = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let unchecked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if open.load(std::sync::atomic::Ordering::SeqCst) >= MAX_CONNS || unchecked.load(std::sync::atomic::Ordering::SeqCst) >= MAX_UNCHECKED {
            continue;
        }
        stream.set_nodelay(true).ok();
        let st = state.clone();
        let open = open.clone();
        let unchecked = unchecked.clone();
        open.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        unchecked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::spawn(move || {
            let _ = serve(st, stream, &unchecked);
            open.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        });
    }
    Ok(())
}

/// One connection. `unchecked` counts this one until its session code is checked (`run`).
fn serve(state: Arc<Mutex<State>>, stream: TcpStream, unchecked: &std::sync::atomic::AtomicUsize) -> anyhow::Result<()> {
    let mut checked = Some(unchecked);
    let r = serve_conn(state, stream, &mut checked);
    if let Some(u) = checked {
        u.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
    r
}

fn serve_conn(state: Arc<Mutex<State>>, stream: TcpStream, unchecked: &mut Option<&std::sync::atomic::AtomicUsize>) -> anyhow::Result<()> {
    let mut writer = stream.try_clone()?;
    // first message: Hello, with the session code (nothing is read or sent before it), whole
    // within a few seconds
    let mut reader = BufReader::new(Deadline { inner: stream, until: Some(std::time::Instant::now() + HELLO_TIMEOUT) });
    let first = read_line_capped(&mut reader)?.ok_or_else(|| anyhow::anyhow!("closed"))?;
    reader.get_mut().until = None;
    reader.get_ref().inner.set_read_timeout(Some(IDLE_TIMEOUT))?;
    let ClientMsg::Hello { user, seed, notes, key } = serde_json::from_str::<ClientMsg>(&first)? else { anyhow::bail!("Hello expected") };
    let keys = state.lock().unwrap_or_else(PoisonError::into_inner).keys.clone();
    let master = same_code(&key, &keys.master);
    if !master && !same_code(&key, &keys.join) {
        eprintln!("{}: {user} refused (wrong session code)", hm(now()));
        // a pause per wrong code slows a guesser a little; what protects the session is the
        // codes' ~60 random bits
        std::thread::sleep(std::time::Duration::from_secs(1));
        let _ = writer.write_all(encode(&ServerMsg::Notice { text: "wrong session code: ask the person who started the server".into() }).as_bytes());
        anyhow::bail!("wrong session code");
    }
    if let Some(u) = unchecked.take() {
        u.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
    let (tx, rx) = channel::<ServerMsg>();
    let id = {
        let mut s = state.lock().unwrap_or_else(PoisonError::into_inner);
        // one connection per name, checked and taken under the same lock (two arriving together
        // cannot both pass): a second one would share its locks and shots
        if s.conns.iter().any(|c| c.user.eq_ignore_ascii_case(&user)) {
            drop(s);
            eprintln!("{}: {user} refused (name already connected)", hm(now()));
            let _ = writer.write_all(encode(&ServerMsg::Notice { text: format!("the name {user} is already connected: choose another one") }).as_bytes());
            anyhow::bail!("name already connected");
        }
        let id = s.next_id;
        s.next_id += 1;
        if s.nodes.is_empty() {
            if let Some(seed) = seed {
                s.nodes = seed.into_iter().filter(valid_or_trace).map(|w| (w.uid, w)).collect();
                s.notes = notes;
                s.dirty = true;
            }
        }
        s.users.insert(user.clone(), User { name: user.clone(), online: true, master, last_seen: now() });
        s.conns.push(Conn { id, user: user.clone(), tx: tx.clone(), master });
        let welcome = ServerMsg::Welcome {
            you: user.clone(),
            master,
            scene: s.scene.to_string_lossy().to_string(),
            nodes: s.nodes.values().cloned().collect(),
            notes: s.notes.clone(),
            locks: s.locks.values().cloned().collect(),
            users: s.users.values().cloned().collect(),
        };
        let _ = tx.send(welcome);
        for text in s.pending.remove(&user).unwrap_or_default() {
            let _ = tx.send(ServerMsg::Notice { text });
        }
        let um = s.users_msg();
        s.broadcast(um, None);
        eprintln!("{}: {user} connected", hm(now()));
        id
    };
    std::thread::spawn(move || {
        for m in rx {
            if writer.write_all(encode(&m).as_bytes()).is_err() {
                // the read loop below ends at once instead of waiting for IDLE_TIMEOUT
                let _ = writer.shutdown(std::net::Shutdown::Both);
                break;
            }
        }
    });
    while let Ok(Some(line)) = read_line_capped(&mut reader) {
        let m = match serde_json::from_str::<ClientMsg>(&line) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("unreadable message ({} bytes): {e}", line.len());
                continue;
            }
        };
        let mut s = state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(u) = s.users.get_mut(&user) {
            u.last_seen = now();
        }
        s.handle(id, m);
    }
    // disconnection: the shots stay theirs; their short locks drop
    let mut s = state.lock().unwrap_or_else(PoisonError::into_inner);
    s.conns.retain(|c| c.id != id);
    let still = s.conns.iter().any(|c| c.user == user);
    if !still {
        if let Some(u) = s.users.get_mut(&user) {
            u.online = false;
            u.last_seen = now();
        }
        s.locks.retain(|_, l| l.shot || l.owner != user);
        let (um, lm) = (s.users_msg(), s.locks_msg());
        s.broadcast(um, None);
        s.broadcast(lm, None);
    }
    eprintln!("{}: {user} disconnected", hm(now()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(c: &Client, pred: impl Fn(&ServerMsg) -> bool) -> Option<ServerMsg> {
        for _ in 0..100 {
            for m in c.poll() {
                if pred(&m) {
                    return Some(m);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        None
    }

    #[test]
    fn deux_postes_un_shot() {
        let (ptx, prx) = channel();
        let keys = Keys::new();
        let keys2 = keys.clone();
        let dir = std::env::temp_dir().join(format!("adam_collab_{}", now()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = dir.join("test_v01.adam");
        std::thread::spawn(move || {
            let _ = run("127.0.0.1:0", scene, keys2, move |p| ptx.send(p).unwrap());
        });
        let port = prx.recv().unwrap();
        // starting scene: Read → Grade
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let gr = g.add("Grade1", NodeKind::Grade, vec![Some(r)], [0.0, 80.0]);
        let w = wire_graph(&g);
        // without the code, or with a made-up one: refused, nothing of the scene sent
        let x = Client::connect(&format!("127.0.0.1:{port}"), "ana", "", None, vec![]).unwrap();
        assert!(wait(&x, |m| matches!(m, ServerMsg::Notice { text } if text.contains("wrong session code"))).is_some());
        assert!(x.poll().iter().all(|m| !matches!(m, ServerMsg::Welcome { .. })));
        // the master's rights come from the master code, never from a name
        let a = Client::connect(&format!("127.0.0.1:{port}"), "ana", &keys.join, Some(w.values().cloned().collect()), vec![]).unwrap();
        let Some(ServerMsg::Welcome { master, .. }) = wait(&a, |m| matches!(m, ServerMsg::Welcome { .. })) else { panic!() };
        assert!(!master);
        let b = Client::connect(&format!("127.0.0.1:{port}"), "ben", &keys.master, None, vec![]).unwrap();
        let Some(ServerMsg::Welcome { nodes, master, .. }) = wait(&b, |m| matches!(m, ServerMsg::Welcome { .. })) else { panic!() };
        assert_eq!(nodes.len(), 2);
        assert!(master);
        // a name already connected is refused (it would share the master's rights and locks)
        let twin = Client::connect(&format!("127.0.0.1:{port}"), "Ben", &keys.join, None, vec![]).unwrap();
        assert!(wait(&twin, |m| matches!(m, ServerMsg::Notice { text } if text.contains("already connected"))).is_some());
        // Ana modifies the Grade: she takes the shot, Ben sees it
        let gu = g.get(gr).unwrap().uid;
        let mut wg = w[&gu].clone();
        wg.params[4] = 2.0;
        a.send(ClientMsg::Ops { ops: vec![Op::Upsert(wg.clone())] });
        let Some(ServerMsg::Ops { ops, .. }) = wait(&b, |m| matches!(m, ServerMsg::Ops { .. })) else { panic!("Ben sees nothing") };
        assert_eq!(ops, vec![Op::Upsert(wg.clone())]);
        // Ben tries to modify it: refused, he receives the correct version
        let mut wm = wg.clone();
        wm.params[4] = 9.0;
        b.send(ClientMsg::Ops { ops: vec![Op::Upsert(wm)] });
        let Some(ServerMsg::Ops { ops, from }) = wait(&b, |m| matches!(m, ServerMsg::Ops { from, .. } if from == "server")) else { panic!("no correction") };
        assert_eq!(from, "server");
        assert_eq!(ops, vec![Op::Upsert(wg)]);
        // Ben requests the shot, Ana accepts: Ben can modify
        let ru = g.get(r).unwrap().uid;
        b.send(ClientMsg::Request { key: ru });
        assert!(wait(&a, |m| matches!(m, ServerMsg::Request { .. })).is_some());
        a.send(ClientMsg::Answer { key: ru, to: "ben".into(), accept: true });
        let Some(ServerMsg::Locks { locks }) = wait(&b, |m| matches!(m, ServerMsg::Locks { locks } if locks.iter().any(|l| l.owner == "ben"))) else { panic!("shot not given") };
        assert!(locks.iter().any(|l| l.key == ru && l.owner == "ben"));
    }

    /// Publish writes the next version that is not on disk yet: a version already beside the
    /// scene (saved as a new version on a workstation, published by an earlier session) is kept,
    /// whatever its ending; the new file has Gear Comp's own.
    #[test]
    fn publish_never_writes_over_an_existing_version() {
        let (ptx, prx) = channel();
        let keys = Keys::new();
        let keys2 = keys.clone();
        let dir = std::env::temp_dir().join(format!("adam_collab_publish_{}", now()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = dir.join("shot_v01.adam");
        Graph::default().save(&scene).unwrap();
        std::fs::write(dir.join("shot_v02.adam"), "someone's own version").unwrap();
        std::thread::spawn(move || {
            let _ = run("127.0.0.1:0", scene, keys2, move |p| ptx.send(p).unwrap());
        });
        let port = prx.recv().unwrap();
        let a = Client::connect(&format!("127.0.0.1:{port}"), "station1", &keys.join, None, vec![]).unwrap();
        assert!(wait(&a, |m| matches!(m, ServerMsg::Welcome { .. })).is_some());
        a.send(ClientMsg::Publish);
        let Some(ServerMsg::Notice { text }) = wait(&a, |m| matches!(m, ServerMsg::Notice { text } if text.contains("publish"))) else { panic!("no answer") };
        assert!(text.contains("shot_v03.gcomp"), "{text}");
        assert_eq!(std::fs::read_to_string(dir.join("shot_v02.adam")).unwrap(), "someone's own version");
        assert!(Graph::load(&dir.join("shot_v03.gcomp")).is_ok());
        assert!(!dir.join("shot_v02.gcomp").exists() && !dir.join("shot_v03.adam").exists());
        // the next publish follows the one just written
        a.send(ClientMsg::Publish);
        let Some(ServerMsg::Notice { text }) = wait(&a, |m| matches!(m, ServerMsg::Notice { text } if text.contains("shot_v04"))) else { panic!("no second publish") };
        assert!(text.contains("published"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sessions_keep_autosaves_separate() {
        let dir = std::env::temp_dir().join(format!("adam_collab_autosaves_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, count) in [("shot.adam", 1), ("shot.gcomp", 2)] {
            let mut g = Graph::default();
            for i in 0..count {
                g.add(&format!("Blur{i}"), adam_engine::NodeKind::Blur, vec![None], [0.0, 0.0]);
            }
            let mut state = State::new(dir.join(name), Keys::new()).unwrap();
            state.nodes = wire_graph(&g);
            state.dirty = true;
            state.autosave();
            assert!(dir.join(name).with_added_extension("autosave").exists());
        }
        assert_eq!(State::new(dir.join("shot.adam"), Keys::new()).unwrap().nodes.len(), 1);
        let new = State::new(dir.join("shot"), Keys::new()).unwrap();
        assert_eq!(new.scene, dir.join("shot.gcomp"));
        assert_eq!(new.nodes.len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_scene_that_cannot_be_loaded_stops_the_server() {
        let dir = std::env::temp_dir().join(format!("adam_collab_badscene_{}", now()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = dir.join("broken_v01.adam");
        std::fs::write(&scene, "this is not a scene").unwrap();
        let e = State::new(scene.clone(), Keys::new()).err().expect("must refuse").to_string();
        assert!(e.contains("broken_v01.adam"), "{e}");
        assert!(run("127.0.0.1:0", scene, Keys::new(), |_| panic!("must not listen")).is_err());
        // a scene that does not exist yet is a new session
        assert!(State::new(dir.join("new_v01.adam"), Keys::new()).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_node_with_an_infinite_number_is_dropped_on_arrival() {
        let scene = std::env::temp_dir().join(format!("adam_collab_inf_{}", now())).join("none_v01.adam");
        let mut s = State::new(scene, Keys::new()).unwrap();
        let mut g = Graph::default();
        let c = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let mut w = wire_node(&g, c).unwrap();
        let mut v = serde_json::to_value(&w).unwrap();
        v["params"][3] = serde_json::json!(1e39);
        let bad: WireNode = serde_json::from_value(v).unwrap();
        let (ok, fix) = s.apply_ops("one", vec![Op::Upsert(bad)]);
        assert!(ok.is_empty() && fix.is_empty() && s.nodes.is_empty());
        w.params[3] = 2.0;
        let (ok, _) = s.apply_ops("one", vec![Op::Upsert(w)]);
        assert_eq!(ok.len(), 1);
        // a poisoned lock does not stop the others
        let st = Arc::new(Mutex::new(0));
        let st2 = st.clone();
        let _ = std::thread::spawn(move || {
            let _g = st2.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert!(*st.lock().unwrap_or_else(PoisonError::into_inner) == 0);
    }

    #[test]
    fn a_wire_that_closes_a_loop_is_refused() {
        let scene = std::env::temp_dir().join(format!("adam_collab_loop_{}", now())).join("none_v01.adam");
        let mut s = State::new(scene, Keys::new()).unwrap();
        let mut g = Graph::default();
        let a = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let ma = g.add("Merge1", NodeKind::Merge, vec![Some(a), None], [0.0, 80.0]);
        let mb = g.add("Merge2", NodeKind::Merge, vec![Some(a), None], [200.0, 80.0]);
        let w = wire_graph(&g);
        let (ua, ub) = (g.get(ma).unwrap().uid, g.get(mb).unwrap().uid);
        // each workstation made its own Merge (a node outside any shot is locked by whoever changes it)
        let (ok, fix) = s.apply_ops("one", w.values().filter(|n| n.uid != ub).cloned().map(Op::Upsert).collect());
        assert_eq!((ok.len(), fix.len()), (2, 0));
        let (ok, fix) = s.apply_ops("two", vec![Op::Upsert(w[&ub].clone())]);
        assert_eq!((ok.len(), fix.len()), (1, 0));
        // one workstation wires Merge2 into Merge1, another Merge1 into Merge2
        let mut wa = w[&ua].clone();
        wa.inputs[1] = Some(ub);
        let (ok, fix) = s.apply_ops("one", vec![Op::Upsert(wa.clone())]);
        assert_eq!((ok.len(), fix.len()), (1, 0));
        let mut wb = w[&ub].clone();
        wb.inputs[1] = Some(ua);
        wb.params[0] = 0.5;
        let (ok, fix) = s.apply_ops("two", vec![Op::Upsert(wb)]);
        // the second one is refused: its author gets the session's Merge2 back
        assert!(ok.is_empty());
        assert_eq!(fix, vec![Op::Upsert(w[&ub].clone())]);
        assert_eq!(s.nodes[&ub], w[&ub]);
        assert_eq!(s.nodes[&ua], wa);
        let mut back = graph_from_wire(&s.nodes, &[]);
        assert!(back.cut_loops().is_empty());
    }

    #[test]
    fn a_node_moved_along_its_chain_is_accepted_in_any_order() {
        // Constant1 > Merge1 > Merge2 becomes Constant1 > Merge2 > Merge1 (Merge1 dropped on the wire
        // under Merge2): two wires change in one batch, and Merge1's new wire closes a loop until Merge2's is in
        for merge1_first in [true, false] {
            let scene = std::env::temp_dir().join(format!("adam_collab_move_{}", now())).join("none_v01.adam");
            let mut s = State::new(scene, Keys::new()).unwrap();
            let mut g = Graph::default();
            let c = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
            let ma = g.add("Merge1", NodeKind::Merge, vec![Some(c), None], [0.0, 80.0]);
            let mb = g.add("Merge2", NodeKind::Merge, vec![Some(ma), None], [0.0, 160.0]);
            let w = wire_graph(&g);
            let (uc, ua, ub) = (g.get(c).unwrap().uid, g.get(ma).unwrap().uid, g.get(mb).unwrap().uid);
            let (ok, fix) = s.apply_ops("one", w.values().cloned().map(Op::Upsert).collect());
            assert_eq!((ok.len(), fix.len()), (3, 0));
            let (mut wa, mut wb) = (w[&ua].clone(), w[&ub].clone());
            wa.inputs[0] = Some(ub);
            wb.inputs[0] = Some(uc);
            let mut ops = vec![Op::Upsert(wa.clone()), Op::Upsert(wb.clone())];
            if !merge1_first {
                ops.reverse();
            }
            let (ok, fix) = s.apply_ops("one", ops);
            assert_eq!((ok.len(), fix.len()), (2, 0), "Merge1 first: {merge1_first}");
            assert_eq!((&s.nodes[&ua], &s.nodes[&ub]), (&wa, &wb));
            // a batch that makes a loop by itself: the wire that closes it is refused, the other change kept
            let (mut back, mut other) = (wb.clone(), wa.clone());
            back.inputs[0] = Some(ua);
            other.params[0] = 0.5;
            let (ok, fix) = s.apply_ops("one", vec![Op::Upsert(back), Op::Upsert(other.clone())]);
            assert_eq!(ok, vec![Op::Upsert(other.clone())]);
            assert_eq!(fix, vec![Op::Upsert(wb.clone())]);
            assert_eq!((&s.nodes[&ua], &s.nodes[&ub]), (&other, &wb));
        }
    }

    /// A workstation that vanishes without closing its socket frees its name after
    /// `IDLE_TIMEOUT`; one that is only quiet stays connected thanks to its pings.
    #[test]
    fn a_vanished_workstation_can_join_again() {
        let (ptx, prx) = channel();
        let keys = Keys::new();
        let keys2 = keys.clone();
        let dir = std::env::temp_dir().join(format!("adam_collab_idle_{}", now()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = dir.join("test_v01.adam");
        std::thread::spawn(move || {
            let _ = run("127.0.0.1:0", scene, keys2, move |p| ptx.send(p).unwrap());
        });
        let port = prx.recv().unwrap();
        let addr = format!("127.0.0.1:{port}");
        // a quiet workstation, sending nothing itself
        let quiet = Client::connect(&addr, "ben", &keys.join, None, vec![]).unwrap();
        assert!(wait(&quiet, |m| matches!(m, ServerMsg::Welcome { .. })).is_some());
        // a workstation that says Hello, then nothing ever again, socket left open (no pings)
        let mut gone = TcpStream::connect(&addr).unwrap();
        let hello = ClientMsg::Hello { user: "ana".into(), seed: None, notes: vec![], key: keys.join.clone() };
        gone.write_all(encode(&hello).as_bytes()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let early = Client::connect(&addr, "ana", &keys.join, None, vec![]).unwrap();
        assert!(wait(&early, |m| matches!(m, ServerMsg::Notice { text } if text.contains("already connected"))).is_some());
        std::thread::sleep(IDLE_TIMEOUT + std::time::Duration::from_millis(800));
        let back = Client::connect(&addr, "ana", &keys.join, None, vec![]).unwrap();
        assert!(wait(&back, |m| matches!(m, ServerMsg::Welcome { .. })).is_some(), "the name stays taken");
        // the quiet one was not dropped: its name is still taken
        let twin = Client::connect(&addr, "ben", &keys.join, None, vec![]).unwrap();
        assert!(wait(&twin, |m| matches!(m, ServerMsg::Notice { text } if text.contains("already connected"))).is_some());
        drop(gone);
    }
}
