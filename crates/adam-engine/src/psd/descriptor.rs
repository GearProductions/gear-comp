//! The action descriptors some layer blocks hold (a fill layer's gradient, …): read into a tree of
//! values, and written back from one.

/// A descriptor value.
#[derive(Clone, Debug, PartialEq)]
pub enum DVal {
    /// An object: its class and its items, in order.
    Obj(String, Vec<(String, DVal)>),
    List(Vec<DVal>),
    Doub(f64),
    /// A value with its unit ("#Ang", "#Prc", "#Pxl"…).
    Unit(String, f64),
    Long(i32),
    Bool(bool),
    /// An enumerated value: its type and the value.
    Enum(String, String),
    Text(String),
}

impl DVal {
    /// The item `key` of an object.
    pub fn get(&self, key: &str) -> Option<&DVal> {
        match self {
            DVal::Obj(_, items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// A number, whatever its kind.
    pub fn num(&self) -> Option<f64> {
        match self {
            DVal::Doub(v) | DVal::Unit(_, v) => Some(*v),
            DVal::Long(v) => Some(*v as f64),
            _ => None,
        }
    }
}

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
    /// Values open around the one being read.
    depth: u32,
}

/// The deepest a value may sit. A damaged file's lists in lists (8 bytes a level) went down
/// until the stack ran out, and the program stopped; real descriptors nest a few levels.
const MAX_DEPTH: u32 = 64;

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.d.get(self.p..self.p + n)?;
        self.p += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    /// A key or class id: a length (0: four characters) then its characters.
    fn id(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        let n = if n == 0 { 4 } else { n };
        self.take(n).map(|b| String::from_utf8_lossy(b).into_owned())
    }
    fn unicode(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        let b = self.take(n * 2)?;
        let u: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).take_while(|&c| c != 0).collect();
        Some(String::from_utf16_lossy(&u))
    }
    fn f64(&mut self) -> Option<f64> {
        self.take(8).map(|b| f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn object(&mut self) -> Option<DVal> {
        let _name = self.unicode()?;
        let class = self.id()?;
        let n = self.u32()? as usize;
        let mut items = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            let key = self.id()?;
            let v = self.value()?;
            items.push((key, v));
        }
        Some(DVal::Obj(class, items))
    }
    fn value(&mut self) -> Option<DVal> {
        if self.depth >= MAX_DEPTH {
            return None;
        }
        self.depth += 1;
        let v = self.value_here();
        self.depth -= 1;
        v
    }
    fn value_here(&mut self) -> Option<DVal> {
        let t = self.take(4)?.to_vec();
        Some(match &t[..] {
            b"Objc" | b"GlbO" => self.object()?,
            b"VlLs" => {
                let n = self.u32()? as usize;
                let mut v = Vec::with_capacity(n.min(1024));
                for _ in 0..n {
                    v.push(self.value()?);
                }
                DVal::List(v)
            }
            b"doub" => DVal::Doub(self.f64()?),
            b"UntF" => {
                let u = String::from_utf8_lossy(self.take(4)?).into_owned();
                DVal::Unit(u, self.f64()?)
            }
            b"long" => DVal::Long(self.u32()? as i32),
            b"comp" => {
                let b = self.take(8)?;
                DVal::Long(i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as i32)
            }
            b"bool" => DVal::Bool(*self.take(1)?.first()? != 0),
            b"enum" => {
                let ty = self.id()?;
                DVal::Enum(ty, self.id()?)
            }
            b"TEXT" => DVal::Text(self.unicode()?),
            b"type" | b"GlbC" => {
                let _ = self.unicode()?;
                DVal::Text(self.id()?)
            }
            b"tdta" | b"alis" => {
                let n = self.u32()? as usize;
                self.take(n)?;
                DVal::Text(String::new())
            }
            _ => return None,
        })
    }
}

/// A block holding a descriptor (its version, 16, first): the descriptor.
pub fn parse(d: &[u8]) -> Option<DVal> {
    let mut r = Reader { d, p: 0, depth: 0 };
    if r.u32()? != 16 {
        return None;
    }
    r.object()
}

fn put_id(out: &mut Vec<u8>, id: &str) {
    let b = id.as_bytes();
    if b.len() == 4 {
        out.extend(0u32.to_be_bytes());
    } else {
        out.extend((b.len() as u32).to_be_bytes());
    }
    out.extend(b);
}

fn put_unicode(out: &mut Vec<u8>, s: &str) {
    let u: Vec<u16> = s.encode_utf16().chain([0]).collect();
    out.extend((u.len() as u32).to_be_bytes());
    for c in u {
        out.extend(c.to_be_bytes());
    }
}

fn put_object(out: &mut Vec<u8>, class: &str, items: &[(String, DVal)]) {
    put_unicode(out, "");
    put_id(out, class);
    out.extend((items.len() as u32).to_be_bytes());
    for (k, v) in items {
        put_id(out, k);
        put_value(out, v);
    }
}

fn put_value(out: &mut Vec<u8>, v: &DVal) {
    match v {
        DVal::Obj(class, items) => {
            out.extend(b"Objc");
            put_object(out, class, items);
        }
        DVal::List(l) => {
            out.extend(b"VlLs");
            out.extend((l.len() as u32).to_be_bytes());
            for x in l {
                put_value(out, x);
            }
        }
        DVal::Doub(x) => {
            out.extend(b"doub");
            out.extend(x.to_be_bytes());
        }
        DVal::Unit(u, x) => {
            out.extend(b"UntF");
            let mut ub = u.as_bytes().to_vec();
            ub.resize(4, b' ');
            out.extend(&ub);
            out.extend(x.to_be_bytes());
        }
        DVal::Long(x) => {
            out.extend(b"long");
            out.extend(x.to_be_bytes());
        }
        DVal::Bool(b) => {
            out.extend(b"bool");
            out.push(*b as u8);
        }
        DVal::Enum(t, e) => {
            out.extend(b"enum");
            put_id(out, t);
            put_id(out, e);
        }
        DVal::Text(s) => {
            out.extend(b"TEXT");
            put_unicode(out, s);
        }
    }
}

/// A block holding descriptor `obj` (an `Obj`), version 16 first.
pub fn encode(obj: &DVal) -> Vec<u8> {
    let mut out = 16u32.to_be_bytes().to_vec();
    if let DVal::Obj(class, items) = obj {
        put_object(&mut out, class, items);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let o = DVal::Obj(
            "null".into(),
            vec![
                ("Type".into(), DVal::Enum("GrdT".into(), "Rdl ".into())),
                ("Angl".into(), DVal::Unit("#Ang".into(), 30.0)),
                ("Grad".into(), DVal::Obj("Grdn".into(), vec![("Nm  ".into(), DVal::Text("Custom".into())), ("Clrs".into(), DVal::List(vec![DVal::Long(3), DVal::Bool(true)]))])),
                ("gradientsInterpolationMethod".into(), DVal::Doub(0.5)),
            ],
        );
        assert_eq!(parse(&encode(&o)), Some(o));
    }

    #[test]
    fn lists_nested_past_reason_are_refused_not_a_crash() {
        // a list in a list in a list…, a million deep: refused (it ran the stack out)
        let mut d = 16u32.to_be_bytes().to_vec();
        d.extend([0, 0, 0, 0, 0, 0, 0, 0, b'n', b'u', b'l', b'l', 0, 0, 0, 1, 0, 0, 0, 0, b'k', b'e', b'y', b' ']);
        for _ in 0..1_000_000 {
            d.extend(b"VlLs");
            d.extend(1u32.to_be_bytes());
        }
        d.extend(b"long");
        d.extend(7u32.to_be_bytes());
        assert_eq!(parse(&d), None);
        // a few levels still read
        let mut o = DVal::Long(7);
        for _ in 0..10 {
            o = DVal::List(vec![o]);
        }
        let o = DVal::Obj("null".into(), vec![("key ".into(), o)]);
        assert_eq!(parse(&encode(&o)), Some(o));
    }
}
