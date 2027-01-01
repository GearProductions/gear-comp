//! Property sets: the host's store behind every `OfxPropertySetHandle`, and the property suite
//! that plug-ins read and write them through.
//!
//! A property holds a list of values of one type (pointer, string, double, int). The store is
//! lenient: a plug-in may set a property the host did not create (it is created with the type of
//! the setter), and a number set through the other numeric type is converted. Strings handed to
//! a plug-in stay valid until that property changes, as the specification asks.

use crate::ffi::*;
use std::collections::HashMap;
use std::ffi::{c_char, c_double, c_int, c_void, CStr, CString};
use std::sync::Mutex;

/// The values of one property.
#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    Pointer(Vec<usize>),
    String(Vec<CString>),
    Double(Vec<f64>),
    Int(Vec<i32>),
}

impl Values {
    pub fn len(&self) -> usize {
        match self {
            Values::Pointer(v) => v.len(),
            Values::String(v) => v.len(),
            Values::Double(v) => v.len(),
            Values::Int(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values as JSON (strings, numbers; pointers as numbers).
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            Values::Pointer(v) => J::Array(v.iter().map(|p| J::from(*p as u64)).collect()),
            Values::String(v) => J::Array(v.iter().map(|s| J::from(s.to_string_lossy().into_owned())).collect()),
            Values::Double(v) => J::Array(v.iter().map(|d| serde_json::Number::from_f64(*d).map(J::Number).unwrap_or(J::Null)).collect()),
            Values::Int(v) => J::Array(v.iter().map(|i| J::from(*i)).collect()),
        }
    }
}

struct Prop {
    values: Values,
    /// What `propReset` brings back: the values the property had when it was created.
    default: Values,
}

/// Marks a live property set, to refuse a handle that is not one (`kOfxStatErrBadHandle`).
const MAGIC: u64 = 0x4f46_5850_524f_5053;

/// A property set. Its address is the handle given to plug-ins: it is always boxed and never
/// moved while plug-ins may hold it.
pub struct PropSet {
    magic: u64,
    props: Mutex<HashMap<String, Prop>>,
}

impl Default for PropSet {
    fn default() -> Self {
        PropSet { magic: MAGIC, props: Mutex::new(HashMap::new()) }
    }
}

impl Drop for PropSet {
    fn drop(&mut self) {
        self.magic = 0;
    }
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

impl PropSet {
    pub fn new() -> Box<PropSet> {
        Box::default()
    }

    /// The handle plug-ins get for this set.
    pub fn handle(&self) -> OfxPropertySetHandle {
        self as *const PropSet as OfxPropertySetHandle
    }

    /// The set behind a handle, or None for a null or foreign one.
    ///
    /// # Safety
    /// `h` must be null or a pointer the host handed out (a set still alive, or memory that can
    /// be read for the magic check).
    pub unsafe fn from_handle<'a>(h: OfxPropertySetHandle) -> Option<&'a PropSet> {
        if h.is_null() || (h as usize) % std::mem::align_of::<PropSet>() != 0 {
            return None;
        }
        let ps = &*(h as *const PropSet);
        (ps.magic == MAGIC).then_some(ps)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Prop>> {
        self.props.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Creates (or replaces) a property with its values, which are also its reset values.
    pub fn define(&self, name: &str, values: Values) {
        self.lock().insert(name.to_string(), Prop { default: values.clone(), values });
    }

    pub fn define_str(&self, name: &str, v: &[&str]) {
        self.define(name, Values::String(v.iter().map(|s| cstring(s)).collect()));
    }

    pub fn define_int(&self, name: &str, v: &[i32]) {
        self.define(name, Values::Int(v.to_vec()));
    }

    pub fn define_double(&self, name: &str, v: &[f64]) {
        self.define(name, Values::Double(v.to_vec()));
    }

    pub fn define_ptr(&self, name: &str, v: &[usize]) {
        self.define(name, Values::Pointer(v.to_vec()));
    }

    /// A copy of a property's values.
    pub fn get(&self, name: &str) -> Option<Values> {
        self.lock().get(name).map(|p| p.values.clone())
    }

    /// Every property's name and values (copies).
    pub fn all(&self) -> Vec<(String, Values)> {
        self.lock().iter().map(|(k, p)| (k.clone(), p.values.clone())).collect()
    }

    /// A copy of the whole set (a new set, new handle).
    pub fn duplicate(&self) -> Box<PropSet> {
        let out = PropSet::new();
        {
            let src = self.lock();
            let mut dst = out.lock();
            for (k, p) in src.iter() {
                dst.insert(k.clone(), Prop { values: p.values.clone(), default: p.default.clone() });
            }
        }
        out
    }

    pub fn get_strs(&self, name: &str) -> Vec<String> {
        match self.get(name) {
            Some(Values::String(v)) => v.iter().map(|s| s.to_string_lossy().into_owned()).collect(),
            _ => Vec::new(),
        }
    }

    pub fn get_str(&self, name: &str) -> Option<String> {
        self.get_strs(name).into_iter().next()
    }

    pub fn get_int(&self, name: &str) -> Option<i32> {
        match self.get(name)? {
            Values::Int(v) => v.first().copied(),
            Values::Double(v) => v.first().map(|d| *d as i32),
            _ => None,
        }
    }

    // ------------------------------------------------------------ what the suite does --

    /// Sets value `index` of `name` (growing the list as needed; creating the property with
    /// `fresh`'s type when it does not exist).
    fn set_at(&self, name: &str, index: c_int, fresh: Values) -> OfxStatus {
        if index < 0 {
            return kOfxStatErrBadIndex;
        }
        let i = index as usize;
        let mut props = self.lock();
        let prop = props.entry(name.to_string()).or_insert_with(|| Prop { values: empty_like(&fresh), default: empty_like(&fresh) });
        put(&mut prop.values, i, fresh)
    }

    /// Replaces the values of `name` with `fresh` (setN).
    fn set_all(&self, name: &str, fresh: Values) -> OfxStatus {
        let mut props = self.lock();
        match props.get_mut(name) {
            Some(prop) => {
                prop.values = convert_to(&prop.values, fresh);
            }
            None => {
                props.insert(name.to_string(), Prop { default: empty_like(&fresh), values: fresh });
            }
        }
        kOfxStatOK
    }

    fn with<R>(&self, name: &str, f: impl FnOnce(&Values) -> R) -> Result<R, OfxStatus> {
        let props = self.lock();
        props.get(name).map(|p| f(&p.values)).ok_or(kOfxStatErrUnknown)
    }
}

fn empty_like(v: &Values) -> Values {
    match v {
        Values::Pointer(_) => Values::Pointer(Vec::new()),
        Values::String(_) => Values::String(Vec::new()),
        Values::Double(_) => Values::Double(Vec::new()),
        Values::Int(_) => Values::Int(Vec::new()),
    }
}

/// `fresh` in the type of `existing` when both are numbers; otherwise `fresh` as it is (the
/// property takes the setter's type).
fn convert_to(existing: &Values, fresh: Values) -> Values {
    match (existing, fresh) {
        (Values::Double(_), Values::Int(v)) => Values::Double(v.into_iter().map(f64::from).collect()),
        (Values::Int(_), Values::Double(v)) => Values::Int(v.into_iter().map(|d| d.round() as i32).collect()),
        (_, f) => f,
    }
}

/// Puts the single value of `fresh` at `i` in `values`.
fn put(values: &mut Values, i: usize, fresh: Values) -> OfxStatus {
    let fresh = convert_to(values, fresh);
    if std::mem::discriminant(values) != std::mem::discriminant(&fresh) {
        // another type than the host gave it: the property takes the setter's type
        *values = empty_like(&fresh);
    }
    fn at<T: Clone>(v: &mut Vec<T>, i: usize, x: T, pad: T) {
        if v.len() <= i {
            v.resize(i + 1, pad);
        }
        v[i] = x;
    }
    match (values, fresh) {
        (Values::Pointer(v), Values::Pointer(mut f)) => at(v, i, f.remove(0), 0),
        (Values::String(v), Values::String(mut f)) => at(v, i, f.remove(0), CString::default()),
        (Values::Double(v), Values::Double(mut f)) => at(v, i, f.remove(0), 0.0),
        (Values::Int(v), Values::Int(mut f)) => at(v, i, f.remove(0), 0),
        _ => return kOfxStatErrValue,
    }
    kOfxStatOK
}

unsafe fn name_of<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        CStr::from_ptr(p).to_str().ok()
    }
}

/// The set and the property name of a suite call, or the status to return.
unsafe fn args<'a>(h: OfxPropertySetHandle, name: *const c_char) -> Result<(&'a PropSet, &'a str), OfxStatus> {
    let ps = PropSet::from_handle(h).ok_or(kOfxStatErrBadHandle)?;
    let name = name_of(name).ok_or(kOfxStatErrUnknown)?;
    Ok((ps, name))
}

macro_rules! tri {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(s) => return s,
        }
    };
}

unsafe extern "C" fn prop_set_pointer(h: OfxPropertySetHandle, name: *const c_char, index: c_int, value: *mut c_void) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    ps.set_at(name, index, Values::Pointer(vec![value as usize]))
}

unsafe extern "C" fn prop_set_string(h: OfxPropertySetHandle, name: *const c_char, index: c_int, value: *const c_char) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    let v = if value.is_null() { CString::default() } else { CStr::from_ptr(value).to_owned() };
    ps.set_at(name, index, Values::String(vec![v]))
}

unsafe extern "C" fn prop_set_double(h: OfxPropertySetHandle, name: *const c_char, index: c_int, value: c_double) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    ps.set_at(name, index, Values::Double(vec![value]))
}

unsafe extern "C" fn prop_set_int(h: OfxPropertySetHandle, name: *const c_char, index: c_int, value: c_int) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    ps.set_at(name, index, Values::Int(vec![value]))
}

unsafe fn slice<'a, T>(p: *const T, count: c_int) -> Result<&'a [T], OfxStatus> {
    if count < 0 {
        return Err(kOfxStatErrBadIndex);
    }
    if count == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(kOfxStatErrValue);
    }
    Ok(std::slice::from_raw_parts(p, count as usize))
}

unsafe extern "C" fn prop_set_pointer_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, value: *const *mut c_void) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    let v = tri!(slice(value, count));
    ps.set_all(name, Values::Pointer(v.iter().map(|p| *p as usize).collect()))
}

unsafe extern "C" fn prop_set_string_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, value: *const *const c_char) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    let v = tri!(slice(value, count));
    ps.set_all(name, Values::String(v.iter().map(|s| if s.is_null() { CString::default() } else { CStr::from_ptr(*s).to_owned() }).collect()))
}

unsafe extern "C" fn prop_set_double_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, value: *const c_double) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    let v = tri!(slice(value, count));
    ps.set_all(name, Values::Double(v.to_vec()))
}

unsafe extern "C" fn prop_set_int_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, value: *const c_int) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    let v = tri!(slice(value, count));
    ps.set_all(name, Values::Int(v.to_vec()))
}

/// Value `index` of a property, through `pick` (None: the property has another type).
unsafe fn get_one<T>(
    h: OfxPropertySetHandle,
    name: *const c_char,
    index: c_int,
    out: *mut T,
    pick: impl FnOnce(&Values, usize) -> Option<Option<T>>,
) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    if out.is_null() {
        return kOfxStatErrValue;
    }
    if index < 0 {
        return kOfxStatErrBadIndex;
    }
    match ps.with(name, |v| pick(v, index as usize)) {
        Err(s) => s,
        Ok(None) => kOfxStatErrValue,
        Ok(Some(None)) => kOfxStatErrBadIndex,
        Ok(Some(Some(x))) => {
            *out = x;
            kOfxStatOK
        }
    }
}

unsafe extern "C" fn prop_get_pointer(h: OfxPropertySetHandle, name: *const c_char, index: c_int, out: *mut *mut c_void) -> OfxStatus {
    get_one(h, name, index, out, |v, i| match v {
        Values::Pointer(v) => Some(v.get(i).map(|p| *p as *mut c_void)),
        _ => None,
    })
}

unsafe extern "C" fn prop_get_string(h: OfxPropertySetHandle, name: *const c_char, index: c_int, out: *mut *mut c_char) -> OfxStatus {
    get_one(h, name, index, out, |v, i| match v {
        Values::String(v) => Some(v.get(i).map(|s| s.as_ptr() as *mut c_char)),
        _ => None,
    })
}

unsafe extern "C" fn prop_get_double(h: OfxPropertySetHandle, name: *const c_char, index: c_int, out: *mut c_double) -> OfxStatus {
    get_one(h, name, index, out, |v, i| match v {
        Values::Double(v) => Some(v.get(i).copied()),
        Values::Int(v) => Some(v.get(i).map(|x| *x as f64)),
        _ => None,
    })
}

unsafe extern "C" fn prop_get_int(h: OfxPropertySetHandle, name: *const c_char, index: c_int, out: *mut c_int) -> OfxStatus {
    get_one(h, name, index, out, |v, i| match v {
        Values::Int(v) => Some(v.get(i).copied()),
        Values::Double(v) => Some(v.get(i).map(|x| x.round() as i32)),
        _ => None,
    })
}

/// The first `count` values of a property into `out`.
unsafe fn get_n<T>(
    h: OfxPropertySetHandle,
    name: *const c_char,
    count: c_int,
    out: *mut T,
    pick: impl Fn(&Values, usize) -> Option<Option<T>>,
) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    if count < 0 {
        return kOfxStatErrBadIndex;
    }
    if count > 0 && out.is_null() {
        return kOfxStatErrValue;
    }
    let r = ps.with(name, |v| {
        let mut got = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            match pick(v, i) {
                None => return Err(kOfxStatErrValue),
                Some(None) => return Err(kOfxStatErrBadIndex),
                Some(Some(x)) => got.push(x),
            }
        }
        Ok(got)
    });
    match r {
        Err(s) | Ok(Err(s)) => s,
        Ok(Ok(got)) => {
            for (i, x) in got.into_iter().enumerate() {
                *out.add(i) = x;
            }
            kOfxStatOK
        }
    }
}

unsafe extern "C" fn prop_get_pointer_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, out: *mut *mut c_void) -> OfxStatus {
    get_n(h, name, count, out, |v, i| match v {
        Values::Pointer(v) => Some(v.get(i).map(|p| *p as *mut c_void)),
        _ => None,
    })
}

unsafe extern "C" fn prop_get_string_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, out: *mut *mut c_char) -> OfxStatus {
    get_n(h, name, count, out, |v, i| match v {
        Values::String(v) => Some(v.get(i).map(|s| s.as_ptr() as *mut c_char)),
        _ => None,
    })
}

unsafe extern "C" fn prop_get_double_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, out: *mut c_double) -> OfxStatus {
    get_n(h, name, count, out, |v, i| match v {
        Values::Double(v) => Some(v.get(i).copied()),
        Values::Int(v) => Some(v.get(i).map(|x| *x as f64)),
        _ => None,
    })
}

unsafe extern "C" fn prop_get_int_n(h: OfxPropertySetHandle, name: *const c_char, count: c_int, out: *mut c_int) -> OfxStatus {
    get_n(h, name, count, out, |v, i| match v {
        Values::Int(v) => Some(v.get(i).copied()),
        Values::Double(v) => Some(v.get(i).map(|x| x.round() as i32)),
        _ => None,
    })
}

unsafe extern "C" fn prop_reset(h: OfxPropertySetHandle, name: *const c_char) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    let mut props = ps.lock();
    match props.get_mut(name) {
        Some(p) => {
            p.values = p.default.clone();
            kOfxStatOK
        }
        None => kOfxStatErrUnknown,
    }
}

unsafe extern "C" fn prop_get_dimension(h: OfxPropertySetHandle, name: *const c_char, count: *mut c_int) -> OfxStatus {
    let (ps, name) = tri!(args(h, name));
    if count.is_null() {
        return kOfxStatErrValue;
    }
    match ps.with(name, |v| v.len()) {
        Ok(n) => {
            *count = n as c_int;
            kOfxStatOK
        }
        Err(s) => s,
    }
}

/// The property suite (version 1).
pub static PROPERTY_SUITE: OfxPropertySuiteV1 = OfxPropertySuiteV1 {
    prop_set_pointer,
    prop_set_string,
    prop_set_double,
    prop_set_int,
    prop_set_pointer_n,
    prop_set_string_n,
    prop_set_double_n,
    prop_set_int_n,
    prop_get_pointer,
    prop_get_string,
    prop_get_double,
    prop_get_int,
    prop_get_pointer_n,
    prop_get_string_n,
    prop_get_double_n,
    prop_get_int_n,
    prop_reset,
    prop_get_dimension,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn c(s: &str) -> CString {
        CString::new(s).unwrap()
    }

    /// The suite reads and writes the store: strings stay readable, numbers convert between
    /// int and double, indices out of range and unknown names give their status codes.
    #[test]
    fn suite_round_trips() {
        let ps = PropSet::new();
        let h = ps.handle();
        let s = &PROPERTY_SUITE;
        unsafe {
            let n = c("OfxPropLabel");
            assert_eq!((s.prop_set_string)(h, n.as_ptr(), 0, c("Gain").as_ptr()), kOfxStatOK);
            let mut out: *mut c_char = std::ptr::null_mut();
            assert_eq!((s.prop_get_string)(h, n.as_ptr(), 0, &mut out), kOfxStatOK);
            assert_eq!(CStr::from_ptr(out).to_str().unwrap(), "Gain");
            assert_eq!((s.prop_get_string)(h, n.as_ptr(), 1, &mut out), kOfxStatErrBadIndex);
            let mut dim = 0;
            assert_eq!((s.prop_get_dimension)(h, n.as_ptr(), &mut dim), kOfxStatOK);
            assert_eq!(dim, 1);

            let d = c("OfxParamPropDefault");
            assert_eq!((s.prop_set_double_n)(h, d.as_ptr(), 4, [1.0, 0.5, 0.25, 1.0].as_ptr()), kOfxStatOK);
            let mut v = [0.0f64; 4];
            assert_eq!((s.prop_get_double_n)(h, d.as_ptr(), 4, v.as_mut_ptr()), kOfxStatOK);
            assert_eq!(v, [1.0, 0.5, 0.25, 1.0]);
            assert_eq!((s.prop_set_int)(h, d.as_ptr(), 1, 2), kOfxStatOK);
            let mut x = 0.0;
            assert_eq!((s.prop_get_double)(h, d.as_ptr(), 1, &mut x), kOfxStatOK);
            assert_eq!(x, 2.0);

            let mut i = 0;
            assert_eq!((s.prop_get_int)(h, c("Nope").as_ptr(), 0, &mut i), kOfxStatErrUnknown);
            assert_eq!((s.prop_get_int)(std::ptr::null_mut(), d.as_ptr(), 0, &mut i), kOfxStatErrBadHandle);
            assert_eq!((s.prop_get_pointer)(h, n.as_ptr(), 0, &mut std::ptr::null_mut()), kOfxStatErrValue);
        }
        ps.define_int("OfxImageEffectPropSupportsTiles", &[1]);
        unsafe {
            let t = c("OfxImageEffectPropSupportsTiles");
            assert_eq!((s.prop_set_int)(h, t.as_ptr(), 0, 0), kOfxStatOK);
            assert_eq!(ps.get_int("OfxImageEffectPropSupportsTiles"), Some(0));
            assert_eq!((s.prop_reset)(h, t.as_ptr()), kOfxStatOK);
        }
        assert_eq!(ps.get_int("OfxImageEffectPropSupportsTiles"), Some(1));
    }
}
