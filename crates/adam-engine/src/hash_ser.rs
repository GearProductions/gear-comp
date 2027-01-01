//! Feeds any serializable value into a hasher as raw bytes: much faster than hashing its
//! Debug text (no number formatting), and just as complete for the node settings.

use serde::ser::{self, Serialize, Serializer as _};
use std::fmt;

#[derive(Debug)]
pub struct Never;

impl fmt::Display for Never {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("hash")
    }
}

impl std::error::Error for Never {}

impl ser::Error for Never {
    fn custom<T: fmt::Display>(_: T) -> Self {
        Never
    }
}

/// Hashes `v` into `h` (type tags and lengths included, so neighbouring values cannot merge).
/// The bytes go through a buffer: one hasher update instead of thousands of tiny ones.
pub fn feed<T: Serialize + ?Sized>(h: &mut blake3::Hasher, v: &T) {
    thread_local! {
        static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    BUF.with(|b| {
        let mut b = b.borrow_mut();
        b.clear();
        let _ = v.serialize(&mut H(&mut b));
        h.update(&b);
    });
}

pub struct H<'a>(&'a mut Vec<u8>);

impl H<'_> {
    fn tag(&mut self, t: u8, bytes: &[u8]) {
        self.0.push(t);
        self.0.extend_from_slice(bytes);
    }
    fn len(&mut self, t: u8, n: Option<usize>) {
        self.tag(t, &(n.map(|n| n as u64).unwrap_or(u64::MAX)).to_le_bytes());
    }
}

type R = Result<(), Never>;

impl<'a, 'b> ser::Serializer for &'a mut H<'b> {
    type Ok = ();
    type Error = Never;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_bool(self, v: bool) -> R {
        self.tag(1, &[v as u8]);
        Ok(())
    }
    fn serialize_i8(self, v: i8) -> R {
        self.serialize_i64(v as i64)
    }
    fn serialize_i16(self, v: i16) -> R {
        self.serialize_i64(v as i64)
    }
    fn serialize_i32(self, v: i32) -> R {
        self.serialize_i64(v as i64)
    }
    fn serialize_i64(self, v: i64) -> R {
        self.tag(2, &v.to_le_bytes());
        Ok(())
    }
    fn serialize_u8(self, v: u8) -> R {
        self.serialize_u64(v as u64)
    }
    fn serialize_u16(self, v: u16) -> R {
        self.serialize_u64(v as u64)
    }
    fn serialize_u32(self, v: u32) -> R {
        self.serialize_u64(v as u64)
    }
    fn serialize_u64(self, v: u64) -> R {
        self.tag(3, &v.to_le_bytes());
        Ok(())
    }
    fn serialize_f32(self, v: f32) -> R {
        self.tag(4, &v.to_bits().to_le_bytes());
        Ok(())
    }
    fn serialize_f64(self, v: f64) -> R {
        self.tag(5, &v.to_bits().to_le_bytes());
        Ok(())
    }
    fn serialize_char(self, v: char) -> R {
        self.tag(6, &(v as u32).to_le_bytes());
        Ok(())
    }
    fn serialize_str(self, v: &str) -> R {
        self.len(7, Some(v.len()));
        self.0.extend_from_slice(v.as_bytes());
        Ok(())
    }
    fn serialize_bytes(self, v: &[u8]) -> R {
        self.len(8, Some(v.len()));
        self.0.extend_from_slice(v);
        Ok(())
    }
    fn serialize_none(self) -> R {
        self.tag(9, &[]);
        Ok(())
    }
    fn serialize_some<T: Serialize + ?Sized>(self, v: &T) -> R {
        self.tag(10, &[]);
        v.serialize(self)
    }
    fn serialize_unit(self) -> R {
        self.tag(11, &[]);
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> R {
        self.serialize_unit()
    }
    fn serialize_unit_variant(self, _: &'static str, i: u32, _: &'static str) -> R {
        self.tag(12, &i.to_le_bytes());
        Ok(())
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(self, _: &'static str, v: &T) -> R {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(self, _: &'static str, i: u32, _: &'static str, v: &T) -> R {
        self.tag(13, &i.to_le_bytes());
        v.serialize(self)
    }
    fn serialize_seq(self, n: Option<usize>) -> Result<Self, Never> {
        self.len(14, n);
        Ok(self)
    }
    fn serialize_tuple(self, n: usize) -> Result<Self, Never> {
        self.len(15, Some(n));
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, n: usize) -> Result<Self, Never> {
        self.serialize_tuple(n)
    }
    fn serialize_tuple_variant(self, _: &'static str, i: u32, _: &'static str, n: usize) -> Result<Self, Never> {
        self.tag(16, &i.to_le_bytes());
        self.serialize_tuple(n)
    }
    fn serialize_map(self, n: Option<usize>) -> Result<Self, Never> {
        self.len(17, n);
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, n: usize) -> Result<Self, Never> {
        self.len(18, Some(n));
        Ok(self)
    }
    fn serialize_struct_variant(self, _: &'static str, i: u32, _: &'static str, n: usize) -> Result<Self, Never> {
        self.tag(19, &i.to_le_bytes());
        self.serialize_struct("", n)
    }
}

macro_rules! compound {
    ($tr:ident, $m:ident) => {
        impl<'a, 'b> ser::$tr for &'a mut H<'b> {
            type Ok = ();
            type Error = Never;
            fn $m<T: Serialize + ?Sized>(&mut self, v: &T) -> R {
                v.serialize(&mut **self)
            }
            fn end(self) -> R {
                self.tag(20, &[]);
                Ok(())
            }
        }
    };
}
compound!(SerializeSeq, serialize_element);
compound!(SerializeTuple, serialize_element);
compound!(SerializeTupleStruct, serialize_field);
compound!(SerializeTupleVariant, serialize_field);

impl<'a, 'b> ser::SerializeMap for &'a mut H<'b> {
    type Ok = ();
    type Error = Never;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, k: &T) -> R {
        k.serialize(&mut **self)
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, v: &T) -> R {
        v.serialize(&mut **self)
    }
    fn end(self) -> R {
        self.tag(20, &[]);
        Ok(())
    }
}

macro_rules! fields {
    ($tr:ident) => {
        impl<'a, 'b> ser::$tr for &'a mut H<'b> {
            type Ok = ();
            type Error = Never;
            fn serialize_field<T: Serialize + ?Sized>(&mut self, name: &'static str, v: &T) -> R {
                // the name too: an optional field left out must not shift the others
                (&mut **self).serialize_str(name)?;
                v.serialize(&mut **self)
            }
            fn skip_field(&mut self, name: &'static str) -> R {
                self.tag(21, name.as_bytes());
                Ok(())
            }
            fn end(self) -> R {
                self.tag(20, &[]);
                Ok(())
            }
        }
    };
}
fields!(SerializeStruct);
fields!(SerializeStructVariant);

#[cfg(test)]
mod tests {
    use super::*;

    fn of<T: Serialize>(v: &T) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        feed(&mut h, v);
        *h.finalize().as_bytes()
    }

    #[test]
    fn valeurs_distinctes() {
        assert_ne!(of(&(vec![1.0f32, 2.0], vec![3.0f32])), of(&(vec![1.0f32], vec![2.0f32, 3.0])));
        assert_ne!(of(&("ab", "c")), of(&("a", "bc")));
        assert_ne!(of(&Some(0u32)), of(&None::<u32>));
        assert_ne!(of(&0.0f32), of(&-0.0f32));
        assert_eq!(of(&vec![[1.5f32, 2.0]]), of(&vec![[1.5f32, 2.0]]));
    }
}
