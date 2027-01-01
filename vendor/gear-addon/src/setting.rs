//! A setting of a node or command in a manifest, or of a job described by a program.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// A setting: the application draws it, keeps its value in the scene and animates it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SettingSpec {
    pub id: String,
    pub name: String,
    /// `number`, `integer`, `toggle`, `choice`, `color` (four numbers) or `text`.
    /// Jobs and commands also take `seed`, `file` or `boxes`.
    pub kind: String,
    #[serde(skip_serializing_if = "is_default")]
    pub hint: String,
    pub default: Value,
    /// Command arguments only. Leave the key out when the caller omits it.
    #[serde(skip)]
    pub optional: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// Where a slider for it goes, inside `min` and `max`: the values most use. A value typed
    /// beyond it is taken up to the limits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slider: Option<[f64; 2]>,
    /// What a `choice` offers; the endings a `file` may have (`cube`).
    #[serde(skip_serializing_if = "is_default")]
    pub options: Vec<String>,
    /// Kept with the others but not drawn by the application: a node's is edited by the add-on's
    /// panel; a job's is one most runs leave alone, which the user may ask to see.
    #[serde(skip_serializing_if = "is_default")]
    pub hidden: bool,
    /// Jobs only. The default is what the task does without this setting.
    /// Only a different value is sent and counted in the result's key.
    #[serde(skip_serializing_if = "is_default")]
    pub extra: bool,
}

/// The seed that asks for a new one at each run.
pub const NEW_SEED: i64 = -1;

impl SettingSpec {
    fn new(kind: &str, id: &str, name: &str, default: Value) -> SettingSpec {
        SettingSpec {
            id: id.into(),
            name: name.into(),
            kind: kind.into(),
            default,
            ..Default::default()
        }
    }

    pub fn number(id: &str, name: &str, default: f64, min: f64, max: f64) -> SettingSpec {
        SettingSpec {
            min: Some(min),
            max: Some(max),
            ..SettingSpec::new("number", id, name, json!(default))
        }
    }

    pub fn integer(id: &str, name: &str, default: i64, min: i64, max: i64) -> SettingSpec {
        SettingSpec {
            min: Some(min as f64),
            max: Some(max as f64),
            ..SettingSpec::new("integer", id, name, json!(default))
        }
    }

    pub fn toggle(id: &str, name: &str, default: bool) -> SettingSpec {
        SettingSpec::new("toggle", id, name, json!(default))
    }

    /// Of a job: its value is the option's text. The first option is the default.
    pub fn choice(id: &str, name: &str, options: &[&str]) -> SettingSpec {
        SettingSpec {
            options: options.iter().map(|o| o.to_string()).collect(),
            ..SettingSpec::new("choice", id, name, json!(options.first()))
        }
    }

    pub fn text(id: &str, name: &str, default: &str) -> SettingSpec {
        SettingSpec::new("text", id, name, json!(default))
    }

    /// A whole number from 0, or [`NEW_SEED`], the default.
    pub fn seed(id: &str, name: &str) -> SettingSpec {
        SettingSpec::new("seed", id, name, json!(NEW_SEED))
    }

    /// A file of the user's that is not an input (a look, a table). Empty: none.
    pub fn file(id: &str, name: &str, endings: &[&str]) -> SettingSpec {
        SettingSpec {
            options: endings.iter().map(|o| o.to_string()).collect(),
            ..SettingSpec::new("file", id, name, json!(""))
        }
    }

    /// Named parts of the picture, drawn on it: `[{"id", "text", "rect"}]`, `rect` being top,
    /// left, bottom and right as fractions of the picture, from its top left corner.
    pub fn boxes(id: &str, name: &str) -> SettingSpec {
        SettingSpec::new("boxes", id, name, json!([]))
    }

    /// The range a slider shows, inside the limits.
    pub fn slider(mut self, from: f64, to: f64) -> SettingSpec {
        self.slider = Some([from, to]);
        self
    }

    pub fn hint(mut self, hint: &str) -> SettingSpec {
        self.hint = hint.into();
        self
    }

    pub fn hidden(mut self) -> SettingSpec {
        self.hidden = true;
        self
    }

    pub fn extra(mut self) -> SettingSpec {
        self.extra = true;
        self
    }

    /// The value a job or command runs with, for the value it was given (none: the default). A value that
    /// does not fit is refused, with what would: it is never bent to fit.
    pub fn settle(&self, given: Option<&Value>) -> Result<Value, String> {
        let value = given.unwrap_or(&self.default);
        let refuse = |wanted: String| {
            let mut shown = value.to_string();
            if shown.chars().count() > 80 {
                shown = shown.chars().take(80).collect::<String>() + "...";
            }
            Err(format!("setting \"{}\" is {shown}; it takes {wanted}", self.id))
        };
        let bounds = |what: &str| match (self.min, self.max) {
            (Some(a), Some(b)) => format!("{what} from {a} to {b}"),
            (Some(a), None) => format!("{what} from {a} up"),
            (None, Some(b)) => format!("{what} up to {b}"),
            (None, None) => what.to_string(),
        };
        let inside = |v: f64| v.is_finite() && self.min.is_none_or(|m| v >= m) && self.max.is_none_or(|m| v <= m);
        match self.kind.as_str() {
            "number" => match value.as_f64() {
                Some(v) if inside(v) => Ok(json!(v)),
                _ => refuse(bounds("a number")),
            },
            "integer" => match whole(value) {
                Some(v) if inside(v as f64) => Ok(json!(v)),
                _ => refuse(bounds("a whole number")),
            },
            "seed" => match whole(value) {
                Some(v) if v >= NEW_SEED => Ok(json!(v)),
                _ => refuse(format!("a whole number from 0, or {NEW_SEED} for a new one at each run")),
            },
            "toggle" => match value {
                Value::Bool(_) => Ok(value.clone()),
                _ => refuse("true or false".into()),
            },
            "choice" => match value.as_str() {
                Some(v) if self.options.iter().any(|o| o == v) => Ok(value.clone()),
                _ => refuse(format!("one of {}", json!(self.options))),
            },
            "color" => match value.as_array() {
                Some(a) if a.len() == 4 && a.iter().all(|v| v.as_f64().is_some_and(f64::is_finite)) => {
                    Ok(json!(a.iter().filter_map(Value::as_f64).collect::<Vec<_>>()))
                }
                _ => refuse("four numbers: red, green, blue, alpha".into()),
            },
            "text" => match value {
                Value::String(_) => Ok(value.clone()),
                _ => refuse("a text".into()),
            },
            "file" => match value.as_str() {
                Some(v) if v.is_empty() || self.options.is_empty() => Ok(value.clone()),
                Some(v) => {
                    let ending = v.rsplit('.').next().unwrap_or("");
                    match self.options.iter().any(|o| o.eq_ignore_ascii_case(ending)) {
                        true => Ok(value.clone()),
                        false => refuse(format!("a file ending in {}", json!(self.options))),
                    }
                }
                None => refuse("the path of a file".into()),
            },
            "boxes" => {
                let good = |b: &Value| {
                    let rect: Option<Vec<f64>> = b["rect"].as_array().and_then(|r| r.iter().map(Value::as_f64).collect());
                    b["id"].as_str().is_some_and(|i| !i.is_empty())
                        && b["text"].is_string()
                        && rect.is_some_and(|r| r.len() == 4 && r.iter().all(|v| (0.0..=1.0).contains(v)) && r[0] < r[2] && r[1] < r[3])
                };
                match value.as_array() {
                    Some(list) if list.iter().all(good) => Ok(value.clone()),
                    _ => refuse("a list of {\"id\", \"text\", \"rect\": [top, left, bottom, right]}, the sides from 0 to 1".into()),
                }
            }
            other => Err(format!(
                "setting \"{}\" is of the kind \"{other}\", which this version does not know",
                self.id
            )),
        }
    }
}

/// A whole number, also when written `3.0`.
fn whole(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9.0e15).map(|f| f as i64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_settled_or_refused_with_what_would_fit() {
        let s = SettingSpec::number("strength", "Strength", 1.0, 0.0, 1.5);
        assert_eq!(s.settle(None).unwrap(), json!(1.0));
        assert_eq!(s.settle(Some(&json!(1))).unwrap(), json!(1.0));
        assert!(s.settle(Some(&json!(3))).unwrap_err().contains("from 0 to 1.5"));
        assert!(s.settle(Some(&json!("1"))).is_err());
        let n = SettingSpec::integer("steps", "Steps", 8, 1, 50);
        assert_eq!(n.settle(Some(&json!(9.0))).unwrap(), json!(9));
        assert!(n.settle(Some(&json!(9.5))).is_err());
        let c = SettingSpec::choice("size", "Size", &["1K", "2K"]);
        assert_eq!(c.settle(None).unwrap(), json!("1K"));
        // a number is not a choice: it would point elsewhere once the list has changed
        assert!(c.settle(Some(&json!(1))).unwrap_err().contains("[\"1K\",\"2K\"]"));
        let seed = SettingSpec::seed("seed", "Seed");
        assert_eq!(seed.settle(None).unwrap(), json!(-1));
        assert_eq!(seed.settle(Some(&json!(i64::MAX))).unwrap(), json!(i64::MAX));
        assert!(seed.settle(Some(&json!(-2))).is_err());
        let f = SettingSpec::file("look", "Look", &["cube"]);
        assert!(f.settle(Some(&json!("a/b.CUBE"))).is_ok() && f.settle(Some(&json!("b.txt"))).is_err());
        let b = SettingSpec::boxes("layout", "Layout");
        assert!(b
            .settle(Some(&json!([{ "id": "sun", "text": "a low sun", "rect": [0.1, 0.2, 0.3, 0.4] }])))
            .is_ok());
        assert!(b
            .settle(Some(&json!([{ "id": "sun", "text": "a low sun", "rect": [0.5, 0.2, 0.3, 0.4] }])))
            .is_err());
        assert!(SettingSpec::new("hologram", "h", "H", json!(0))
            .settle(None)
            .unwrap_err()
            .contains("hologram"));
    }
}
