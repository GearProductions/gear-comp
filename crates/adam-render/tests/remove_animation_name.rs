//! remove_animation takes a setting by its name, as set_expression does (`width`, `exposure`): it
//! was taken as a pointer from the node's top (`/width`), matched nothing, and answered
//! `removed: false` with the animation left in place (gear_comp.Node.remove_animation("exposure")).
use adam_engine::{ConstantParams, NodeKind};
use serde_json::json;

#[test]
fn remove_animation_takes_a_setting_by_its_name() {
    let Ok((mut e, _, _)) = adam_render::headless_engine(64) else { return };
    let c = e.graph.add("C", NodeKind::Constant(Box::new(ConstantParams { width: 32, height: 16, ..Default::default() })), vec![], [0.0, 0.0]);
    let cat: adam_engine::agent::Catalog = Vec::new();
    let mut call = |name: &str, a: serde_json::Value| adam_engine::agent::call(&mut e, &cat, name, &a);
    let r = call("set_expression", json!({"id": c, "path": "width", "expression": "40"})).unwrap();
    let path = r["path"].as_str().unwrap().to_string();
    assert!(path.ends_with("/width") && path != "/width", "{path}");
    let r = call("remove_animation", json!({"id": c, "path": "width"})).unwrap();
    assert_eq!(r["removed"], json!(true), "by its name");
    // by its pointer, as before
    call("set_expression", json!({"id": c, "path": "width", "expression": "40"})).unwrap();
    assert_eq!(call("remove_animation", json!({"id": c, "path": path})).unwrap()["removed"], json!(true), "by its pointer");
    assert_eq!(call("remove_animation", json!({"id": c, "path": path})).unwrap()["removed"], json!(false), "nothing left");
    // a name the node has not: said so
    assert!(call("remove_animation", json!({"id": c, "path": "nothing_here"})).is_err());
    assert!(e.graph.get(c).unwrap().anim.is_empty());
}
