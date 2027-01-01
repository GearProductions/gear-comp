//! Traditional Chinese dictionaries, one per group of source files (the groups of the French ones).

mod addons;
mod addons_ai;
mod aicrypto;
mod autosave;
mod badges;
mod beta;
mod bookmarks;
mod bgrender;
mod camtrack;
mod compare;
mod dfilm;
mod diskcache;
mod dopesheet;
mod engine;
mod files;
mod expr;
mod graph;
mod kernel;
mod keymap;
mod layout;
mod lightmix;
mod groups;
mod links;
mod main;
mod matte;
mod menus;
mod misc;
mod models;
mod nodes;
mod ocio;
mod ofx;
mod paint;
mod pipeline;
mod platform;
mod render;
mod reports;
mod robust;
mod script;
mod stereo;
mod text;
mod track;
mod viewers;
mod view3d;
mod update;
mod viewer;
mod viewer2d;
mod warp;
mod tabs;
mod workflow;

/// Every group.
pub const DICTIONARIES: &[&[(&str, &str)]] = &[
    addons::PAIRS,
    addons_ai::PAIRS,
    aicrypto::PAIRS,
    autosave::PAIRS,
    badges::PAIRS,
    beta::PAIRS,
    bookmarks::PAIRS,
    bgrender::PAIRS,
    camtrack::PAIRS,
    compare::PAIRS,
    dfilm::PAIRS,
    diskcache::PAIRS,
    dopesheet::PAIRS,
    engine::PAIRS,
    files::PAIRS,
    expr::PAIRS,
    graph::PAIRS,
    kernel::PAIRS,
    keymap::PAIRS,
    layout::PAIRS,
    lightmix::PAIRS,
    links::PAIRS,
    groups::PAIRS,
    main::PAIRS,
    matte::PAIRS,
    menus::PAIRS,
    misc::PAIRS,
    models::PAIRS,
    nodes::PAIRS,
    ocio::PAIRS,
    ofx::PAIRS,
    paint::PAIRS,
    pipeline::PAIRS,
    platform::PAIRS,
    render::PAIRS,
    reports::PAIRS,
    robust::PAIRS,
    script::PAIRS,
    stereo::PAIRS,
    text::PAIRS,
    track::PAIRS,
    viewers::PAIRS,
    view3d::PAIRS,
    update::PAIRS,
    viewer::PAIRS,
    viewer2d::PAIRS,
    warp::PAIRS,
    workflow::PAIRS,
    tabs::PAIRS,
];

