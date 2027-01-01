"""Writes THIRD-PARTY-NOTICES.html: the licences of everything Gear Comp contains or ships.

  python tools/notices/build_notices.py      (from the repository root, with cargo-about installed:
                                              cargo install --locked cargo-about --features cli)
  python tools/notices/build_notices.py --ai-models      (the same for the add-on Masks and tracking:
                                              addons/ai-models/THIRD-PARTY-NOTICES.html)

1. Rust libraries: cargo-about (Cargo.lock), each crate's licence text and copyright;
2. code ported from other projects and their data, compiled into the exe (OpenColorIO, OpenCV, NumPy, lenses...);
3. components shipped next to the exe (Python, numpy, USD, the ACES config, the camera list).
The texts of what is not Rust are in extra/ (taken at the versions used, see PORTED and SHIPPED).
"""
import argparse, datetime, html, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'THIRD-PARTY-NOTICES.html')
AI_OUT = os.path.join(ROOT, 'addons', 'ai-models', 'THIRD-PARTY-NOTICES.html')

# (title, version, licence, authors, address, file of extra/, note)
PORTED = [
    ('OpenColorIO', '2.6', 'BSD-3-Clause', 'Contributors to the OpenColorIO Project', 'https://github.com/AcademySoftwareFoundation/OpenColorIO', 'opencolorio.txt',
     "Gear's gear-ocio and gear-aces crates port parts of OpenColorIO to Rust and include its built-in transforms and ACES configs. Parts also draw on opencolorio-rs 1.1.0 under the same licence."),
    ("OpenColorIO's CDL file reader", '2.5.2 (FileFormatCDL.cpp)', 'BSD-3-Clause', 'Cinesite VFX Ltd, et al.', 'https://github.com/AcademySoftwareFoundation/OpenColorIO', 'opencolorio-cdl.txt',
     "A file of OpenColorIO with a copyright of its own: gear-ocio's reader of .cc, .ccc and .cdl files is ported from it."),
    ('SampleICC', 'as in OpenColorIO 2.5.2 (iccProfileReader.h)', 'ICC Software License 0.2', 'The International Color Consortium', 'http://sampleicc.sourceforge.net/', 'sampleicc.txt',
     "OpenColorIO reads display profiles with it: gear-ocio's reader of .icc, .icm and .pf files follows OpenColorIO's."),
    ('OpenCV', '5 (imgproc)', 'BSD-3-Clause (the files followed)', 'Intel Corporation, Willow Garage Inc., Itseez Inc. and the OpenCV contributors', 'https://github.com/opencv/opencv', 'opencv.txt',
     "Digital Film draws its dust and scratches, blurs, reduces and resamples with routines ported to Rust and WGSL from OpenCV's drawing.cpp, smooth, resize.cpp and imgwarp.cpp."),
    ('NumPy, random numbers', '(numpy/random: SeedSequence, PCG64, ziggurat)', 'BSD-3-Clause and MIT', "NumPy Developers, Melissa O'Neill and others", 'https://numpy.org', 'numpy-random.txt',
     "Digital Film's grain draws the same numbers as NumPy: its generator, ported to Rust, and its tables."),
    ('flaresim lens library', '(23 .lens files)', 'MIT', 'Eamonn Nugent, Steve Watts Kennedy', 'https://github.com/LocalStarlight/flaresim_nuke', 'flaresim.txt',
     "The real lenses of the physical flare. Each file names the patent its design comes from."),
    ('OpenFX', '1.4 / 1.5', 'BSD-3-Clause', 'OpenFX and contributors to the OpenFX project', 'https://github.com/AcademySoftwareFoundation/openfx', 'openfx.txt',
     "The plug-in host declares the names, constants and structures of the OpenFX C API, written from its specification."),
]
AI_MODELS = [
    ('ONNX Runtime', '1.22 (ort 2.0.0-rc.10)', 'MIT', 'Microsoft Corporation', 'https://github.com/microsoft/onnxruntime', 'onnxruntime.txt',
     "Compiled into gear-comp-masks.exe, the helper program of gear.ai-models."),
    ('DirectML', '1.15', 'Microsoft licence (redistribution allowed)', 'Microsoft Corporation', 'https://github.com/microsoft/DirectML', 'directml.txt',
     "DirectML.dll ships beside gear-comp-masks.exe in gear.ai-models on Windows."),
    ('Microsoft Visual C++ Redistributable', '14', 'Microsoft licence (redistribution allowed)', 'Microsoft Corporation',
     'https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist', None,
     'msvcp140.dll, msvcp140_1.dll, vcruntime140.dll, vcruntime140_1.dll (Windows): redistributable files of Microsoft, beside each program that needs them.'),
]
SHIPPED = [
    ('Python', '3.13.18', 'PSF-2.0 (and included components)', 'Python Software Foundation', 'https://www.python.org', 'python.txt',
     'The interpreter in runtime/python: the build 20261215 of the python-build-standalone project (https://github.com/astral-sh/python-build-standalone), '
     'without the modules Gear Comp does not use (tools/package_python.py). The libraries its modules contain are listed with it.'),
    ('NumPy', '2.5.4', 'BSD-3-Clause (and included components)', 'NumPy Developers', 'https://numpy.org', 'numpy.txt', 'With the libraries in it: OpenBLAS, LAPACK, the GCC runtime and, on Linux x86_64, libquadmath (LGPL-2.1-or-later), a separate file, unchanged.'),
    ('OpenUSD (usd-core)', '26.8', 'TOST-1.0 (modified Apache 2.0)', 'Pixar Animation Studios', 'https://github.com/PixarAnimationStudios/OpenUSD', 'usd.txt',
     "Gear Comp uses OpenUSD; it is neither made nor endorsed by Pixar. On Linux aarch64: version 26.11."),
    ('ACES colour config (CG config)', 'v3.0.0, ACES 2.0, OCIO 2.4', 'BSD-3-Clause', 'Contributors to the OpenColorIO Project',
     'https://github.com/AcademySoftwareFoundation/OpenColorIO-Config-ACES', 'aces-config.txt', 'The file data/ocio/config.ocio.'),
    ('Camera list (cameras.xml)', '', 'CC-BY-SA-3.0', 'RawSpeed / darktable contributors', 'https://github.com/darktable-org/rawspeed',
     'cc-by-sa-3.0.txt', 'The file data/cameras.xml, shipped as it is (commit ced1660218), under the same licence (Creative Commons Attribution-ShareAlike 3.0 Unported).'),
    *AI_MODELS,
    ('SAM 2.1 (Segment Anything Model 2)', '2.1', 'Apache-2.0', 'Meta Platforms, Inc.', 'https://github.com/facebookresearch/sam2', 'sam2.txt',
     "The Matte node's model (weights exported to ONNX, folder models/matte, downloaded on request; not in the packages)."),
    ('SAM 3.1 (Segment Anything Model 3)', '3.1', 'SAM License', 'Meta Platforms, Inc.', 'https://github.com/facebookresearch/sam3', 'sam3.txt',
     "The Auto Cryptomatte's model is fine-tuned from it (weights exported to ONNX, folder models/aicrypto, downloaded on request; not in the packages)."),
    ('BiRefNet (HR matting)', '2024', 'MIT', 'ZhengPeng', 'https://github.com/ZhengPeng7/BiRefNet', 'birefnet.txt',
     "The model that draws the Auto Cryptomatte's high-quality edges (weights exported to ONNX, downloaded on request; not in the packages)."),
    ('Inter', '4.1', 'SIL Open Font License 1.1', 'The Inter Project Authors', 'https://github.com/rsms/inter', 'inter.txt',
     "The interface's font behind HK Grotesk, for the characters it lacks (Regular, SemiBold), embedded in gear-comp.exe."),
    ('HK Grotesk', '2.459 (Regular), 2.410 (SemiBold)', 'SIL Open Font License 1.1', 'Alfredo Marco Pradil (Hanken Design Co.)', 'https://hanken.co', 'hk-grotesk.txt',
     "The interface's font, the one of Gear's visual identity (Regular, SemiBold), embedded in gear-comp.exe."),
    ('JetBrains Mono', '2.304', 'SIL Open Font License 1.1', 'The JetBrains Mono Project Authors', 'https://github.com/JetBrains/JetBrainsMono', 'jetbrains-mono.txt',
     "The font of values and fixed-width text, embedded in gear-comp.exe."),
    ('Noto Sans CJK (SC, TC, JP)', '2.004 (region subsets)', 'SIL Open Font License 1.1', 'Adobe, Google', 'https://github.com/notofonts/noto-cjk', 'noto-cjk.txt',
     "The Simplified Chinese, Traditional Chinese and Japanese fonts, behind the others for the characters they lack, embedded in gear-comp.exe."),
    ('Mesa 3D, lavapipe', '26.2.5 (mesa-dist-win)', 'MIT (and files under Apache-2.0, BSL-1.0)', 'The Mesa 3D contributors', 'https://www.mesa3d.org', 'mesa.txt',
     "runtime/lavapipe/vulkan_lvp.dll (Windows): a Vulkan driver that computes on the processor, for renders without a graphics card (--gpu cpu). Built for Windows by mesa-dist-win (MIT)."),
    ('LLVM', '23.1.4', 'Apache-2.0 WITH LLVM-exception', 'LLVM Project contributors', 'https://llvm.org', 'llvm.txt',
     'Compiled into vulkan_lvp.dll: the compiler of lavapipe\'s shaders.'),
    ('TAPNext++', '2026 (checkpoints 256 and 512)', 'Apache-2.0', 'Google LLC (Google DeepMind)', 'https://github.com/google-deepmind/tapnet', 'tapnextpp.txt',
     "The learned guide of the Tracker and the PlanarTracker (weights exported to ONNX, folder models/track, downloaded on request; not in the packages)."),
    ('FFmpeg', '9.0.2 (n9.0.2-39-g7adfbe40dc, shared libraries, LGPL build)', 'LGPL-3.0-or-later', 'The FFmpeg developers', 'https://ffmpeg.org', 'ffmpeg.txt',
     "avcodec, avformat, avutil, swscale and the other FFmpeg libraries beside the program (.dll, .so, .dylib): they read and write clips. Gear Comp loads them "
     "unchanged and as separate files: put your own build of the same version in their place to use it. Source code: https://github.com/FFmpeg/FFmpeg at commit "
     "7adfbe40dc. How it was built for Windows and Linux, and the other libraries in it, each under its own licence: https://github.com/FFmpeg-Builds/FFmpeg-Builds "
     "(commit 5031c6f108, variant win64-lgpl-shared, linux64-lgpl-shared or linuxarm64-lgpl-shared). On macOS it is built by tools/setup_dev.sh from the same commit, "
     "with the system's libraries only."),
]

CSS = """
body{font:14px/1.45 system-ui,'Segoe UI',sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222;background:#fafafa}
h1{font-size:24px} h2{margin-top:36px;border-bottom:1px solid #ccc} h3{margin:18px 0 4px}
pre{white-space:pre-wrap;background:#f0f0f0;padding:10px;border-radius:4px;font-size:12px;max-height:420px;overflow:auto}
table{border-collapse:collapse;width:100%} td,th{border-bottom:1px solid #ddd;padding:3px 6px;text-align:left;font-size:13px;vertical-align:top}
td{overflow-wrap:anywhere}
.note{background:#fff7d6;padding:8px 12px;border-radius:4px}
@media (prefers-color-scheme:dark){body{background:#1e1e1e;color:#ddd} pre{background:#2a2a2a} a{color:#8cf} .note{background:#3a3420}}
"""


def esc(s):
    return html.escape(s or '')


def cargo_about(scope):
    offline = ['--offline'] if os.environ.get('CARGO_NET_OFFLINE') == 'true' else []
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
        out = f.name
    try:
        subprocess.run(['cargo', 'about', 'generate', *offline, '--format', 'json', '-c', os.path.join(HERE, 'about.toml'), *scope, '-o', out],
                       cwd=ROOT, check=True)
        with open(out, encoding='utf-8') as f:
            return json.load(f)
    finally:
        os.unlink(out)


def component(c, anchor):
    title, ver, lic, who, url, f, note = c
    s = f'<section id="{anchor}"><h3>{esc(title)} {esc(ver)}</h3>'
    s += f'<p><b>Licence:</b> {esc(lic)} &nbsp;·&nbsp; <b>Authors:</b> {esc(who)} &nbsp;·&nbsp; <a href="{esc(url)}">{esc(url)}</a></p>'
    if note:
        s += f'<p>{esc(note)}</p>'
    if f:
        s += '<pre>' + esc(open(os.path.join(HERE, 'extra', f), encoding='utf-8', errors='replace').read()) + '</pre>'
    return s + '</section>'


def ours(name):
    """Gear's own crates: not third-party components."""
    return name.startswith(('adam-', 'gear-', 'iris-'))


def comp_header(crates, crate_text):
    today = datetime.date.today().isoformat()
    p = [f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gear Comp: third-party licences</title><style>{CSS}</style></head><body>
<h1>Gear Comp: licences of the third-party components</h1>
<p>Gear Comp includes or ships the third-party components below. Each one remains the property of its authors and is used under
its own licence, reproduced in full in this document.</p>
<p>File generated on {today} (tools/notices/build_notices.py).</p>
<ol><li><a href="#lgpl">Libraries under the LGPL: rawler, FFmpeg</a></li><li><a href="#rust">Rust libraries ({len(crates)})</a></li>
<li><a href="#cpp">Code and data compiled into Gear Comp: OpenColorIO, OpenCV and others</a></li><li><a href="#shipped">Components shipped with Gear Comp</a></li></ol>''']
    p.append('<h2 id="lgpl">Libraries under the LGPL: rawler, FFmpeg</h2>')
    for c in (c for c in crates if c['package']['name'] == 'rawler'):
        pk = c['package']
        repo = esc(pk.get('repository'))
        k = crate_text.get((pk['name'], pk['version']), 0)
        p.append(f'''<p class="note">Gear Comp reads RAW files with <b>rawler {esc(pk["version"])}</b>, under the <b>{esc(c["license"])}</b> licence
(GNU Lesser General Public License 2.1). Its source code is available at <a href="{repo}">{repo}</a>.
Gear Comp's source code being public, you can rebuild Gear Comp with a modified version of rawler.
Text of the licence: <a href="#lic{k}">see below</a>.</p>''')
    k = next(k for k, c in enumerate(SHIPPED) if c[0] == 'FFmpeg')
    p.append(f'''<p class="note">Gear Comp reads and writes clips with <b>FFmpeg</b>, under the <b>LGPL-3.0-or-later</b> licence (GNU Lesser General
Public License 3), as separate library files you can replace: <a href="#shp{k}">its source code and licence</a>.</p>''')
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ai-models', action='store_true', help='the page of the add-on gear.ai-models, addons/ai-models/THIRD-PARTY-NOTICES.html')
    args = parser.parse_args()
    scope = ['--workspace']
    if args.ai_models:
        scope = ['--manifest-path', 'crates/adam-ai-helper/Cargo.toml', '--target', 'x86_64-pc-windows-msvc']
    a = cargo_about(scope)
    crates = sorted((c for c in a['crates'] if not ours(c['package']['name'])), key=lambda c: c['package']['name'].lower())
    lic_count = {}
    for c in crates:
        lic_count[c['license']] = lic_count.get(c['license'], 0) + 1
    texts = [l for l in a['licenses'] if any(not ours(u['crate']['name']) for u in l['used_by'])]
    texts.sort(key=lambda l: (l['id'], l['used_by'][0]['crate']['name'].lower()))
    crate_text = {}
    for k, l in enumerate(texts):
        for u in l['used_by']:
            crate_text.setdefault((u['crate']['name'], u['crate']['version']), k)
    if args.ai_models:
        p = [f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Masks and tracking: third-party licences</title><style>{CSS}</style></head>'
             '<body><h1>Masks and tracking (gear.ai-models): licences of the third-party components</h1>'
             f'<p>File generated on {datetime.date.today().isoformat()} (tools/notices/build_notices.py --ai-models).</p>']
        p += [component(c, f'ai{k}') for k, c in enumerate(AI_MODELS)]
    else:
        p = comp_header(crates, crate_text)
    p.append('<h2 id="rust">1. Rust libraries</h2><p>The list is taken from Cargo.lock by cargo-about. '
             'For a library that offers a choice between several licences, the licence chosen is given.</p>')
    p.append('<table><tr><th>Licence</th><th>Libraries</th></tr>'
             + ''.join(f'<tr><td>{esc(k)}</td><td>{v}</td></tr>' for k, v in sorted(lic_count.items(), key=lambda x: -x[1])) + '</table>')
    p.append('<h3>List</h3><table><tr><th>Library</th><th>Version</th><th>Licence → licence chosen</th><th>Repository</th></tr>')
    for c in crates:
        pk = c['package']
        k = crate_text.get((pk['name'], pk['version']))
        lic = esc(c['license']) + (f' → <a href="#lic{k}">{esc(texts[k]["id"])}</a>' if k is not None else '')
        repo = esc(pk.get('repository') or pk.get('homepage') or '')
        p.append(f'<tr><td>{esc(pk["name"])}</td><td>{esc(pk["version"])}</td><td>{lic}</td><td><a href="{repo}">{repo}</a></td></tr>')
    p.append('</table><h3>Licence texts</h3>')
    for k, l in enumerate(texts):
        users = ', '.join(sorted(f'{u["crate"]["name"]} {u["crate"]["version"]}' for u in l['used_by'] if not ours(u['crate']['name'])))
        p.append(f'<section id="lic{k}"><h3>{esc(l["name"])}</h3><p><b>Used by:</b> {esc(users)}</p><pre>{esc(l["text"])}</pre></section>')
    if not args.ai_models:
        p.append('<h2 id="cpp">2. Code and data compiled into Gear Comp\'s programs</h2>')
        p += [component(c, f'cpp{k}') for k, c in enumerate(PORTED)]
        p.append("<h2 id=\"shipped\">3. Components shipped with Gear Comp (next to the exe)</h2>")
        p += [component(c, f'shp{k}') for k, c in enumerate(SHIPPED)]
    p.append('</body></html>')
    out = AI_OUT if args.ai_models else OUT
    open(out, 'w', encoding='utf-8', newline='\n').write('\n'.join(p))
    print(out, len(crates), 'Rust libraries,', len(texts), 'licence texts,', os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    sys.exit(main())
