# Third-Party Licenses and Notices

`arc-pearl-miner` incorporates vendored components under `third_party/` and fetches additional build-time dependencies via `build.ps1` and `src/onednn/prepare_onednn_deps.{bat,sh}`. Each component remains governed by its own license listed below.

## 1. Base Stratum, OpenCL Prep, and oneDNN Host Integration (MIT License)
- Copyright (c) 2026 foolzhz
- License: MIT
- Scope: Base Stratum client, share queue, Intel oneDNN host integration (`src/onednn/`), OpenCL matrix preparation and Merkle kernels (`src/opencl/`), and Rust `cp-proof-ffi` wrapper (`rust/cp-proof-ffi/`).

## 2. Intel oneDNN / gemmstone / nGEN (Apache License 2.0)
- Upstream: <https://github.com/uxlfoundation/oneDNN>
- Case 5 fork fetched at build time: <https://github.com/1640675651/oneDNN> (pinned commit `cc2d97870f862f59887b601ea7c454b1b252443b`, branch `v3.13.2-prl-patch`)
- Copyright Intel Corporation and oneDNN contributors
- License: Apache-2.0
- Scope: Fetched at build time into gitignored `third_party/onednn-src/` and mirrored into `src/onednn/third_party/{gemmstone,ngen}/`.
- Modifications (Apache-2.0 §4(b) notice): `src/onednn/patches/xe2_arc_optimizations.patch` modifies `generator/pieces/case5_blake3.cxx` (Xe2 early MSB jackpot rejection and deferred coordinate derivation) and `generator/pieces/case5_tile_xor.cxx` (default-on `CASE5_XOR_GATHER_LATE` on Xe2).
- `src/onednn/patches/xe2_word_major.patch` changes the build copies of `case5_tile_xor.cxx`, `case5_blake3.cxx` and `walk_orders.cxx` to write and fold eight Xe2 lanes in word order and to traverse aligned grids in eight-column strips.

## 3. Intel Graphics Control Library — IGCL (Intel Software License Agreement 10.07.21)
- Upstream: <https://github.com/intel/drivers.gpu.control-library> (pinned commit `1db55c364b15649427a71a05d950ab9c1eaf9a07`, `include/igcl_api.h`)
- Copyright (c) Intel Corporation
- License: Intel Software License Agreement (`10.07.21`) — governs use solely on Intel platforms (see upstream `LICENSE`).
- Scope: Not redistributed in this repository; `build.ps1` downloads `include/igcl_api.h` at build time into gitignored `src/igcl/igcl_api.h` with SHA-256 verification so `src/igcl/arc_igcl.cpp` and `src/igcl/arc_tune.cpp` can dynamically load `ControlLib.dll` on Windows.

## 4. Pearl Proof & Cryptographic Crates (`third_party/pearl-blake3`, `third_party/zk-pow`) — ISC License
- Upstream: <https://github.com/pearl-research-labs/pearl>
- Copyright (c) 2025-2026 Pearl Research Labs
- Copyright (c) 2015-2016 The Decred developers
- License: ISC (verbatim text included in `third_party/pearl-blake3/LICENSE` and `third_party/zk-pow/LICENSE`):

```text
ISC License

Copyright (c) 2025-2026 Pearl Research Labs
Copyright (c) 2015-2016 The Decred developers

Permission to use, copy, modify, and distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

## 5. Plonky2 (`third_party/plonky2`) — MIT OR Apache-2.0
- Copyright Polygon Zero / The Plonky2 Authors and Pearl Research Labs
- License: Dual-licensed MIT / Apache-2.0 (`third_party/plonky2/LICENSE-MIT`, `third_party/plonky2/LICENSE-APACHE`).

## 6. BLAKE3 C Implementation — CC0-1.0 / Apache-2.0
- Upstream: <https://github.com/BLAKE3-team/BLAKE3> (pinned commit `df610ddc3b93841ffc59a87e3da659a15910eb46`, tag `1.8.2`)
- License: CC0-1.0 / Apache-2.0 (fetched at build time into gitignored `third_party/blake3/`).

## 7. Khronos OpenCL Headers & ICD Import Library — Apache-2.0
- Upstream: <https://github.com/KhronosGroup/OpenCL-Headers> (pinned commit `4ea6df132107e3b4b9407f903204b5522fdffcd6`, tag `v2024.10.24`)
- Copyright Khronos Group
- License: Apache-2.0 (fetched at build time into gitignored `third_party/opencl-headers/`).
- `third_party/opencl/lib/x64/OpenCL.lib`: Import library for `OpenCL.dll`.
