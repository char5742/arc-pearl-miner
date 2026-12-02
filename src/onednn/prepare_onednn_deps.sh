#!/usr/bin/env sh
# Linux/macOS counterpart of prepare_onednn_deps.bat: vendor nGEN and gemmstone (with the Case 5
# extensions) from a pinned commit of oneDNN into src/onednn/third_party:
#   third_party/ngen       <- third_party/ngen
#   third_party/gemmstone  <- src/gpu/intel/gemm/jit/{include,generator,selector,gemmstone_config.hpp}
# Source: ONEDNN_SRC (a local checkout) or a shallow fetch of ONEDNN_REPO pinned strictly to
# ONEDNN_COMMIT in the repo root's third_party/onednn-src.
#   ./prepare_onednn_deps.sh          use third_party/onednn-src if pinned commit matches
#   ./prepare_onednn_deps.sh refresh  re-fetch ONEDNN_COMMIT
set -eu

cd "$(dirname "$0")"

ONEDNN_REPO="${ONEDNN_REPO:-https://github.com/1640675651/oneDNN.git}"
ONEDNN_COMMIT="${ONEDNN_COMMIT:-cc2d97870f862f59887b601ea7c454b1b252443b}"
FETCH_DIR="../../third_party/onednn-src"
FETCH_STAMP="../../third_party/.case5_onednn_ref"
NGEN_DEST="third_party/ngen"
GEMMSTONE_DEST="third_party/gemmstone"
REFRESH=0
[ "${1:-}" = "refresh" ] && REFRESH=1

valid_root() {
    [ -f "$1/third_party/ngen/ngen.hpp" ] &&
    [ -f "$1/src/gpu/intel/gemm/jit/include/gemmstone/generator.hpp" ] &&
    [ -f "$1/src/gpu/intel/gemm/jit/gemmstone_config.hpp" ] &&
    [ -f "$1/src/gpu/intel/gemm/jit/generator/pieces/case5_tile_xor.cxx" ]
}

mirror() {   # mirror <src dir> <dst dir>
    mkdir -p "$2"
    if command -v rsync >/dev/null 2>&1; then
        rsync -a --delete "$1/" "$2/"
    else
        rm -rf "$2"
        mkdir -p "$2"
        cp -R "$1/." "$2/"
    fi
}

if [ -n "${ONEDNN_SRC:-}" ]; then
    ROOT="$ONEDNN_SRC"
else
    ROOT="$FETCH_DIR"
    WANT="$ONEDNN_REPO $ONEDNN_COMMIT"
    LOCAL_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)"
    if [ "$REFRESH" = 1 ] || [ "$LOCAL_HEAD" != "$ONEDNN_COMMIT" ] || ! valid_root "$ROOT"; then
        rm -rf "$ROOT" "$FETCH_STAMP"
        mkdir -p "$ROOT"
        echo "Fetching $ONEDNN_REPO pinned commit $ONEDNN_COMMIT into $ROOT ..."
        git -C "$ROOT" init -q
        git -C "$ROOT" remote add origin "$ONEDNN_REPO"
        git -C "$ROOT" fetch --depth 1 origin "$ONEDNN_COMMIT"
        git -C "$ROOT" checkout -q --detach FETCH_HEAD
        LOCAL_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)"
        if [ "$LOCAL_HEAD" != "$ONEDNN_COMMIT" ]; then
            echo "oneDNN commit verification failed: expected $ONEDNN_COMMIT, got $LOCAL_HEAD" >&2
            exit 1
        fi
        valid_root "$ROOT" && echo "$WANT" > "$FETCH_STAMP"
    fi
fi
valid_root "$ROOT" || {
    echo "oneDNN tree at $ROOT is missing required nGEN / gemmstone / Case 5 sources" >&2
    echo "  ONEDNN_REPO=$ONEDNN_REPO ONEDNN_COMMIT=$ONEDNN_COMMIT" >&2
    exit 1
}

JIT="$ROOT/src/gpu/intel/gemm/jit"
mkdir -p third_party
mirror "$ROOT/third_party/ngen" "$NGEN_DEST"
mirror "$JIT/include" "$GEMMSTONE_DEST/include"
mirror "$JIT/generator" "$GEMMSTONE_DEST/generator"
mirror "$JIT/selector" "$GEMMSTONE_DEST/selector"
cp -p "$JIT/gemmstone_config.hpp" "$GEMMSTONE_DEST/gemmstone_config.hpp"
if [ -f "patches/xe2_arc_optimizations.patch" ]; then
    if git -C ../.. rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        if ! git -C ../.. apply --ignore-whitespace --directory="src/onednn/third_party/gemmstone" --reverse --check "src/onednn/patches/xe2_arc_optimizations.patch" >/dev/null 2>&1; then
            echo "Applying src/onednn/patches/xe2_arc_optimizations.patch ..."
            git -C ../.. apply --ignore-whitespace --directory="src/onednn/third_party/gemmstone" "src/onednn/patches/xe2_arc_optimizations.patch"
        fi
    else
        (cd "$GEMMSTONE_DEST" && \
         (git apply --ignore-whitespace --reverse --check "../../patches/xe2_arc_optimizations.patch" >/dev/null 2>&1 || \
          git apply --ignore-whitespace "../../patches/xe2_arc_optimizations.patch"))
    fi
fi
echo "Case5 deps ready: $NGEN_DEST and $GEMMSTONE_DEST from $ROOT @ $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo '?')"
