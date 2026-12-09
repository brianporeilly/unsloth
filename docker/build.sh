#!/usr/bin/env bash
# Build the unsloth-blackwell image on any Linux host with Docker. The build host's
# GPU is NOT used: nvcc cross-compiles.
#
# Usage:
#   ./build.sh                 # builds unsloth-blackwell:latest pinned to unsloth main
#   ./build.sh --rocm          # builds unsloth-rocm:latest for AMD GPUs
#   TAG=2026.05.1 ./build.sh   # custom tag
#   UNSLOTH_REF=v2026.5.6 UNSLOTH_ZOO_REF=v2026.5.4 ./build.sh   # pin git refs
#
# ROCm: the default is the ROCm 7.2.4 base with the pytorch.org rocm7.2 wheels
# (RDNA2, RDNA3, RDNA4, CDNA). Strix APUs and RDNA4 cards get AMD's per-arch
# wheels with --gfx (or ROCM_GFX=...), which switches the index to
# repo.amd.com/rocm/whl/<family>/ and the torch 2.11 line, as install.sh does:
#   ./build.sh --rocm --gfx gfx1151        # Strix Halo
#   ROCM_GFX=gfx1201 ./build.sh --rocm     # RX 9070 XT
# gfx906 (Radeon VII / MI50) needs the last base that carries it, and --gfx gfx906
# leaves out bitsandbytes (no prebuilt gfx906 kernels):
#   ROCM_VERSION=6.3.4 ./build.sh --rocm --gfx gfx906
#
# NVIDIA Pascal / Volta (P100, GTX 10xx, V100): --pascal builds unsloth-pascal:latest
# on the torch 2.11 cu126 wheels (sm_50-90) with a CUDA 12.6 base, no vLLM, no
# xformers, and llama.cpp compiled from source (no published bundle has sm_60/61).
# The source build dominates the build time; narrow it with LLAMA_CUDA_ARCHS:
#   ./build.sh --pascal
#   LLAMA_CUDA_ARCHS=60 ./build.sh --pascal      # P100 only, much faster
#   ./build.sh --pascal --studio                 # also layer Studio on top
#
# Podman: auto-detected when docker is absent, or CONTAINER_ENGINE=podman.
set -euo pipefail

cd "$(dirname "$0")"

ROCM=0
PASCAL=0
STUDIO=0
ROCM_GFX="${ROCM_GFX:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --rocm) ROCM=1 ;;
        --pascal) PASCAL=1 ;;
        --studio) STUDIO=1 ;;
        --gfx)  [[ $# -ge 2 ]] || { echo "--gfx needs an arch (e.g. gfx1151)" >&2; exit 2; }
                ROCM_GFX="$2"; shift ;;
        --gfx=*) ROCM_GFX="${1#--gfx=}" ;;
        *) echo "unknown option: $1 (build.sh takes --rocm [--gfx <arch>] | --pascal [--studio])" >&2; exit 2 ;;
    esac
    shift
done
if [[ $PASCAL -eq 1 && $ROCM -eq 1 ]]; then
    echo "--pascal and --rocm are mutually exclusive" >&2
    exit 2
fi
if [[ $STUDIO -eq 1 && $PASCAL -eq 0 ]]; then
    echo "--studio is only wired up for --pascal here (CI builds the published Studio image)" >&2
    exit 2
fi

CONTAINER_ENGINE="${CONTAINER_ENGINE:-}"
if [[ -z "$CONTAINER_ENGINE" ]]; then
    if command -v docker >/dev/null 2>&1; then CONTAINER_ENGINE=docker
    elif command -v podman >/dev/null 2>&1; then CONTAINER_ENGINE=podman
    else echo "neither docker nor podman found (set CONTAINER_ENGINE)" >&2; exit 1
    fi
fi
# podman build has no --progress; buildah streams plain output already
PROGRESS_ARGS=()
[[ "$(basename "$CONTAINER_ENGINE")" == podman ]] || PROGRESS_ARGS=(--progress=plain)
if [[ -n "$ROCM_GFX" && $ROCM -eq 0 ]]; then
    echo "--gfx / ROCM_GFX only applies to --rocm builds" >&2
    exit 2
fi

TAG="${TAG:-latest}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
UNSLOTH_REF="${UNSLOTH_REF:-main}"
UNSLOTH_ZOO_REF="${UNSLOTH_ZOO_REF:-main}"
UNSLOTH_NOTEBOOKS_REF="${UNSLOTH_NOTEBOOKS_REF:-main}"
if [[ $ROCM -eq 1 ]]; then
    IMAGE_NAME="${IMAGE_NAME:-unsloth-rocm}"
    # 7.2 is the floor: rocm6.4 tops out below what unsloth-zoo needs, and RDNA4 needs 7.x.
    ROCM_VERSION="${ROCM_VERSION:-7.2.4}"
    TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/rocm${ROCM_VERSION%.*}}"
elif [[ $PASCAL -eq 1 ]]; then
    IMAGE_NAME="${IMAGE_NAME:-unsloth-pascal}"
    CUDA_VERSION="${CUDA_VERSION:-12.6.3}"
    UBUNTU_VERSION="${UBUNTU_VERSION:-24.04}"
    CUDA_FAMILY=cu126
    # torch cu126 covers sm_50-90; keep Pascal first. Override to shrink build time.
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0+PTX}"
    LLAMA_CUDA_ARCHS="${LLAMA_CUDA_ARCHS:-60;61;70;75;80;86;89;90}"
else
    IMAGE_NAME="${IMAGE_NAME:-unsloth-blackwell}"
    CUDA_VERSION="${CUDA_VERSION:-12.8.1}"
    UBUNTU_VERSION="${UBUNTU_VERSION:-24.04}"
fi

# Resolve refs to commits: docker caches RUN layers by command string, so main never rebuilds.
resolve_git_ref() {
    local repo="$1" ref="$2" ls_out sha
    printf '%s' "$ref" | grep -Eq '^[0-9a-f]{40}$' && { printf '%s' "$ref"; return 0; }
    command -v git >/dev/null 2>&1 || { printf '%s' "$ref"; return 0; }
    # ls-remote fails only when the remote is unreachable; warn and pass the name through.
    # Also ask for ${ref}^{}: an annotated tag's own sha is not a commit, so uv refuses it.
    if ! ls_out="$(git ls-remote "$repo" "$ref" "${ref}^{}" 2>/dev/null)"; then
        echo "warning: ${repo} unreachable; passing mutable ref '${ref}' (docker may reuse a cached layer)" >&2
        printf '%s' "$ref"
        return 0
    fi
    sha="$(printf '%s\n' "$ls_out" | awk 'NR==1{s=$1; r=$2} $2==r"^{}"{s=$1} END{print s}')"
    [ -n "$sha" ] || sha="$ref"     # not a branch/tag: a short sha or already-gone ref
    printf '%s' "$sha"
}
UNSLOTH_REF="$(resolve_git_ref https://github.com/unslothai/unsloth "$UNSLOTH_REF")"
UNSLOTH_ZOO_REF="$(resolve_git_ref https://github.com/unslothai/unsloth-zoo "$UNSLOTH_ZOO_REF")"
# Freeze the notebooks ref for the same layer-cache reason. Dockerfile.rocm carries neither
# the notebooks nor the llama.cpp prebuilt.
if [[ $ROCM -eq 0 ]]; then
UNSLOTH_NOTEBOOKS_REF="$(resolve_git_ref https://github.com/unslothai/notebooks "$UNSLOTH_NOTEBOOKS_REF")"

# Resolved to a concrete tag so layer caching is correct; pin with LLAMA_PREBUILT_TAG.
resolve_latest_llama_tag() {
    curl -fsSL -o /dev/null -w '%{url_effective}' \
        "https://github.com/unslothai/llama.cpp/releases/latest" 2>/dev/null \
        | sed -n 's#.*/releases/tag/##p'
}
if [ -z "${LLAMA_PREBUILT_TAG:-}" ]; then
    LLAMA_PREBUILT_TAG="$(resolve_latest_llama_tag || true)"
    if [ -n "$LLAMA_PREBUILT_TAG" ]; then
        echo "Resolved latest llama.cpp release: ${LLAMA_PREBUILT_TAG}"
    else
        LLAMA_PREBUILT_TAG="latest"
        echo "Could not resolve latest llama.cpp tag here; passing 'latest' (resolved inside the build)"
    fi
fi
fi

if [[ $ROCM -eq 1 ]]; then
    echo "Building ${IMAGE_NAME}:${TAG}  [AMD ROCm]"
    echo "  ROCm           ${ROCM_VERSION}  Python ${PYTHON_VERSION}"
    if [[ "$ROCM_GFX" == gfx906 ]]; then
        echo "  torch index    ${TORCH_INDEX_URL} (gfx906: no bitsandbytes)"
    elif [[ -n "$ROCM_GFX" ]]; then
        echo "  torch index    AMD per-arch wheels for ${ROCM_GFX} (repo.amd.com/rocm/whl)"
    else
        echo "  torch index    ${TORCH_INDEX_URL}"
    fi
    echo "  unsloth        @${UNSLOTH_REF}"
    echo "  unsloth-zoo    @${UNSLOTH_ZOO_REF}"
    echo

    DOCKER_BUILDKIT=1 "$CONTAINER_ENGINE" build \
        "${PROGRESS_ARGS[@]}" \
        -f Dockerfile.rocm \
        --build-arg ROCM_VERSION="${ROCM_VERSION}" \
        --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
        --build-arg TORCH_INDEX_URL="${TORCH_INDEX_URL}" \
        --build-arg ROCM_GFX="${ROCM_GFX}" \
        --build-arg UNSLOTH_REF="${UNSLOTH_REF}" \
        --build-arg UNSLOTH_ZOO_REF="${UNSLOTH_ZOO_REF}" \
        -t "${IMAGE_NAME}:${TAG}" \
        .

    echo
    echo "Built ${IMAGE_NAME}:${TAG}"
    echo
    echo "Smoke test on an AMD host (run.sh defaults to the published image, so name this one):"
    echo "  UNSLOTH_IMAGE=${IMAGE_NAME}:${TAG} UNSLOTH_WORKSPACE_VOLUME= bash run.sh --rocm python /workspace/smoke_test_rocm.py"
    exit 0
fi

echo "Building ${IMAGE_NAME}:${TAG}"
echo "  CUDA           ${CUDA_VERSION}  Ubuntu ${UBUNTU_VERSION}  Python ${PYTHON_VERSION}"
echo "  unsloth        @${UNSLOTH_REF}"
echo "  unsloth-zoo    @${UNSLOTH_ZOO_REF}"
echo "  llama.cpp      ${LLAMA_PREBUILT_TAG}"
echo "  notebooks      @${UNSLOTH_NOTEBOOKS_REF}"
# Read the arch list from the Dockerfile rather than repeating it.
ARCH_LIST="$(sed -n 's/^[[:space:]]*\(ARG[[:space:]]\+\)\{0,1\}TORCH_CUDA_ARCH_LIST="\([^"]*\)".*/\2/p' \
             Dockerfile | head -n1)"
# --pascal (or an explicit override) passes its own list; default builds pass nothing
EXTRA_ARGS=()
# (only under --pascal: an exported TORCH_CUDA_ARCH_LIST must not leak into default builds)
if [[ $PASCAL -eq 1 ]]; then
    ARCH_LIST="$TORCH_CUDA_ARCH_LIST"
    EXTRA_ARGS+=(--build-arg TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}")
fi
if [[ -n "${CUDA_FAMILY:-}" ]]; then
    echo "  torch family   ${CUDA_FAMILY}"
    EXTRA_ARGS+=(--build-arg CUDA_FAMILY="${CUDA_FAMILY}")
fi
if [[ -n "${LLAMA_CUDA_ARCHS:-}" ]]; then
    echo "  llama.cpp      source build for CUDA archs ${LLAMA_CUDA_ARCHS}"
    EXTRA_ARGS+=(--build-arg LLAMA_CUDA_ARCHS="${LLAMA_CUDA_ARCHS}")
fi
echo "  arch list      ${ARCH_LIST:-unknown}"
echo

DOCKER_BUILDKIT=1 "$CONTAINER_ENGINE" build \
    "${PROGRESS_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    --build-arg CUDA_VERSION="${CUDA_VERSION}" \
    --build-arg UBUNTU_VERSION="${UBUNTU_VERSION}" \
    --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
    --build-arg UNSLOTH_REF="${UNSLOTH_REF}" \
    --build-arg UNSLOTH_ZOO_REF="${UNSLOTH_ZOO_REF}" \
    --build-arg LLAMA_PREBUILT_TAG="${LLAMA_PREBUILT_TAG}" \
    --build-arg UNSLOTH_NOTEBOOKS_REF="${UNSLOTH_NOTEBOOKS_REF}" \
    -t "${IMAGE_NAME}:${TAG}" \
    .

echo
echo "Built ${IMAGE_NAME}:${TAG}"
echo

if [[ $STUDIO -eq 1 ]]; then
    UNSLOTH_STUDIO_REF="${UNSLOTH_STUDIO_REF:-$UNSLOTH_REF}"
    echo "Building ${IMAGE_NAME}:${TAG}-studio on top of ${IMAGE_NAME}:${TAG}"
    DOCKER_BUILDKIT=1 "$CONTAINER_ENGINE" build \
        "${PROGRESS_ARGS[@]}" \
        -f Dockerfile.studio \
        --build-arg BASE_IMAGE="${IMAGE_NAME}:${TAG}" \
        --build-arg TORCH_FAMILY_OVERRIDE="${CUDA_FAMILY:-}" \
        --build-arg STUDIO_IMAGE_NAME_OVERRIDE="${IMAGE_NAME}:${TAG}-studio" \
        --build-arg UNSLOTH_STUDIO_REF="${UNSLOTH_STUDIO_REF}" \
        --build-arg UNSLOTH_STUDIO_ZOO_REF="${UNSLOTH_ZOO_REF}" \
        --build-arg LLAMA_PREBUILT_TAG="${LLAMA_PREBUILT_TAG}" \
        -t "${IMAGE_NAME}:${TAG}-studio" \
        .
    echo
    echo "Built ${IMAGE_NAME}:${TAG}-studio"
    echo
fi

# A failing nvidia-smi prints its error on stdout.
HOST_GPU=""
if HOST_GPU_QUERY="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"; then
    HOST_GPU="$(printf '%s\n' "$HOST_GPU_QUERY" | head -1)"
fi
echo "Smoke test on this host${HOST_GPU:+ (${HOST_GPU})}:"
echo "  docker run --rm --gpus all ${IMAGE_NAME}:${TAG} python /workspace/smoke_test.py"
echo "  podman run --rm --device nvidia.com/gpu=all ${IMAGE_NAME}:${TAG} python /workspace/smoke_test.py"
echo
echo "On another host, the same command after:"
echo "  docker pull ${IMAGE_NAME}:${TAG}   # or: ${CONTAINER_ENGINE} save ${IMAGE_NAME}:${TAG} | ssh host ${CONTAINER_ENGINE} load"
