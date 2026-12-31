# syntax=docker/dockerfile:1
# Build SGLang and its kernel from the release's framework source by default.
# docker build -f docker/ppu.Dockerfile --target runtime -t sglang-ppu:release-v1.0.1 .
# docker build -f docker/ppu.Dockerfile --target framework -t sglang-ppu-dev:release-v1.0.1 .
#
# Based on docker/ppu.Dockerfile from v0.5.21, retaining wheel preparation and
# framework/runtime targets.
# Use CUDA-compatible PPU wheels; source mode builds SGLang/kernel, while router remains precompiled.
# NVIDIA-only components and kernels-community CUDA cubins are not installed.
ARG PPU_BASE_IMAGE=pkg.flytiger-eco.com/docker_release/pytorch:2.13.0-ubuntu24.04-cuda13.0-py312-v2.2.2
# The SGLang wheel provides runtime_common/tracing extras; install ray for the DeepGEMM tuner.
# Avoid CUDA diffusion dependencies from all and torch-for-sail/triton-for-sail
# wrapper distributions from all_sail.
ARG BUILD_TYPE=runtime_common,tracing
ARG SGLANG_INSTALL_MODE=source
ARG SGLANG_REPOSITORY=https://github.com/t-head/sglang-for-sail.git
ARG SGLANG_REF=sail/v1.0.1
# CI can pin a source commit to keep source, cache and image metadata consistent.
ARG SGLANG_SOURCE_COMMIT=
# Packages mode requires a batch date, wheel URL, or package version for each wheel.
ARG SGLANG_VER_OR_URL
ARG SGL_KERNEL_VER_OR_URL
# Match the framework's pyproject_other.toml.
ARG TRANSFORMERS_VERSION=5.19.0
ARG DEEPSEEK_RECIPE_VERSION=0.2.3
ARG PIP_DEFAULT_INDEX
ARG PPU_PIP_INDEX=https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple
ARG UBUNTU_MIRROR
ARG MAX_JOBS=16
ARG FFMPEG_VERSION=7.1.3
ARG FFMPEG_SHA256=e0b04c4b43d7e6d67cb6710334fb513adf13ac860532f30e1d0ac4c231f232fb
# Pin PPU package versions and wheel URLs to prevent upstream CUDA package selection.
# Retain sailify for JIT compilation.
ARG PPU_PACKAGES="\
    acext==1.1.0+v0.2.0.ppu2.2.0 \
    cpm-kernels==1.0.11+v0.1.0.ppu2.2.0 \
    cuda-bindings==13.0.0+v0.1.0.ppu2.2.0 \
    cuda-python==13.0.0+v0.1.0.ppu2.2.0 \
    deep_ep==2.3.0+v0.1.0.ppu2.2.1 \
    deep_gemm==1.1.0+v1.2.0.ppu2.2.2 \
    fast-hadamard-transform==1.0.4.post1+v0.1.0.ppu2.2.0 \
    flash_mla==2.1.0+v1.1.0.ppu2.2.1 \
    flash_attn==2.8.2+v1.0.0.ppu2.2.1 \
    flash_attn_3==3.0.0+v1.0.0.ppu2.2.1 \
    flashinfer_python==0.6.18+v0.2.0.ppu2.2.0 \
    mooncake==0.3.12.post1+v0.1.0.ppu2.2.0 \
    msa-for-sail==0.1.1+v0.1.2.ppu2.2.2 \
    deep_select==1.0.1+v1.0.1.ppu2.2.1 \
    numba==0.68.0+v0.1.0.ppu2.2.2 \
    pla==1.2.0+ppu2.2.2 \
    nvidia-dali-cuda130==1.53.0+v0.1.0.ppu2.2.0 \
    sailify==1.0.0+ppu2.2.1 \
    sglang_router==0.3.2+v0.1.0.ppu2.2.0 \
    sgl-router==0.1.0 \
    tilelang==0.1.12+v0.1.0.ppu2.2.0 \
    torch_memory_saver==0.0.9+v0.1.0.ppu2.2.0 \
    torchao==0.17.0+v0.1.0.ppu2.2.0 \
    torchcodec==0.15.0+v0.1.0.ppu2.2.0 \
    triton==3.7.1+v0.1.0.ppu2.2.0"
# The base image provides torch/torchvision; only add torchaudio.
ARG PPU_TORCH_PACKAGES="torchaudio==2.11.0+v0.1.0.ppu2.2.0"

FROM ${PPU_BASE_IMAGE} AS base

ARG PIP_DEFAULT_INDEX
ARG UBUNTU_MIRROR
ARG NVSHMEM_TARBALL_URL=https://pkg.flytiger-eco.com/artifactory/generic-local/NVSHMEM/v2.3.0/nvshmem-3.7.2-v13_ubuntu2404-v2.3.0.tar.gz
ARG NCCL_TARBALL_URL=https://pkg.flytiger-eco.com/artifactory/generic-local/NCCL/v2.3.0/nccl-2.30.4-v13_ubuntu2404_sdk-v2.3.0.tar.gz
ARG NCCL_SHA256=7a19f31f627dc4633c87ac9364f07def105bcbdf82ed9af867a5e505c5bcb384

# Use the base image interpreter containing SAIL torch, without a separate venv.
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_EXTRA_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    PPU_SDK=/usr/local/PPU_SDK \
    PPU_HOME=/usr/local/PPU_SDK
# Preserve the base image's CUDA_HOME/CUDA_PATH for its actual compiler mode.
ENV PATH="${PPU_SDK}/bin:${PATH}" \
    LD_LIBRARY_PATH="${PPU_SDK}/lib:${LD_LIBRARY_PATH}"

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Support both sources.list and deb822 ubuntu.sources on Ubuntu 24.04.
RUN if [ -n "$UBUNTU_MIRROR" ]; then \
        for f in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do \
            if [ -f "$f" ]; then \
                sed -i -e "s|http://.*archive.ubuntu.com|$UBUNTU_MIRROR|g" \
                       -e "s|http://.*security.ubuntu.com|$UBUNTU_MIRROR|g" "$f"; \
            fi; \
        done; \
    fi

RUN --mount=type=cache,target=/var/cache/apt,id=ppu-base-apt \
    apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    netcat-openbsd \
    unzip \
    curl \
    wget \
    git \
    git-lfs \
    lsof \
    locales \
    build-essential \
    cmake \
    nasm \
    zlib1g-dev \
    pkg-config \
    patchelf \
    ccache \
    libssl-dev \
    protobuf-compiler \
    libprotobuf-dev \
    libnuma1 \
    libnuma-dev \
    numactl \
    ffmpeg \
    libgl1 \
    libglib2.0-0t64 \
    libibverbs1 \
    libibverbs-dev \
    librdmacm1 \
    libibumad3 \
    ibverbs-providers \
    rdma-core \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# DeepEP needs ncclTeamWorld and other device APIs missing from the base wrapper.
# Only replace the wrapper when its bundled PCCL matches the base image.
RUN curl --fail --location --retry 3 --connect-timeout 30 \
        "${NCCL_TARBALL_URL}" -o /tmp/nccl.tar.gz \
    && echo "${NCCL_SHA256}  /tmp/nccl.tar.gz" | sha256sum -c - \
    && mkdir -p /tmp/nccl \
    && tar -xzf /tmp/nccl.tar.gz -C /tmp/nccl --strip-components=1 \
    && cmp /tmp/nccl/lib/libpccl.so.2 /usr/local/pccl/lib/libpccl.so.2 \
    && rm -rf /usr/local/pccl/nccl_wrapper \
    && mv /tmp/nccl/nccl_wrapper /usr/local/pccl/nccl_wrapper \
    && rm -rf /tmp/nccl /tmp/nccl.tar.gz

# Install NVSHMEM and expose its environment to later build stages and runtime.
RUN mkdir -p /opt/nvshmem \
    && curl --fail --location --retry 3 --connect-timeout 30 \
        "${NVSHMEM_TARBALL_URL}" -o /tmp/nvshmem.tar.gz \
    && tar -xzf /tmp/nvshmem.tar.gz -C /opt/nvshmem --strip-components=1 \
    && rm -f /tmp/nvshmem.tar.gz \
    && if [ ! -f /opt/nvshmem/envsetup.sh ]; then \
        nvshmem_envsetup="$(find /opt/nvshmem -maxdepth 3 -type f -name envsetup.sh | head -n 1)" \
        && test -n "${nvshmem_envsetup}" \
        && ln -s "${nvshmem_envsetup}" /opt/nvshmem/envsetup.sh; \
    fi \
    && source /opt/nvshmem/envsetup.sh \
    && printf 'if [ -r /opt/nvshmem/envsetup.sh ]; then . /opt/nvshmem/envsetup.sh >/dev/null 2>&1; fi\n' > /opt/nvshmem/envsetup.bash \
    && printf '. /opt/nvshmem/envsetup.bash\n' > /etc/profile.d/nvshmem.sh \
    && chmod 644 /opt/nvshmem/envsetup.bash /etc/profile.d/nvshmem.sh
# Source through a silent wrapper: envsetup.sh echoes status text that would pollute
# stdout of every non-interactive bash (bash -c) and break scripts capturing output.
ENV BASH_ENV=/opt/nvshmem/envsetup.bash
# Direct Python invocations (including docker exec) do not source BASH_ENV.
ENV LD_LIBRARY_PATH="/opt/nvshmem/nvshmem_wrapper/lib:/opt/nvshmem/lib:${LD_LIBRARY_PATH}"

RUN if [ -n "${PIP_DEFAULT_INDEX}" ]; then \
        python3 -m pip config set global.index-url "${PIP_DEFAULT_INDEX}"; \
    fi

# Keep the base image Torch build; disable build isolation for PPU wrappers.
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_EXTRA_INDEX_URL='' python3 -m pip install --upgrade pip \
    && PIP_EXTRA_INDEX_URL='' python3 -m pip install \
        "setuptools>=75" \
        "setuptools-rust>=1.11" \
        "setuptools-scm>=8" \
        wheel packaging ninja pybind11 cython scikit-build-core \
    && python3 -c "import platform, sys, torch; from torch.utils import cpp_extension; assert sys.version_info[:2] == (3, 12); assert platform.machine() == 'x86_64'; assert torch.version.cuda is not None and not getattr(cpp_extension, 'IS_PPU_EXTENSION', False), 'CUDA-compatible PPU Torch is required'; print('base torch:', torch.__version__, 'cuda:', torch.version.cuda, 'sail:', getattr(torch.version, 'sail', None), 'native PPU extensions:', getattr(cpp_extension, 'IS_PPU_EXTENSION', False))"

RUN locale-gen en_US.UTF-8
ENV LANG=en_US.UTF-8 \
    LANGUAGE=en_US:en \
    LC_ALL=en_US.UTF-8

FROM base AS ffmpeg_builder

ARG MAX_JOBS
ARG FFMPEG_VERSION
ARG FFMPEG_SHA256

WORKDIR /build/ffmpeg
RUN curl --fail --location --retry 3 --connect-timeout 30 \
        "https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/refs/tags/n${FFMPEG_VERSION}" \
        -o /tmp/ffmpeg.tar.gz \
    && echo "${FFMPEG_SHA256}  /tmp/ffmpeg.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/ffmpeg.tar.gz --strip-components=1 \
    && ./configure --prefix=/opt/ffmpeg7 \
        --enable-shared --disable-static --disable-programs \
        --disable-doc --disable-debug --disable-autodetect --enable-zlib \
    && make -j"${MAX_JOBS}" \
    && make install

########################################################
# STAGE 1: Prepare PPU dependencies and SGLang/kernel wheels; router remains precompiled
########################################################
FROM base AS ppu_wheels_builder

ARG PPU_PIP_INDEX
ARG MAX_JOBS
ARG PPU_PACKAGES
ARG PPU_TORCH_PACKAGES
ARG SGLANG_INSTALL_MODE
ARG SGLANG_VER_OR_URL
ARG SGL_KERNEL_VER_OR_URL

WORKDIR /build

RUN case "${SGLANG_INSTALL_MODE}" in \
        packages|source) ;; \
        *) echo "SGLANG_INSTALL_MODE must be packages or source" >&2; exit 1 ;; \
    esac

# Process packages individually to identify failures. Some PPU sdists use
# os.rename to move prebuilt wheels; disable pip cache to keep temporary files
# and output on the same filesystem and avoid EXDEV.
RUN source "${PPU_SDK}/envsetup.sh" ppu \
    && resolve_wheel_spec() { \
        local package="$1" value="$2"; \
        value="${value#"${value%%[![:space:]]*}"}"; \
        value="${value%"${value##*[![:space:]]}"}"; \
        if [[ -z "${value}" || "${value}" == *[[:space:]]* ]]; then \
            printf '%s version/date/URL must be non-empty and contain no whitespace\n' "${package}" >&2; \
            return 1; \
        fi; \
        if [[ "${value}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{4}$ ]]; then \
            python3 -c 'import re, sys, urllib.parse, urllib.request; \
package, date = sys.argv[1:3]; \
base = f"https://pkg.flytiger-eco.com/artifactory/pypi_tmp/{date}/"; \
html = urllib.request.urlopen(base, timeout=60).read().decode("utf-8"); \
matches = sorted({urllib.parse.urljoin(base, href) for href in re.findall(r"href=\"([^\"]+\.whl)\"", html) if urllib.parse.urlparse(href).path.rsplit("/", 1)[-1].startswith(package + "-")}); \
assert len(matches) == 1, f"Expected exactly one {package} wheel in {base}, found {len(matches)}"; \
print(matches[0])' "${package}" "${value}"; \
        elif [[ "${value}" == http://* || "${value}" == https://* ]]; then \
            printf '%s\n' "${value}"; \
        else \
            printf '%s==%s\n' "${package}" "${value}"; \
        fi; \
    } \
    && sglang_spec="" \
    && sgl_kernel_spec="" \
    && if [ "${SGLANG_INSTALL_MODE}" = packages ]; then \
        sglang_spec="$(resolve_wheel_spec sglang "${SGLANG_VER_OR_URL}")" \
        && sgl_kernel_spec="$(resolve_wheel_spec sglang_kernel "${SGL_KERNEL_VER_OR_URL}")"; \
    fi \
    && mkdir -p /wheels \
    && for spec in ${PPU_PACKAGES} ${PPU_TORCH_PACKAGES} ${sglang_spec} ${sgl_kernel_spec}; do \
        if [ "${SGLANG_INSTALL_MODE}" = source ]; then \
            case "${spec,,}" in \
                sglang|sglang[=\<\>!~\[]*|*/sglang-*.whl) continue ;; \
                sglang[-_.]kernel|sglang[-_.]kernel[=\<\>!~\[]*|*/sglang[-_]kernel-*.whl) continue ;; \
            esac; \
        fi; \
        echo "==> Building ${spec}" \
        && MAX_JOBS=${MAX_JOBS} PIP_EXTRA_INDEX_URL='' python3 -m pip wheel \
            --no-cache-dir --no-deps --no-build-isolation \
            --index-url "${PPU_PIP_INDEX}" --wheel-dir /wheels "${spec}" \
        || exit 1; \
    done \
    && ls -l /wheels

# Share Rust setup with the dev image without adding Rust to the runtime image.
COPY <<'BASH' /build/rust/ensure.sh
set -eo pipefail
# Reuse working toolchains to avoid in-place updates across OverlayFS layers.
if ! rustc --version >/dev/null 2>&1 || ! cargo --version >/dev/null 2>&1; then
    pin="$(dirname "$0")/rust-toolchain.toml"
    if [[ -f "$pin" ]]; then
        channel="$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["toolchain"]["channel"])' "$pin")"
    else
        # A packages-mode dev build has no framework checkout.
        channel=1.92
    fi
    if ! (command -v rustup && command -v rustc && command -v cargo) >/dev/null; then
        curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
            | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none
    fi
    rustup default "$channel"
fi
rustc --version
cargo --version
BASH

ARG SGLANG_REPOSITORY
ARG SGLANG_REF
ARG SGLANG_SOURCE_COMMIT

# Use the platform pyproject to avoid NVIDIA-only dependencies or replacing platform Torch.
# Consume the source commit in a separate layer to preserve other PPU wheel caches.
RUN if [ "${SGLANG_INSTALL_MODE}" = source ]; then \
        git clone --branch "${SGLANG_REF}" --single-branch \
            "${SGLANG_REPOSITORY}" /build/sglang \
        && if [ -n "${SGLANG_SOURCE_COMMIT}" ]; then \
            git -C /build/sglang fetch origin "${SGLANG_SOURCE_COMMIT}" \
            && git -C /build/sglang checkout --detach "${SGLANG_SOURCE_COMMIT}"; \
        fi \
        && git -C /build/sglang submodule update --init --recursive \
        && git -C /build/sglang rev-parse HEAD \
        && cp /build/sglang/rust/rust-toolchain.toml /build/rust/ \
        && export PATH="/root/.cargo/bin:${PATH}" \
        && bash /build/rust/ensure.sh \
        && cp /build/sglang/python/pyproject_other.toml /build/sglang/python/pyproject.toml \
        && cp /build/sglang/README.md /build/sglang/LICENSE /build/sglang/python/ \
        && MAX_JOBS=${MAX_JOBS} CARGO_BUILD_JOBS=${MAX_JOBS} PIP_EXTRA_INDEX_URL='' python3 -m pip wheel \
            --no-cache-dir --no-deps --no-build-isolation \
            --wheel-dir /wheels /build/sglang/python \
        || exit 1; \
    fi

# Reuse the release workflow's CUDA-compatible AOT conversion for the same source checkout.
# Preserve directory depth for the converter's default path initialization.
COPY scripts/cudafy_sail_sglang.py /build/scripts/cudafy_sail_sglang.py
RUN if [ "${SGLANG_INSTALL_MODE}" = source ]; then \
        cd /build/sglang/python/sglang/kernels/aot \
        && test -f setup_sail.py \
        && python3 /build/scripts/cudafy_sail_sglang.py --file setup_sail.py \
        && cp pyproject_sail.toml pyproject.toml \
        && MAX_JOBS=${MAX_JOBS} python3 setup_sail.py bdist_wheel --dist-dir /wheels \
        && set -- /wheels/sglang_kernel-*.whl \
        && test "$#" -eq 1 && test -f "$1" \
        || exit 1; \
    fi

# Wrapper sdists such as mooncake may produce wheel filenames that differ from
# their .dist-info project names. Normalize filenames using actual metadata;
# subsequent constraints are also generated from installed distributions.
RUN python3 -c 'import glob, os, zipfile; \
[os.rename(w, os.path.join("/wheels", d.split("-")[0] + "-" + os.path.basename(w).split("-", 1)[1])) \
 for w in glob.glob("/wheels/*.whl") \
 for d in {n.split("/")[0] for n in zipfile.ZipFile(w).namelist() if n.endswith(".dist-info/METADATA")} \
 if d.split("-")[0] != os.path.basename(w).split("-")[0]]' \
    && ls -l /wheels

########################################################
# STAGE 2: Install PPU wheels and SGLang runtime dependencies
########################################################
FROM base AS ppu_deps

ARG BUILD_TYPE
ARG PPU_PIP_INDEX
ARG TRANSFORMERS_VERSION
ARG DEEPSEEK_RECIPE_VERSION

WORKDIR /sgl-workspace

COPY --from=ffmpeg_builder /opt/ffmpeg7/lib /opt/ffmpeg7/lib
ENV LD_LIBRARY_PATH="/opt/ffmpeg7/lib:${LD_LIBRARY_PATH}"

COPY --from=ppu_wheels_builder /wheels /tmp/wheels/ppu
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_EXTRA_INDEX_URL='' python3 -m pip install --no-deps /tmp/wheels/ppu/*.whl \
    && for w in /tmp/wheels/ppu/*.whl; do \
        basename "$w" | cut -d- -f1; \
    done > /sgl-workspace/ppu_requirements.txt

# Generate constraints from installed versions: URLs are not ordinary version
# constraints, and dev/beta wheels cannot use the stable pins from v0.5.21.
# Freeze the torch family and all PPU wheels to prevent replacement during
# resolution, while allowing generic dependencies to meet current requirements.
RUN python3 -c 'from importlib.metadata import version; from pathlib import Path; \
names = {"torch", "torchvision", "torchaudio"} | set(Path("/sgl-workspace/ppu_requirements.txt").read_text().split()); \
print("\n".join(f"{n}=={version(n)}" for n in sorted(names)))' > /sgl-workspace/ppu_constraints.txt \
    && cat /sgl-workspace/ppu_constraints.txt

# Resolve extras from the selected SGLang wheel using the same dependency installation flow.
# Keep all PPU wheels available to the resolver to prevent index replacement.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.cache/uv \
    PIP_EXTRA_INDEX_URL='' python3 -m pip install uv \
    && echo "pyarrow<26" >> /sgl-workspace/ppu_constraints.txt \
    && echo "transformers==${TRANSFORMERS_VERSION}" >> /sgl-workspace/ppu_constraints.txt \
    && echo "sgl-deepseek-recipe==${DEEPSEEK_RECIPE_VERSION}" >> /sgl-workspace/ppu_constraints.txt \
    && set -- /tmp/wheels/ppu/sglang-*.whl \
    && test "$#" -eq 1 && test -f "$1" \
    && UV_INDEX='' UV_EXTRA_INDEX_URL='' uv pip install --system \
        --no-config \
        $(grep '==' /sgl-workspace/ppu_constraints.txt | cut -d= -f1 | sed 's/^/--only-binary /') \
        -c /sgl-workspace/ppu_constraints.txt \
        -r /sgl-workspace/ppu_requirements.txt \
        --index-url "${PPU_PIP_INDEX}" \
        --extra-index-url https://pypi.org/simple \
        --index-strategy unsafe-best-match \
        --find-links /tmp/wheels/ppu \
        "${1}[${BUILD_TYPE}]" ray \
        "sgl-deepseek-recipe==${DEEPSEEK_RECIPE_VERSION}" "transformers==${TRANSFORMERS_VERSION}" \
    && rm -rf /tmp/wheels \
    && python3 -m pip list --format=freeze > /sgl-workspace/constraints.txt

########################################################
# STAGE 3: Verify the wheel installation for the selected mode
########################################################
FROM ppu_deps AS sglang_install

ARG TRANSFORMERS_VERSION
ARG DEEPSEEK_RECIPE_VERSION
ARG FLYTIGER_SGLANG_WHL_URL
ARG FLYTIGER_SGLANG_KERNEL_WHL_URL

WORKDIR /sgl-workspace
RUN mkdir -p /sgl-workspace/sglang /root/.cache/huggingface /root/.cache/sglang \
    && python3 -c "import sglang, sglang_router, torch, deepseek_recipe; from importlib.metadata import version; assert version('transformers') == '${TRANSFORMERS_VERSION}'; assert version('sgl-deepseek-recipe') == '${DEEPSEEK_RECIPE_VERSION}'; print('sglang:', sglang.__version__, 'sglang-kernel:', version('sglang-kernel'), 'sglang-router:', version('sglang-router'), 'sgl-router:', version('sgl-router'), 'torch:', torch.__version__, 'transformers:', version('transformers'), 'sgl-deepseek-recipe:', version('sgl-deepseek-recipe'))"

RUN python3 -c "from torchcodec.decoders import AudioDecoder, VideoDecoder; from importlib.metadata import version; print('TorchCodec audio/video decoders loaded successfully:', version('torchcodec'))"
RUN ["python3", "-c", "import torch, deep_ep; from deep_ep import Buffer, ElasticBuffer; print('DeepEP loaded successfully:', deep_ep.__file__)"]

# Check the resolved versions and load native extensions before publishing either target.
RUN python3 - <<'PY'
from importlib.metadata import requires, version
from packaging.requirements import Requirement

versions = {name: version(name) for name in ("numpy", "scipy", "numba", "llvmlite")}
print(" ".join(f"{name}=={value}" for name, value in versions.items()), flush=True)

for package in ("numba", "scipy", "mistral-common"):
    for spec in requires(package) or []:
        requirement = Requirement(spec)
        name = requirement.name.lower()
        if name not in ("numpy", "llvmlite"):
            continue
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        if versions[name] not in requirement.specifier:
            raise RuntimeError(f"{package} requires {requirement}, found {name}=={versions[name]}")

import numba
import scipy.linalg
PY

ENV SGLANG_RUST_BUILD_MODE=never \
    FLYTIGER_SGLANG_WHL_URL="${FLYTIGER_SGLANG_WHL_URL}" \
    FLYTIGER_SGLANG_KERNEL_WHL_URL="${FLYTIGER_SGLANG_KERNEL_WHL_URL}"

########################################################
# Framework Image (dev)
########################################################
FROM sglang_install AS framework

WORKDIR /sgl-workspace

RUN --mount=type=cache,target=/var/cache/apt,id=ppu-framework-apt \
    apt-get update && apt-get install -y --no-install-recommends \
    gdb ninja-build vim tmux htop zsh tree silversearcher-ag less infiniband-diags perftest \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

ENV PATH="/root/.cargo/bin:${PATH}"
RUN --mount=type=bind,from=ppu_wheels_builder,source=/build/rust,target=/build/rust \
    bash /build/rust/ensure.sh

RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_EXTRA_INDEX_URL='' python3 -m pip install -c /sgl-workspace/constraints.txt \
    pre-commit pytest black isort icdiff uv py-spy pandas matplotlib tabulate

COPY docker/configs/opt/.vimrc /root/.vimrc
COPY docker/configs/opt/.tmux.conf /root/.tmux.conf

WORKDIR /sgl-workspace/sglang
CMD ["/bin/bash"]

########################################################
# Runtime Image: retain the SDK toolchain for DeepGEMM/MSA/Triton JIT
########################################################
FROM sglang_install AS runtime

WORKDIR /sgl-workspace/sglang

# Keep build provenance at the end so metadata changes do not invalidate layers.
ARG SGLANG_BUILD_COMMIT=unknown
ARG SGLANG_BUILD_URL=
ARG SGLANG_IMAGE_TAG=local/sglang-ppu:release-v1.0.1
ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT:-unknown} \
    SGLANG_BUILD_URL=${SGLANG_BUILD_URL:-} \
    SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG:-local/sglang-ppu:release-v1.0.1}
LABEL org.opencontainers.image.source="https://github.com/t-head/sglang-for-sail" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" \
      org.opencontainers.image.version="${SGLANG_IMAGE_TAG}" \
      org.opencontainers.image.url="${SGLANG_BUILD_URL}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" \
      ai.sglang.build.url="${SGLANG_BUILD_URL}" \
      ai.sglang.image.tag="${SGLANG_IMAGE_TAG}"

CMD ["/bin/bash"]
