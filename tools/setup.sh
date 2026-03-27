#!/usr/bin/env bash
set -euo pipefail

# `fenics-dolfinx` 0.10.x is not available from the default Ubuntu apt repos
# or the public PyPI index, so the solver stack comes from conda-forge here.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAMBA_BIN="${MAMBA_BIN:-$HOME/.local/bin/micromamba}"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${XDG_DATA_HOME:-$HOME/.local/share}/op-highfidelity/micromamba}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${XDG_DATA_HOME:-$HOME/.local/share}/op-highfidelity/codex-env}"
MICROMAMBA_URL="${MICROMAMBA_URL:-https://micro.mamba.pm/api/micromamba/linux-64/latest}"
MICROMAMBA_FALLBACK_URL="${MICROMAMBA_FALLBACK_URL:-https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
FENICS_DOLFINX_VERSION="${FENICS_DOLFINX_VERSION:-0.10.0}"
ADIOS4DOLFINX_VERSION="${ADIOS4DOLFINX_VERSION:-0.10.0.post0}"
MULTIPHENICSX_REF="${MULTIPHENICSX_REF:-4dacb0432dc8b4620e6df858727617e9f1729981}"
MULTIPHENICSX_EXTRAS="${MULTIPHENICSX_EXTRAS:-tutorials}"
MULTIPHENICSX_DIR="${MULTIPHENICSX_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/op-highfidelity/multiphenicsx}"
SKIP_APT="${SKIP_APT:-0}"

APT_PACKAGES=(
    build-essential
    ca-certificates
    cmake
    curl
    fonts-dejavu
    fonts-liberation
    git
    libegl1
    libgl1
    libsm6
    libxcb-cursor0
    libxcb-xinerama0
    libxext6
    libxrender1
    latexmk
    ninja-build
    pkg-config
    python3-pyqt5
    python3-tk
    sudo
    texlive-fonts-recommended
    texlive-latex-base
    texlive-latex-extra
    texlive-latex-recommended
    texlive-pictures
    x11-xserver-utils
    xvfb
)

CONDA_PACKAGES=(
    adios2
    cmake
    "python=${PYTHON_VERSION}"
    "fenics-dolfinx=${FENICS_DOLFINX_VERSION}"
    "ipykernel=7.2.0"
    "mpi4py=4.1.1"
    ninja
    numpy
    "pandas=3.0.1"
    pip
    "petsc4py=3.24"
    pkg-config
    "python-gmsh>=4.14"
    "pytest=9.0.0"
    "pyvista=0.47.1"
    "scipy=1.16.3"
    slepc4py
    "sympy=1.14.0"
)

PIP_PACKAGES=(
    "nanobind==2.9.2"
    "pyswarms==1.3.0"
    "scikit-build-core==0.11.6"
    "thermo==0.6.0"
)

log() {
    printf '[setup] %s\n' "$*"
}

warn() {
    printf '[setup] WARNING: %s\n' "$*" >&2
}

have_passwordless_sudo() {
    command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1
}

run_as_root() {
    if [[ "${EUID}" -eq 0 ]]; then
        "$@"
        return
    fi

    if have_passwordless_sudo; then
        sudo -n "$@"
        return
    fi

    return 1
}

install_apt_packages() {
    if [[ "${SKIP_APT}" == "1" ]]; then
        log "Skipping apt packages because SKIP_APT=1."
        return
    fi

    if ! command -v apt-get >/dev/null 2>&1; then
        log "Skipping apt packages because apt-get is unavailable."
        return
    fi

    if ! run_as_root true >/dev/null 2>&1; then
        log "Skipping apt packages because elevated privileges are unavailable."
        warn "Passwordless sudo is required for the optional apt layer in non-root environments."
        return
    fi

    log "Installing Ubuntu packages that the devcontainer adds on top of DOLFINx."

    if ! run_as_root apt-get update; then
        warn "apt-get update failed. Continuing without apt packages."
        warn "Set SKIP_APT=1 to skip this step explicitly in restricted environments."
        return
    fi

    if ! run_as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${APT_PACKAGES[@]}"; then
        warn "apt-get install failed. Continuing without apt packages."
        warn "Core Python/DOLFINx setup will still proceed."
        return
    fi
}

download_micromamba() {
    local archive_path="${1}"
    local url

    for url in "${MICROMAMBA_URL}" "${MICROMAMBA_FALLBACK_URL}"; do
        log "Trying micromamba download from ${url}."

        if command -v curl >/dev/null 2>&1; then
            if curl -fLsS "${url}" -o "${archive_path}"; then
                return
            fi
        elif command -v wget >/dev/null 2>&1; then
            if wget -qO "${archive_path}" "${url}"; then
                return
            fi
        else
            if python3 - <<PY
from pathlib import Path
from urllib.request import urlopen

url = "${url}"
target = Path("${archive_path}")
with urlopen(url) as response, target.open("wb") as output:
    output.write(response.read())
PY
            then
                return
            fi
        fi

        warn "Micromamba download failed from ${url}."
        rm -f "${archive_path}"
    done

    return 1
}

ensure_micromamba() {
    if [[ -x "${MAMBA_BIN}" ]]; then
        return
    fi

    log "Installing micromamba to ${MAMBA_BIN}."
    mkdir -p "$(dirname "${MAMBA_BIN}")"

    local tmpdir
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "${tmpdir}"' RETURN

    if ! download_micromamba "${tmpdir}/micromamba.download"; then
        warn "Unable to download micromamba from any configured source."
        warn "Set MAMBA_BIN to an existing micromamba binary to skip this step."
        return 1
    fi

    if tar -xjf "${tmpdir}/micromamba.download" -C "${tmpdir}" bin/micromamba >/dev/null 2>&1; then
        install -m 0755 "${tmpdir}/bin/micromamba" "${MAMBA_BIN}"
    else
        chmod +x "${tmpdir}/micromamba.download"
        if ! "${tmpdir}/micromamba.download" --version >/dev/null 2>&1; then
            warn "Downloaded micromamba artifact was neither a valid tarball nor an executable binary."
            return 1
        fi
        install -m 0755 "${tmpdir}/micromamba.download" "${MAMBA_BIN}"
    fi

    trap - RETURN
    rm -rf "${tmpdir}"
}

ensure_conda_env() {
    local action="create"

    if [[ -x "${CONDA_ENV_PREFIX}/bin/python" ]]; then
        action="install"
    fi

    log "Provisioning the user-owned DOLFINx environment at ${CONDA_ENV_PREFIX}."
    "${MAMBA_BIN}" "${action}" \
        --yes \
        --root-prefix "${MAMBA_ROOT_PREFIX}" \
        --prefix "${CONDA_ENV_PREFIX}" \
        --channel conda-forge \
        "${CONDA_PACKAGES[@]}"
}

install_python_packages() {
    local python_bin="${CONDA_ENV_PREFIX}/bin/python"

    log "Installing pip-only packages that the devcontainer adds."
    "${python_bin}" -m pip install --upgrade pip setuptools wheel
    "${python_bin}" -m pip install --no-deps "adios4dolfinx==${ADIOS4DOLFINX_VERSION}"
    "${python_bin}" -m pip install "${PIP_PACKAGES[@]}"
}

install_multiphenicsx() {
    local python_bin="${CONDA_ENV_PREFIX}/bin/python"
    local install_target="${MULTIPHENICSX_DIR}"
    local dolfinx_cmake_dir=""

    mkdir -p "$(dirname "${MULTIPHENICSX_DIR}")"

    if [[ ! -d "${MULTIPHENICSX_DIR}/.git" ]]; then
        log "Cloning multiphenicsx into ${MULTIPHENICSX_DIR}."
        git clone https://github.com/multiphenics/multiphenicsx.git "${MULTIPHENICSX_DIR}"
    fi

    log "Checking out multiphenicsx ${MULTIPHENICSX_REF}."
    git -C "${MULTIPHENICSX_DIR}" fetch origin
    git -C "${MULTIPHENICSX_DIR}" checkout --detach "${MULTIPHENICSX_REF}"

    if [[ -n "${MULTIPHENICSX_EXTRAS}" ]]; then
        install_target="${MULTIPHENICSX_DIR}[${MULTIPHENICSX_EXTRAS}]"
    fi

    dolfinx_cmake_dir="$(find "${CONDA_ENV_PREFIX}" -type f \( -name 'DOLFINXConfig.cmake' -o -name 'dolfinx-config.cmake' \) -print -quit 2>/dev/null || true)"
    if [[ -n "${dolfinx_cmake_dir}" ]]; then
        dolfinx_cmake_dir="$(dirname "${dolfinx_cmake_dir}")"
        log "Using DOLFINx CMake config from ${dolfinx_cmake_dir}."
    else
        warn "Could not locate DOLFINxConfig.cmake under ${CONDA_ENV_PREFIX}."
        warn "multiphenicsx build may fail unless DOLFINX_DIR is already set."
    fi

    log "Installing multiphenicsx from source."
    env \
        DOLFINX_DIR="${DOLFINX_DIR:-${dolfinx_cmake_dir}}" \
        CMAKE_PREFIX_PATH="${CONDA_ENV_PREFIX}:${CONDA_ENV_PREFIX}/lib/cmake:${dolfinx_cmake_dir}:${CMAKE_PREFIX_PATH:-}" \
        PKG_CONFIG_PATH="${CONDA_ENV_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
        LD_LIBRARY_PATH="${CONDA_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}" \
        "${python_bin}" -m pip install --check-build-dependencies --no-build-isolation "${install_target}"
}

install_repo_build_requirements() {
    local python_bin="${CONDA_ENV_PREFIX}/bin/python"
    local -a build_requirements=()

    # `pip install --no-build-isolation` expects build-system requirements to
    # already be present in the target environment.
    mapfile -t build_requirements < <(
        REPO_ROOT="${REPO_ROOT}" "${python_bin}" - <<'PY'
from pathlib import Path
import os
import tomllib

pyproject_path = Path(os.environ["REPO_ROOT"]) / "pyproject.toml"
with pyproject_path.open("rb") as handle:
    pyproject = tomllib.load(handle)

for requirement in pyproject.get("build-system", {}).get("requires", []):
    print(requirement)
PY
    )

    if [[ "${#build_requirements[@]}" -eq 0 ]]; then
        log "No repo build requirements declared; skipping pre-install."
        return
    fi

    log "Installing repo build requirements for the no-build-isolation editable install."
    "${python_bin}" -m pip install "${build_requirements[@]}"
}

install_repo() {
    local python_bin="${CONDA_ENV_PREFIX}/bin/python"

    log "Installing this repository in editable mode."
    "${python_bin}" -m pip install --check-build-dependencies --no-build-isolation --no-deps -e "${REPO_ROOT}"
}

write_activation_hook() {
    local hook_path="${REPO_ROOT}/.codex/op_highfidelity_env.sh"
    local shell_line="[ -f \"${hook_path}\" ] && . \"${hook_path}\""

    mkdir -p "$(dirname "${hook_path}")"

    cat > "${hook_path}" <<EOF
#!/usr/bin/env bash
export OP_HIGHFIDELITY_CODEX_ENV="${CONDA_ENV_PREFIX}"
export PATH="${CONDA_ENV_PREFIX}/bin:\${PATH}"
export LD_LIBRARY_PATH="${CONDA_ENV_PREFIX}/lib:\${LD_LIBRARY_PATH:-}"
export PKG_CONFIG_PATH="${CONDA_ENV_PREFIX}/lib/pkgconfig:\${PKG_CONFIG_PATH:-}"
export CMAKE_PREFIX_PATH="${CONDA_ENV_PREFIX}:\${CMAKE_PREFIX_PATH:-}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
EOF
    chmod 0755 "${hook_path}"

    for shell_rc in "${HOME}/.profile" "${HOME}/.bashrc"; do
        touch "${shell_rc}"
        if ! grep -Fqx "${shell_line}" "${shell_rc}"; then
            printf '\n%s\n' "${shell_line}" >> "${shell_rc}"
        fi
    done

    log "Wrote shell activation hook to ${hook_path}."
}

verify_environment() {
    local python_bin="${CONDA_ENV_PREFIX}/bin/python"

    log "Verifying key imports in the new environment."
    env \
        -u PYTHONPATH \
        -u VIRTUAL_ENV \
        -u PETSC_ARCH \
        "${python_bin}" - <<'PY'
import adios2
import adios4dolfinx
import dolfinx
import flowcell
import multiphenicsx

print("adios2", getattr(adios2, "__version__", "unknown"))
print("dolfinx", dolfinx.__version__)
print("adios4dolfinx", adios4dolfinx.__version__)
print("multiphenicsx", multiphenicsx.__file__)
print("flowcell", flowcell.__file__)
PY
}

main() {
    install_apt_packages
    ensure_micromamba
    ensure_conda_env
    install_python_packages
    install_multiphenicsx
    install_repo_build_requirements
    install_repo
    write_activation_hook
    verify_environment

    log "Done. New login shells will auto-load ${CONDA_ENV_PREFIX}."
    log "If you need it immediately in the current shell, run:"
    log "  . \"${REPO_ROOT}/.codex/op_highfidelity_env.sh\""
}

main "$@"
