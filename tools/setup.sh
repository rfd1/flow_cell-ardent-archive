#!/usr/bin/env bash
set -euo pipefail

# The DOLFINx base image already provides the FEM stack. Layer the repo's
# extra Python packages directly on top of that runtime instead of creating
# a second solver stack with conda.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-}"
PYTHON_ENV_PREFIX="${PYTHON_ENV_PREFIX:-}"
PYTHON_SITE_PACKAGES=""
PYTHON_INSTALL_AS_ROOT=0
DOLFINX_CMAKE_DIR="${DOLFINX_DIR:-}"
DOLFINX_BASE_PYTHONPATH="${PYTHONPATH:-}"
DOLFINX_BASE_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
DOLFINX_BASE_CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-}"
DOLFINX_BASE_PETSC_ARCH="${PETSC_ARCH:-}"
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

PIP_PACKAGES=(
    "Cython>=3.0"
    "ipykernel==7.2.0"
    "matplotlib>=3.8"
    "nanobind==2.9.2"
    "pandas==3.0.1"
    "pyswarms==1.3.0"
    "pytest==9.0.0"
    "pyvista==0.47.1"
    "scikit-build-core==0.11.6"
    "scipy==1.16.3"
    "sympy==1.14.0"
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
        sudo -nH "$@"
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

resolve_python_runtime() {
    if [[ -z "${PYTHON_BIN}" ]]; then
        PYTHON_BIN="$(command -v python3 || true)"
    fi

    if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
        warn "Unable to locate a usable python3 interpreter."
        return 1
    fi

    PYTHON_ENV_PREFIX="$(
        env -u PYTHONPATH -u VIRTUAL_ENV "${PYTHON_BIN}" - <<'PY'
import sys

print(sys.prefix)
PY
    )"
    PYTHON_SITE_PACKAGES="$(
        env -u PYTHONPATH -u VIRTUAL_ENV "${PYTHON_BIN}" - <<'PY'
import sysconfig

print(sysconfig.get_paths()["purelib"])
PY
    )"

    log "Using Python runtime at ${PYTHON_BIN} (prefix ${PYTHON_ENV_PREFIX})."

    if [[ ! -w "${PYTHON_SITE_PACKAGES}" ]]; then
        if run_as_root true >/dev/null 2>&1; then
            PYTHON_INSTALL_AS_ROOT=1
            log "Python site-packages is not user-writable; installs will use elevated privileges."
        else
            warn "Python site-packages at ${PYTHON_SITE_PACKAGES} is not writable."
            warn "Run inside the DOLFINx devcontainer or provide passwordless sudo."
            return 1
        fi
    fi
}

verify_base_solver_stack() {
    log "Checking the preinstalled DOLFINx solver stack."
    env -u VIRTUAL_ENV "${PYTHON_BIN}" - <<'PY'
import dolfinx
import gmsh
import mpi4py
import petsc4py

print("dolfinx", dolfinx.__version__)
print("gmsh", getattr(gmsh, "__version__", "unknown"))
print("mpi4py", mpi4py.__version__)
print("petsc4py", petsc4py.__version__)
PY
}

python_pip_install() {
    if (( PYTHON_INSTALL_AS_ROOT )); then
        if [[ "${EUID}" -eq 0 ]]; then
            "${PYTHON_BIN}" -m pip install "$@"
        else
            sudo -nH "${PYTHON_BIN}" -m pip install "$@"
        fi
        return
    fi

    "${PYTHON_BIN}" -m pip install "$@"
}

python_pip_install_with_env() {
    local -a env_args=()

    while [[ $# -gt 0 && "$1" != "--" ]]; do
        env_args+=("$1")
        shift
    done
    if [[ $# -gt 0 && "$1" == "--" ]]; then
        shift
    fi

    if (( PYTHON_INSTALL_AS_ROOT )); then
        if [[ "${EUID}" -eq 0 ]]; then
            env "${env_args[@]}" "${PYTHON_BIN}" -m pip install "$@"
        else
            sudo -nH env "${env_args[@]}" "${PYTHON_BIN}" -m pip install "$@"
        fi
        return
    fi

    env "${env_args[@]}" "${PYTHON_BIN}" -m pip install "$@"
}

install_python_packages() {
    log "Installing repo Python dependencies into ${PYTHON_ENV_PREFIX}."
    python_pip_install --upgrade pip setuptools wheel
    python_pip_install "${PIP_PACKAGES[@]}"
    python_pip_install --no-deps "adios4dolfinx==${ADIOS4DOLFINX_VERSION}"
}

locate_dolfinx_cmake_dir() {
    if [[ -n "${DOLFINX_CMAKE_DIR}" && -f "${DOLFINX_CMAKE_DIR}/DOLFINXConfig.cmake" ]]; then
        return
    fi

    DOLFINX_CMAKE_DIR="$(
        env -u VIRTUAL_ENV "${PYTHON_BIN}" - <<'PY'
import sys
from pathlib import Path

import dolfinx

module_path = Path(dolfinx.__file__).resolve()
for parent in module_path.parents:
    candidate = parent / "lib/cmake/dolfinx/DOLFINXConfig.cmake"
    if candidate.exists():
        print(candidate.parent)
        raise SystemExit(0)

raise SystemExit(1)
PY
    )" || true

    if [[ -z "${DOLFINX_CMAKE_DIR}" ]]; then
        DOLFINX_CMAKE_DIR="$(
            find /usr /usr/local "${PYTHON_ENV_PREFIX}" -type f \( -name 'DOLFINXConfig.cmake' -o -name 'dolfinx-config.cmake' \) -print -quit 2>/dev/null | xargs -r dirname
        )"
    fi

    if [[ -z "${DOLFINX_CMAKE_DIR}" ]]; then
        warn "Could not locate DOLFINXConfig.cmake."
        return 1
    fi

    log "Using DOLFINx CMake config from ${DOLFINX_CMAKE_DIR}."
}

install_multiphenicsx() {
    local install_target="${MULTIPHENICSX_DIR}"

    locate_dolfinx_cmake_dir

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

    log "Installing multiphenicsx from source against the preinstalled DOLFINx runtime."
    python_pip_install_with_env \
        DOLFINX_DIR="${DOLFINX_DIR:-${DOLFINX_CMAKE_DIR}}" \
        CMAKE_PREFIX_PATH="${PYTHON_ENV_PREFIX}:${DOLFINX_CMAKE_DIR}:${CMAKE_PREFIX_PATH:-}" \
        PKG_CONFIG_PATH="${PYTHON_ENV_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
        LD_LIBRARY_PATH="${PYTHON_ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}" \
        -- \
        --check-build-dependencies \
        --no-build-isolation \
        "${install_target}"
}

install_repo_build_requirements() {
    local -a build_requirements=()

    # `pip install --no-build-isolation` expects build-system requirements to
    # already be present in the target environment.
    mapfile -t build_requirements < <(
        REPO_ROOT="${REPO_ROOT}" "${PYTHON_BIN}" - <<'PY'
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
    python_pip_install "${build_requirements[@]}"
}

install_repo() {
    log "Installing this repository in editable mode."
    python_pip_install --check-build-dependencies --no-build-isolation --no-deps -e "${REPO_ROOT}"
}

write_activation_hook() {
    local hook_path="${REPO_ROOT}/.codex/op_highfidelity_env.sh"
    local shell_line="[ -f \"${hook_path}\" ] && . \"${hook_path}\""

    locate_dolfinx_cmake_dir
    mkdir -p "$(dirname "${hook_path}")"

    cat > "${hook_path}" <<EOF
#!/usr/bin/env bash
export OP_HIGHFIDELITY_CODEX_ENV="${PYTHON_ENV_PREFIX}"
export PATH="${PYTHON_ENV_PREFIX}/bin:\${PATH}"
export PYTHONPATH="${DOLFINX_BASE_PYTHONPATH}"
export LD_LIBRARY_PATH="${PYTHON_ENV_PREFIX}/lib:${DOLFINX_BASE_LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="${PYTHON_ENV_PREFIX}/lib/pkgconfig:\${PKG_CONFIG_PATH:-}"
export CMAKE_PREFIX_PATH="${PYTHON_ENV_PREFIX}:${DOLFINX_CMAKE_DIR}:${DOLFINX_BASE_CMAKE_PREFIX_PATH}"
export DOLFINX_DIR="${DOLFINX_CMAKE_DIR}"
export PETSC_ARCH="${DOLFINX_BASE_PETSC_ARCH}"
export PYTHONNOUSERSITE=1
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
    log "Verifying key imports in the configured environment."
    env \
        -u VIRTUAL_ENV \
        "${PYTHON_BIN}" - <<'PY'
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
    resolve_python_runtime
    verify_base_solver_stack
    install_python_packages
    install_multiphenicsx
    install_repo_build_requirements
    install_repo
    write_activation_hook
    verify_environment

    log "Done. New login shells will auto-load ${PYTHON_ENV_PREFIX}."
    log "If you need it immediately in the current shell, run:"
    log "  . \"${REPO_ROOT}/.codex/op_highfidelity_env.sh\""
}

main "$@"
