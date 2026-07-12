#!/usr/bin/env bash
set -euo pipefail

# Run the repo's devcontainer without VS Code.
#
# This drives the same .devcontainer/docker-compose.yml service that VS Code
# uses, so commands land in the identical image, bind mount, and user. It also
# knows how to bootstrap Docker inside the Claude Code on the web sandbox:
# start dockerd on demand, pull base images through a registry mirror the
# sandbox egress policy allows, and stage the sandbox's TLS-interception CA so
# image builds can reach apt/PyPI/GitHub.
#
# Usage:
#   tools/devcontainer.sh up               build if needed, start, post-start setup
#   tools/devcontainer.sh build            (re)build the image
#   tools/devcontainer.sh exec CMD [ARG..] run a command in the container
#   tools/devcontainer.sh shell            interactive bash in the container
#   tools/devcontainer.sh down             stop and remove the container
#   tools/devcontainer.sh status           show daemon / image / container state
#
# `exec` and `shell` keep the caller's working directory when it lies inside
# the checkout (the overlay in docker-compose.cli.yml mounts the checkout at
# its host path), so relative and absolute repo paths mean the same thing on
# both sides. For per-command transparent forwarding of python3/pytest/make/…
# see .devcontainer/cli-bin/.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="${REPO_ROOT}/.devcontainer/docker-compose.yml"
CLI_OVERLAY_FILE="${REPO_ROOT}/.devcontainer/docker-compose.cli.yml"
EXTRA_CERTS_DIR="${REPO_ROOT}/.devcontainer/extra-certs"

# Keep in sync with .devcontainer/devcontainer.json.
SERVICE="app"
WORKSPACE_FOLDER="/workspace-flowcell"

# VS Code remaps the container user's UID to the host user so the bind mount
# stays writable (updateRemoteUserUID). Reproduce the effect here: run
# commands as the service user (vscode) by default, but as root when the
# checkout is root-owned, e.g. in the Claude sandbox — the same choice CI
# makes by running this image with --user root. Override with
# DEVCONTAINER_EXEC_USER.
exec_user() {
    if [[ -n "${DEVCONTAINER_EXEC_USER:-}" ]]; then
        printf '%s' "${DEVCONTAINER_EXEC_USER}"
    elif [[ "$(stat -c %u "${REPO_ROOT}")" == "0" ]]; then
        printf 'root'
    fi
}

# Fixed compose project name so image/container names are stable regardless of
# the checkout path. VS Code manages its own separate compose project.
PROJECT="flowcell-devcontainer"
IMAGE="${PROJECT}-${SERVICE}"

# Docker Hub's blob CDN is not reachable under the sandbox egress policy;
# mirror.gcr.io serves the same content-addressed blobs from an allowed host.
REGISTRY_MIRROR="https://mirror.gcr.io"
SANDBOX_CA_BUNDLE="${DEVCONTAINER_EXTRA_CA:-/root/.ccr/ca-bundle.crt}"
DOCKERD_LOG="/var/log/flowcell-dockerd.log"

log() { printf '[devcontainer] %s\n' "$*"; }
die() { printf '[devcontainer] ERROR: %s\n' "$*" >&2; exit 1; }

in_sandbox() {
    [[ "${CLAUDE_CODE_REMOTE:-}" == "true" || -n "${CCR_AGENT_PROXY_ENABLED:-}" ]]
}

compose() {
    local files=(-f "${COMPOSE_FILE}")
    # Mount the checkout at its host path too (see docker-compose.cli.yml),
    # unless that would collide with the canonical workspace mount.
    if [[ "${REPO_ROOT}" != "${WORKSPACE_FOLDER}" ]]; then
        files+=(-f "${CLI_OVERLAY_FILE}")
    fi
    FLOWCELL_REPO_ROOT="${REPO_ROOT}" \
        docker compose "${files[@]}" -p "${PROJECT}" "$@"
}

# Working directory to use inside the container: the caller's cwd when it is
# inside the checkout (identically mounted there), the workspace folder
# otherwise.
container_workdir() {
    case "${PWD}/" in
        "${REPO_ROOT}"/*) printf '%s' "${PWD}" ;;
        *) printf '%s' "${WORKSPACE_FOLDER}" ;;
    esac
}

# Forward the environment variables the repo's Makefile/scripts understand
# (FORCE=1 make …, FLOWCELL_1D_* toggles, LaTeX output knobs, …) across the
# docker exec boundary. Deliberately a whitelist: forwarding e.g. PYTHONPATH
# or PETSC_* wholesale would clobber the image's own solver environment.
collect_env_flags() {
    local -n _flags=$1
    local name
    for name in $(compgen -e); do
        case "${name}" in
            FORCE|FLOWCELL_*|LATEX*|SIGMA_LABEL|DOC|SI_DOC|HDF5_USE_FILE_LOCKING|MPLBACKEND|PYTEST_ADDOPTS|OMP_NUM_THREADS)
                _flags+=(-e "${name}=${!name}") ;;
        esac
    done
}

docker_ready() {
    docker info >/dev/null 2>&1
}

configure_registry_mirror() {
    # Deliberately plain bash (no python3: that may itself be a shim into the
    # container this script is bootstrapping). The daemon.json in the sandbox
    # is only ever written by us, so the two simple cases suffice.
    local path=/etc/docker/daemon.json
    if [[ ! -e "${path}" ]]; then
        mkdir -p /etc/docker
        printf '{\n  "registry-mirrors": ["%s"]\n}\n' "${REGISTRY_MIRROR}" > "${path}"
    elif ! grep -qF "${REGISTRY_MIRROR}" "${path}"; then
        log "WARNING: ${path} exists without ${REGISTRY_MIRROR}; not touching it. Image pulls may be blocked by the sandbox egress policy."
    fi
}

ensure_docker_daemon() {
    if docker_ready; then
        return
    fi

    command -v dockerd >/dev/null 2>&1 || \
        die "the docker daemon is not running and dockerd is not installed; install Docker or start the daemon, then re-run"
    [[ "${EUID}" -eq 0 ]] || \
        die "the docker daemon is not running; start it (or run this script as root so it can)"

    if in_sandbox; then
        configure_registry_mirror
    fi

    log "Starting dockerd (log: ${DOCKERD_LOG})."
    nohup dockerd >>"${DOCKERD_LOG}" 2>&1 &
    disown

    local i
    for i in $(seq 1 60); do
        if docker_ready; then
            return
        fi
        sleep 1
    done
    die "dockerd did not become ready within 60s; see ${DOCKERD_LOG}"
}

stage_sandbox_ca() {
    # All outbound HTTPS in the Claude sandbox is re-signed by a
    # TLS-intercepting egress gateway. Stage its CA bundle so apt/pip/git can
    # verify TLS during the image build; the Dockerfile installs anything in
    # extra-certs/ into the image trust store (a no-op without *.crt files).
    if [[ -n "${DEVCONTAINER_EXTRA_CA:-}" || -f /root/.ccr/ca-bundle.crt ]]; then
        [[ -f "${SANDBOX_CA_BUNDLE}" ]] || die "CA bundle not found at ${SANDBOX_CA_BUNDLE}"
        install -m 0644 "${SANDBOX_CA_BUNDLE}" "${EXTRA_CERTS_DIR}/sandbox-egress-ca.crt"
        log "Staged egress CA bundle into .devcontainer/extra-certs/."
    fi
}

image_exists() {
    docker image inspect "${IMAGE}" >/dev/null 2>&1
}

container_running() {
    [[ -n "$(compose ps -q --status running "${SERVICE}" 2>/dev/null)" ]]
}

build_image() {
    stage_sandbox_ca
    log "Building the devcontainer image (${IMAGE}); the first build downloads several GB."
    compose build "${SERVICE}"
}

post_start() {
    # Mirror of "postStartCommand" in .devcontainer/devcontainer.json, for
    # both paths the checkout is mounted at.
    local user_flags=() dir
    [[ -n "$(exec_user)" ]] && user_flags=(--user "$(exec_user)")
    for dir in "${WORKSPACE_FOLDER}" "${REPO_ROOT}"; do
        compose exec -T "${user_flags[@]}" "${SERVICE}" bash -c \
            "git config --global --get-all safe.directory 2>/dev/null | grep -qx '${dir}' || git config --global --add safe.directory '${dir}'"
    done
}

cmd_up() {
    ensure_docker_daemon
    image_exists || build_image
    log "Starting the devcontainer."
    compose up -d --no-build "${SERVICE}"
    post_start
    log "Devcontainer is running; use 'tools/devcontainer.sh exec CMD' or 'tools/devcontainer.sh shell'."
}

cmd_build() {
    ensure_docker_daemon
    build_image
}

ensure_container_running() {
    ensure_docker_daemon
    if container_running; then
        return
    fi
    image_exists || \
        die "the devcontainer image is missing; run 'tools/devcontainer.sh up' first (the initial build downloads several GB)"
    cmd_up
}

cmd_exec() {
    [[ $# -gt 0 ]] || die "usage: tools/devcontainer.sh exec CMD [ARGS...]"
    ensure_container_running
    local flags=()
    [[ -t 0 && -t 1 ]] || flags+=(-T)
    [[ -n "$(exec_user)" ]] && flags+=(--user "$(exec_user)")
    collect_env_flags flags
    compose exec "${flags[@]}" -w "$(container_workdir)" "${SERVICE}" "$@"
}

cmd_shell() {
    ensure_container_running
    [[ -t 0 && -t 1 ]] || \
        die "no TTY available; use: tools/devcontainer.sh exec bash -c '...'"
    local flags=()
    [[ -n "$(exec_user)" ]] && flags+=(--user "$(exec_user)")
    collect_env_flags flags
    compose exec "${flags[@]}" -w "$(container_workdir)" "${SERVICE}" bash -l
}

cmd_down() {
    docker_ready || die "the docker daemon is not running"
    compose down --remove-orphans
}

cmd_status() {
    if ! docker_ready; then
        log "docker daemon: not running"
        return 1
    fi
    log "docker daemon: running"
    if image_exists; then
        log "image ${IMAGE}: present"
    else
        log "image ${IMAGE}: missing (run 'tools/devcontainer.sh up')"
    fi
    if container_running; then
        log "container: running"
        compose ps "${SERVICE}"
    else
        log "container: not running (run 'tools/devcontainer.sh up')"
    fi
}

usage() {
    sed -n '/^# Usage:/,/^$/{s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"
}

main() {
    local command="${1:-}"
    shift || true
    case "${command}" in
        up) cmd_up "$@" ;;
        build) cmd_build "$@" ;;
        exec|run) cmd_exec "$@" ;;
        shell) cmd_shell "$@" ;;
        down) cmd_down "$@" ;;
        status) cmd_status "$@" ;;
        ""|-h|--help|help) usage ;;
        *) usage >&2; die "unknown command: ${command}" ;;
    esac
}

main "$@"
