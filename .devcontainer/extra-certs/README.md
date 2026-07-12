Extra CA certificates for devcontainer image builds
===================================================

Any `*.crt` file placed in this directory is installed into the image's
system trust store early in the `.devcontainer/Dockerfile` build, before the
first network-using build step. The directory ships without certificates, so
the step is a no-op for normal local builds.

`tools/devcontainer.sh` stages the sandbox's CA bundle here automatically
when building inside Claude Code on the web, where all outbound HTTPS (apt,
PyPI, GitHub) is re-signed by a TLS-intercepting egress gateway. Staged
certificates are gitignored.
