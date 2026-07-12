FROM dolfinx/dolfinx:v0.10.0-r1

ENV PETSC_DIR=/usr/local/petsc
ENV PETSC_ARCH=linux-gnu-real64-32
ENV SLEPC_DIR=/usr/local/slepc
ENV PYTHONPATH=/usr/local/lib:/usr/local/dolfinx-real/lib/python3.12/dist-packages
ENV LD_LIBRARY_PATH=/dolfinx-env/lib:/usr/local/dolfinx-real/lib:/usr/local/petsc/linux-gnu-real64-32/lib:/usr/local/slepc/linux-gnu-real64-32/lib
ENV PKG_CONFIG_PATH=/dolfinx-env/lib/pkgconfig:/usr/local/petsc/linux-gnu-real64-32/lib/pkgconfig:/usr/local/slepc/linux-gnu-real64-32/lib/pkgconfig
ENV CMAKE_PREFIX_PATH=/dolfinx-env:/usr/local/dolfinx-real/lib/cmake/dolfinx:/usr/local/dolfinx-real/lib/cmake
ENV PYTHONNOUSERSITE=1

USER root
# Trust any extra CA certificates staged under .devcontainer/extra-certs/
# (e.g. the TLS-intercepting egress gateway in Claude Code on the web
# sandboxes; see tools/devcontainer.sh). The directory contains no *.crt
# files in a normal checkout, so this is a no-op for local builds.
COPY .devcontainer/extra-certs/ /usr/local/share/ca-certificates/devcontainer-extra/
RUN update-ca-certificates

# Install plotting and test dependencies used by the repo.
# The base dolfinx image already provides the PETSc/SLEPc Python stack used by the solver.
RUN apt-get update && \
    /dolfinx-env/bin/pip install pyvista sympy pytest scipy pandas matplotlib flake8 && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      latexdiff \
      latexmk \
      texlive-fonts-recommended \
      texlive-latex-base \
      texlive-latex-extra \
      texlive-latex-recommended \
      texlive-pictures \
      xvfb curl && \
    rm -rf /var/lib/apt/lists/*
ARG MULTIPHENICSX_REF=4dacb0432dc8b4620e6df858727617e9f1729981
COPY tools/check_float64_runtime.py /tmp/check_float64_runtime.py
RUN /dolfinx-env/bin/python /tmp/check_float64_runtime.py && \
    cd /home && \
    git clone https://github.com/multiphenics/multiphenicsx.git && \
    cd multiphenicsx && \
    git checkout ${MULTIPHENICSX_REF} && \
    /dolfinx-env/bin/pip install --check-build-dependencies --no-build-isolation '.[tutorials]' && \
    /dolfinx-env/bin/python /tmp/check_float64_runtime.py --with-multiphenicsx

ARG USERNAME=vscode
ARG USER_UID=1100
ARG USER_GID=$USER_UID

# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m --shell /bin/bash $USERNAME  \
    #
    # # [Optional] Add sudo support. Omit if you don't need to install software after connecting.
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# ********************************************************
# * Anything else you want to do like clean up goes here *
# ********************************************************

# [Optional] Set the default user. Omit if you want to keep the default as root.
USER $USERNAME
