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
# Install plotting, test, and native-extension build dependencies used by the repo.
# Cython is required for the memo backend acceleration module in src/flowcell/_memo_kernels.pyx.
RUN apt-get update && \
    /dolfinx-env/bin/pip install --upgrade pip setuptools wheel numpy Cython && \
    env PETSC_DIR="${PETSC_DIR}" PETSC_ARCH="${PETSC_ARCH}" SLEPC_DIR="${SLEPC_DIR}" \
      /dolfinx-env/bin/pip install --force-reinstall --no-build-isolation --no-binary=petsc4py,slepc4py \
      petsc4py==3.24.0 slepc4py==3.24.0 && \
    /dolfinx-env/bin/pip install pyvista sympy pytest scipy pandas matplotlib Cython && \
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
COPY tools/check_float64_runtime.py /tmp/check_float64_runtime.py
RUN /dolfinx-env/bin/python /tmp/check_float64_runtime.py && \
    cd /home && \
    git clone https://github.com/multiphenics/multiphenicsx.git && \
    cd multiphenicsx && \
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
