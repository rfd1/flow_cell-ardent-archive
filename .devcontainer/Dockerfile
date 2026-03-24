FROM dolfinx/dolfinx:v0.10.0-r1

USER root
# Install plotting, test, and native-extension build dependencies used by the repo.
# Cython is required for the memo backend acceleration module in src/flowcell/_memo_kernels.pyx.
RUN apt-get update && \
    python3 -m pip install pyvista sympy pytest scipy pandas matplotlib Cython && \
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
RUN cd /home && \
    git clone https://github.com/multiphenics/multiphenicsx.git && \
    cd multiphenicsx && \
    python3 -m pip install --check-build-dependencies --no-build-isolation '.[tutorials]'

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
