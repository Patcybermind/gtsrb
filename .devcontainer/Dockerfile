# Start from TensorFlow GPU image
FROM tensorflow/tensorflow:2.15.0-gpu

# Install extra Python packages
RUN pip install --upgrade pip
RUN pip install matplotlib pandas jupyter pygame opencv-python scikit-learn "numpy<2"

# install system dependencies needed for pygame GUI support and fonts
# - xvfb: a virtual framebuffer for headless display
# - fontconfig: provides fc-list so pygame can enumerate system fonts
USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        xvfb \
        git \
        fontconfig \
    && rm -rf /var/lib/apt/lists/*

# switch back to non-root for the rest of the build
USER $USERNAME

# Add a non-root user that matches your host user MODIFY this to match your host username
ARG USERNAME=patcybermind  
ARG USER_UID=1000
ARG USER_GID=1000

RUN groupadd -g $USER_GID $USERNAME \
    && useradd -m -u $USER_UID -g $USER_GID -s /bin/bash $USERNAME

# Switch to non-root user
USER $USERNAME
WORKDIR /workspace

# setup git config for the user
RUN git config --global user.name "pat" && git config --global user.email "pato.gonzalezcabrera@gmail.com"

# helper entrypoint: warn about X11 display forwarding
COPY --chown=$USERNAME:$USERNAME start.sh /usr/local/bin/start.sh
RUN chmod +x /usr/local/bin/start.sh

ENTRYPOINT ["/usr/local/bin/start.sh"]
CMD ["bash"]
