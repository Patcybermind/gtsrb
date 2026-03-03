#!/bin/sh
# Helper entrypoint executed at container start. It checks for DISPLAY
# and reminds the user how to forward the host X socket if it's missing.

if [ -z "$DISPLAY" ]; then
    echo "warning: DISPLAY not set."
    echo "when you run the container, provide your host display like this:"
    echo "  docker run -it --rm -e DISPLAY=\$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix <image>"
fi

exec "$@"