# Image of the `train` environment, built from pixi.lock, so the container and the laptop
# run the same packages (lesson 08). Build from the project folder:
#
#   docker build -f containers/Dockerfile -t chordee-curvature:0.1.0 .
#
# Run on a computer with an NVIDIA GPU, the NVIDIA driver and the NVIDIA Container Toolkit,
# with the project folder mounted (the image has the software, not your data or results):
#
#   docker run --rm --gpus all -v "$PWD":/work -w /work chordee-curvature:0.1.0 \
#       nextflow run workflow/main.nf -params-file config/config.yaml
#
# Without --gpus all it still runs, on the CPU, and very slowly.

FROM ghcr.io/prefix-dev/pixi:0.87.0 AS build
WORKDIR /app
# Only the manifest and the lock file: the layer is reused until the software changes.
COPY pixi.toml pixi.lock ./
RUN pixi install --locked -e train
# Activation script: puts the environment on PATH before every command.
RUN pixi shell-hook -e train -s bash > /shell-hook \
 && echo '#!/bin/bash' > /entrypoint.sh \
 && cat /shell-hook >> /entrypoint.sh \
 && echo 'exec "$@"' >> /entrypoint.sh

FROM ubuntu:24.04 AS production
# The environment keeps its original path (environments cannot be moved).
COPY --from=build /app/.pixi/envs/train /app/.pixi/envs/train
COPY --from=build --chmod=0755 /entrypoint.sh /entrypoint.sh
ENV PATH=/app/.pixi/envs/train/bin:$PATH
WORKDIR /work
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
