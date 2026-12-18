#!/usr/bin/env bash
# Start the CARLA 0.9.16 server in Docker with GPU + Vulkan + Xvfb, headless.
#
# ROOT CAUSE THIS WORKS AROUND (discovered via strace on this box):
#   The UE4 4.26 binary looks for a splash/SDL window during init. With only
#   SDL_VIDEODRIVER=offscreen it still exits 1 ("Disabling core dumps." then
#   silent exit_group(1)) BEFORE touching the GPU/Vulkan at all. Giving it a
#   real virtual X display via Xvfb lets SDL init succeed and the engine boots
#   normally. So we run under `xvfb-run`. This is purely a display issue — not
#   a GPU/driver problem (the binary never reaches Vulkan without a display).
#
# Flags that are required on this box (drop any and CARLA won't come up):
#   -u 1000:1000         image USER is carla (uid 1000); explicit keeps it non-root
#                        (the binary refuses to run as root)
#   --gpus all           inject the NVIDIA driver + Vulkan ICD into the container
#   --shm-size=8g        UE4 needs far more than Docker's default 64MB /dev/shm
#   -v nvidia_icd.json   the toolkit fails to inject the nvidia Vulkan ICD on
#                        this host, so we mount the host's
#   xvfb-run             THE FIX: virtual X display for the splash/SDL window
#
# The carla-xvfb image = carlasim/carla:0.9.16 + `apt-get install xvfb`. We
# build it once on demand (idempotent). The client sets synchronous mode +
# fixed timestep at runtime; the server just exposes RPC on port 2000.
set -euo pipefail

CARLA_TAG="carlasim/carla:0.9.16"
XVFB_TAG="carla-xvfb:0.9.16"
RPC_PORT="${CARLA_RPC_PORT:-2000}"

NVIDIA_ICD="/usr/share/vulkan/icd.d/nvidia_icd.json"
NVIDIA_LAYERS="/usr/share/vulkan/implicit_layer.d/nvidia_layers.json"

if docker ps >/dev/null 2>&1; then DOCKER=(docker); else
  echo ">> docker needs sudo (run 'sudo usermod -aG docker \$USER' + re-login)"; DOCKER=(sudo docker)
fi

# Build the Xvfb image once if missing.
if ! "${DOCKER[@]}" image inspect "$XVFB_TAG" >/dev/null 2>&1; then
  echo ">> building $XVFB_TAG (carlasim/carla:0.9.16 + xvfb)..."
  "${DOCKER[@]}" run -u root --name cs-xvfb-build "$CARLA_TAG" \
    sh -c 'apt-get update -qq && apt-get install -y -qq xvfb >/dev/null 2>&1 && command -v xvfb-run >/dev/null'
  "${DOCKER[@]}" commit cs-xvfb-build "$XVFB_TAG" >/dev/null
  "${DOCKER[@]}" rm -f cs-xvfb-build >/dev/null
fi

# Remove any stale server container, then start fresh (detached, under xvfb-run).
# RUN_TAG lets us swap in a image with extra maps baked in (e.g. Town12/Amarillo
# via AdditionalAssets) WITHOUT touching the base build: set
#   CARLA_RUN_IMAGE=carla-xvfb:0.9.16-maps ./run_server.sh
# Defaults to the base Xvfb image (no behavior change). The build block above
# only ever builds the BASE carla-xvfb:0.9.16; the -maps image is built once
# separately (install_town12.sh: docker cp Town12 assets + docker commit).
RUN_TAG="${CARLA_RUN_IMAGE:-$XVFB_TAG}"
"${DOCKER[@]}" rm -f carla-server >/dev/null 2>&1 || true
echo ">> starting CARLA under Xvfb (image=$RUN_TAG, rpc=:$RPC_PORT), detached..."
# OOM defenses: cap CARLA at 24 GiB (host has 31 GiB) so a UE4 RAM leak trips a
# cgroup OOM-kill of just the container instead of eating the whole host; let
# Docker self-heal on OOM with --restart=unless-stopped; rotate the JSON log so
# it can't grow unbounded across weeks of recycles.
"${DOCKER[@]}" run -d --name carla-server -u 1000:1000 \
  --privileged --gpus all --net=host --shm-size=8g --ipc=host \
  --memory=24g --memory-swap=24g --restart=unless-stopped \
  --log-opt max-size=50m --log-opt max-file=3 \
  -e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES=all \
  ${NVIDIA_ICD:+-v "$NVIDIA_ICD":/usr/share/vulkan/icd.d/nvidia_icd.json:ro} \
  ${NVIDIA_LAYERS:+-v "$NVIDIA_LAYERS":/usr/share/vulkan/implicit_layer.d/nvidia_layers.json:ro} \
  "$RUN_TAG" \
  sh -c "cd /workspace && xvfb-run -a -s '-screen 0 1280x720x24' ./CarlaUE4.sh -RenderOffScreen -quality=Low -benchmark -fps=20"

echo ">> polling :$RPC_PORT for up to 90s (CARLA takes a while to boot)..."
for i in $(seq 1 90); do
  if ss -tln 2>/dev/null | grep -q ":$RPC_PORT "; then
    echo ">> CARLA READY on :$RPC_PORT after ${i}s  (container: carla-server)"
    echo ">> stop with:  ${DOCKER[*]} rm -f carla-server"
    exit 0
  fi
  if ! "${DOCKER[@]}" ps --format '{{.Names}}' | grep -q '^carla-server$'; then
    echo ">> container 'carla-server' exited early; last logs:" >&2
    "${DOCKER[@]}" logs --tail 30 carla-server >&2 || true
    exit 1
  fi
  sleep 1
done
echo ">> timeout: :$RPC_PORT not listening after 90s" >&2
"${DOCKER[@]}" logs --tail 30 carla-server >&2 || true
exit 1
