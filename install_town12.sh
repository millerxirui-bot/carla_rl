#!/usr/bin/env bash
# Install CARLA Town12 (Amarillo, 10x10 km^2 Large Map) into the carla-server
# Docker image, BAKED IN so it survives supervisor recycles (run_server.sh does
# `docker rm -f` + fresh `docker run` each recycle, so a plain `docker cp` would
# be lost). This: extracts AdditionalMaps_0.9.16.tar.gz -> docker cp the Content
# tree into the running container -> docker commit to carla-xvfb:0.9.16-maps.
# Then flip run_server.sh to the new image via CARLA_RUN_IMAGE.
#
# Safe to run while a CARLA eval is live (CARLA only reads map files at
# load_world time; cp + commit don't touch the running server).
#
# Prereq: AdditionalMaps_0.9.16.tar.gz already downloaded in DL_DIR.
# Run:    ./install_town12.sh
set -euo pipefail

DL_DIR="/home/ml/workspace/carla_rl/addmaps_dl"
TARBALL="$DL_DIR/AdditionalMaps_0.9.16.tar.gz"
EXTRACT="$DL_DIR/extracted"
CTR="carla-server"
CONTENT_ROOT="/workspace/CarlaUE4/Content"   # container path (Content/Carla/Maps lives here)
NEW_TAG="carla-xvfb:0.9.16-maps"

log() { printf '[install_town12] %s\n' "$*"; }

[ -f "$TARBALL" ] || { log "ERROR: $TARBALL not found (download it first)"; exit 1; }
docker ps --format '{{.Names}}' | grep -q "^${CTR}$" \
  || { log "ERROR: container $CTR not running (start it: ./run_server.sh)"; exit 1; }

log "extracting $TARBALL ..."
rm -rf "$EXTRACT"; mkdir -p "$EXTRACT"
tar -xzf "$TARBALL" -C "$EXTRACT"

# Find the Content/ dir that actually contains Carla/Maps (the tarball structure
# is CarlaUE4/Content/Carla/Maps/...). Be robust: don't just pick any dir named
# Content (asset plugins ship their own); pick the one with Carla/Maps under it.
CONTENT_SRC="$(find "$EXTRACT" -type d -name Content \
  -exec sh -c '[ -d "$1/Carla/Maps" ] && printf "%s\n" "$1"' _ {} \; 2>/dev/null \
  | head -1)"
if [ -z "$CONTENT_SRC" ]; then
  log "ERROR: no Content/ with Carla/Maps under it in extracted tree"
  find "$EXTRACT" -maxdepth 4 -type d -name Maps 2>/dev/null | head -10
  exit 1
fi

log "extracted Content at: $CONTENT_SRC"
log "Town12 map assets present:"
find "$CONTENT_SRC/Carla/Maps" -iname "Town12*" -printf '  %f\n' | sort | head -20
log "Town12 nav/opendrive:"
find "$CONTENT_SRC/Carla/Maps/Nav" -iname "Town12*" -printf '  %f\n' 2>/dev/null | head
find "$CONTENT_SRC/Carla/Maps/OpenDrive" -iname "Town12*" -printf '  %f\n' 2>/dev/null | head

log "merging Content tree into $CTR:$CONTENT_ROOT (docker cp, new files only -- won't clobber Town01-05) ..."
# cp the CONTENTS of Content/ (the trailing /.) into the container's Content/,
# merging subdirs (Maps/ Nav/ OpenDrive/ Config/ ...) -- Town12* are new files.
docker cp "$CONTENT_SRC/." "$CTR:$CONTENT_ROOT/"

log "verify Town12 landed in the container:"
# Town12 is a Large Map -> folder-based: Maps/Town12/Town12.umap,
# Maps/Town12/OpenDrive/Town12.xodr (the road net the route planner needs),
# Maps/Town12/TM/Town12.bin (traffic-manager nav). NOT the flat Town01-05 layout.
docker exec "$CTR" sh -c '
  ls -d /workspace/CarlaUE4/Content/Carla/Maps/Town12 2>/dev/null && \
  ls /workspace/CarlaUE4/Content/Carla/Maps/Town12/Town12.umap 2>/dev/null && \
  ls /workspace/CarlaUE4/Content/Carla/Maps/Town12/OpenDrive/Town12.xodr 2>/dev/null && \
  ls /workspace/CarlaUE4/Content/Carla/Maps/Town12/TM/Town12.bin 2>/dev/null' \
  || { log "WARN: Town12 files not visible in container after cp (check docker cp output above)"; }

log "committing $CTR -> image $NEW_TAG (persistent across recycles) ..."
docker commit "$CTR" "$NEW_TAG" >/dev/null
log "DONE. New image: $NEW_TAG"
docker image inspect "$NEW_TAG" --format '  {{range .RepoTags}}{{.}}{{end}}  {{.Size}} bytes  (created {{.Created}})'

cat <<EOF

NEXT (recreate carla-server from the new image -- this WILL interrupt any live
eval/PPO since sync mode is exclusive; do it when the eval is done):

  CARLA_RUN_IMAGE=$NEW_TAG ./run_server.sh

Then load Town12 from a client:
  client.load_world("Town12")     # or run view_policy --map Town12 --use-route

To make the maps image the DEFAULT for the supervisor (so recycles keep it),
export CARLA_RUN_IMAGE=$NEW_TAG before launching supervise_lidar.sh.
EOF
