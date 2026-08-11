#!/usr/bin/env bash
# Non-disruptive periodic snapshot grabber.
#
# Every INTERVAL seconds, fetches a couple seconds of the training live-view
# MJPEG stream (http://localhost:8099/video.mjpg) and saves the FIRST JPEG
# frame to snapshots/snap_<timestamp>.jpg. Does NOT touch the training process
# — it only reads the stream already being served. Flip through snapshots/ later
# to watch the policy improve over time.
#
# Survives this Claude session ending (runs via nohup).
# Stop: kill $(cat /tmp/carla_snap.pid 2>/dev/null)
set -u
cd /home/ml/workspace/carla_rl || exit 1
mkdir -p snapshots
INTERVAL=${1:-600}          # default 600s = 10 min
URL=http://localhost:8099/video.mjpg
echo "$$" > /tmp/carla_snap.pid
echo "[$(date '+%F %T')] snapshot grabber STARTED (pid=$$) every ${INTERVAL}s -> snapshots/" >> /tmp/carla_watchdog.log

while true; do
  out="snapshots/snap_$(date '+%Y%m%d_%H%M%S').jpg"
  # grab ~3s of the multipart stream (enough for several frames)
  timeout 3 curl -s --max-time 3 "$URL" 2>/dev/null > /tmp/snap_stream.bin
  # extract the first complete JPEG (FFD8..FFD9)
  ./.venv/bin/python - "$out" <<'PY'
import sys, os
data = open("/tmp/snap_stream.bin","rb").read()
s = data.find(b"\xff\xd8")
e = data.find(b"\xff\xd9", s) if s>=0 else -1
if s>=0 and e>s:
    open(sys.argv[1],"wb").write(data[s:e+2])
    print(f"saved {sys.argv[1]} ({e-s+2} bytes)")
else:
    print("no jpeg in stream")
    try: os.remove(sys.argv[1])
    except OSError: pass
PY
  rm -f /tmp/snap_stream.bin
  # keep only the 200 most recent snapshots
  ls -1t snapshots/snap_*.jpg 2>/dev/null | tail -n +201 | xargs -r rm -f
  sleep "$INTERVAL"
done
