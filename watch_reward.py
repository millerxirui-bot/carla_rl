"""Reward babysitter — tails /tmp/carla_train.log and emits alerts only on:
  * REGRESSION: ep_rew_mean < THRESH (immediate ping)
  * PEAK: new all-time high above the last known peak
  * STOP: the auto-stop fired (ppo_carla_best.zip saved) -> training ended
  * DIED: log untouched for >5 min -> process probably crashed / watchdog cycling

Designed to be driven by the Monitor tool: each printed line is one notification,
so it stays silent during normal training and only speaks when you need to know.

THRESH = 320 is below the observed normal oscillation floor (~329), so a single
reading under 320 is a real regression, not noise.
"""
import os, re, time, sys

LOG = "/tmp/carla_train.log"
THRESH = 320.0
STALE_SEC = 300
POLL = 10

rw_re = re.compile(r"ep_rew_mean\s*\|\s*([\d.]+)")
ts_re = re.compile(r"total_timesteps\s*\|\s*(\d+)")
stop_re = re.compile(r"STOP criterion|ppo_carla_best")

peak = 408.0  # current known peak (1,126,400 steps) as of startup
last_mtime = 0.0
pending_rw = None
pos = 0
f = None

def open_log():
    global f, pos
    f = open(LOG, "r")
    pos = f.seek(0, os.SEEK_END)  # start from now, ignore history

open_log()
print(f"[babysit] watching {LOG} | threshold<{THRESH} | peak={peak}", flush=True)

while True:
    time.sleep(POLL)
    try:
        st = os.stat(LOG)
        # rotation/truncation -> reopen
        if st.st_size < pos:
            open_log()
        elif f is None:
            open_log()
        f.seek(pos)
        chunk = f.read()
        pos = f.tell()
    except FileNotFoundError:
        print("[babysit] WARN log vanished — process restarted? waiting", flush=True)
        time.sleep(15)
        try: open_log()
        except FileNotFoundError: continue
        continue

    # detect stop
    if stop_re.search(chunk):
        print(f"[babysit] STOP fired — best policy saved, training ended. "
              f"peak was {peak}", flush=True)
        sys.exit(0)

    # staleness
    now = time.time()
    if st.st_mtime and now - st.st_mtime > STALE_SEC:
        print(f"[babysit] STALE — log untouched {int(now-st.st_mtime)}s; "
              f"process may have crashed/watchdog cycling", flush=True)

    # parse reward/timestep pairs in order
    cur_rw = None
    for ln in chunk.splitlines():
        m = rw_re.search(ln)
        if m:
            cur_rw = float(m.group(1))
        m = ts_re.search(ln)
        if m and cur_rw is not None:
            steps = int(m.group(1))
            r = cur_rw
            cur_rw = None
            if r < THRESH:
                print(f"[babysit] REGRESSION ep_rew_mean={r:.0f} at {steps} steps "
                      f"(below {THRESH}) — CHECK IT", flush=True)
            elif r > peak:
                peak = r
                print(f"[babysit] NEW PEAK ep_rew_mean={r:.0f} at {steps} steps", flush=True)
