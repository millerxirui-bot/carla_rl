#!/usr/bin/env python3
"""Reward-hack watchdog for the CARLA PPO run (overnight guard).

USER ASK (2026-10-17, going to sleep): "set up a watchdog whenever it starts
reward hacking if in need of help." Tails the PPO log and detects the idle-sit
reward-hack signature (the one that fired on the BC-init lineage: policy sits
at speed ~0 to farm a per-step survival bonus). With k_survival=0.0 the hack is
structurally closed (sitting = -6/step + idle-terminator at 100 steps), so this
is INSURANCE -- it should never fire; a fire means the reward got changed.

DETECTION (conservative; armed after 25 min warmup to avoid false-positives on
fresh-run warmup). Over a rolling window of the last ~120 [diag] lines, ALL of:
  - >= 4 episode resets seen (step=0 reappearance)  -- episodes ending fast
  - mean speed < 1.2 m/s                              -- not cruising
  - > 60% of steps have speed<0.5 AND red=0           -- sitting, NOT at a red
Together these distinguish a sit-hack (short eps + low speed + sitting-off-red)
from crash-loop (short eps but speed high before impact), legit stopped-at-red
(red=1 so excluded), and stuck-in-traffic (fewer resets; ep doesn't end as fast
because the idle-terminator is red/stop-exempt but traffic-jam creeping keeps
speed nudging above the floor).

ACTION on detection: kill -9 the PPO pid. The supervisor (supervise_lidar.sh)
detects PID_GONE -> recycles -> recreates carla-server -> relaunches PPO from
PIN_RESUME (ppo_lidar_70605000_steps.zip, the clean pre-imitation main head) ->
a CLEAN resume, NOT a rollback (PIN_RESUME is the pinned current head). So
killing a hacked run just stops wasted GPU + prevents hacked-checkpoint
pollution. Max 2 kills per night; after that it stops killing (avoid flapping)
and writes a RECURRING flag for the user to diagnose on wake.

Only kills if checkpoints_lidar_dominant/PIN_RESUME exists (a clean resume
target) -- never kill into an unknown state.

Run:  setsid nohup .venv/bin/python hack_watchdog.py \
        >> /tmp/carla_hack_watchdog.log 2>&1 &
"""
import os
import re
import sys
import time
import subprocess

PPO_LOG = "/tmp/carla_lidar.log"
PIN_RESUME = "/home/ml/workspace/carla_rl/checkpoints_lidar_dominant/PIN_RESUME"
RECURRING_FLAG = "/tmp/HACK_RECURRING"
WARMUP_S = 1500        # 25 min before arming (fresh-run warmup looks slow)
WINDOW_LINES = 120     # rolling diag window
POLL_S = 15            # tail poll interval
MAX_KILLS = 2          # then stop killing, leave for user diagnosis
MIN_WINDOW = 40        # need at least this many diag lines before evaluating

DIAG_RE = re.compile(r"\[diag\] step=(\d+) speed=([\+\-\d.]+).*?red=(\d+)")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def get_ppo_pid():
    """First train_sb3.py python pid, or None. (Watchdog's own cmdline is
    hack_watchdog.py so it never self-matches.)"""
    try:
        out = subprocess.run(
            ["pgrep", "-f", "train_sb3.py"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        pids = [int(x) for x in out.split() if x.strip().isdigit()]
        return pids[0] if pids else None
    except Exception:
        return None


def kill_ppo(reason: str) -> bool:
    if not os.path.exists(PIN_RESUME):
        log("HACK detected but PIN_RESUME missing -- NOT killing "
            "(no clean resume target). Aborting kill.")
        return False
    pid = get_ppo_pid()
    if pid is None:
        log(f"HACK detected but no PPO pid found -- already gone? ({reason})")
        return False
    try:
        os.kill(pid, 9)
        log(f"HACK KILL pid={pid} ({reason}) -> supervisor recycles from "
            f"PIN_RESUME=70605000 (clean, NOT a rollback)")
        return True
    except Exception as e:
        log(f"kill failed pid={pid}: {e}")
        return False


def parse_diag(line: str):
    m = DIAG_RE.search(line)
    if not m:
        return None
    return int(m.group(1)), float(m.group(2)), int(m.group(3))


def evaluate(window):
    """Return (is_hack, stats) over the current window."""
    if not window or len(window) < MIN_WINDOW:
        return False, {}
    # episode resets within the window
    resets = 0
    prev = None
    for (s, _, _) in window:
        if prev is not None and s < prev and prev > 0:
            resets += 1
        prev = s
    speeds = [x[1] for x in window]
    mean_speed = sum(speeds) / len(speeds)
    sit = sum(1 for _, sp, r in window if sp < 0.5 and r == 0)
    sit_frac = sit / len(window)
    is_hack = (resets >= 4 and mean_speed < 1.2 and sit_frac > 0.6)
    return is_hack, dict(resets=resets, mean_speed=mean_speed,
                          sit_frac=sit_frac, n=len(window))


def main():
    log("hack_watchdog START")
    log(f"warmup={WARMUP_S}s window={WINDOW_LINES} min_window={MIN_WINDOW} "
        f"max_kills={MAX_KILLS} poll={POLL_S}s")
    log(f"PIN_RESUME={'present' if os.path.exists(PIN_RESUME) else 'MISSING (will not kill)'}")
    start = time.time()
    kills = 0
    window = []
    f = None
    try:
        f = open(PPO_LOG, "r")
        f.seek(0, 2)  # start at current end (don't process old history)
    except FileNotFoundError:
        log(f"no PPO log at {PPO_LOG} -- waiting for it to appear")
    while True:
        if f is None:
            try:
                f = open(PPO_LOG, "r"); f.seek(0, 2)
            except FileNotFoundError:
                time.sleep(POLL_S)
                continue
        chunk = f.read()
        if chunk:
            for ln in chunk.splitlines():
                d = parse_diag(ln)
                if d is not None:
                    window.append(d)
        if len(window) > WINDOW_LINES:
            window = window[-WINDOW_LINES:]
        armed = (time.time() - start) > WARMUP_S
        is_hack, stats = evaluate(window)
        if armed and is_hack:
            if kills < MAX_KILLS:
                log(f"HACK DETECTED: {stats} kills_so_far={kills}")
                if kill_ppo(str(stats)):
                    kills += 1
                # clear window so we don't re-fire on stale lines during recycle
                window = []
                # let supervisor recycle + relaunch before re-evaluating
                time.sleep(120)
            else:
                if not os.path.exists(RECURRING_FLAG):
                    log(f"HACK RECURRING (killed {kills}x already) -- STOPPING "
                        f"auto-kill to avoid flapping. Leaving for user "
                        f"diagnosis on wake. stats={stats}")
                    try:
                        open(RECURRING_FLAG, "w").write(
                            f"hack recurring after {kills} kills; "
                            f"last stats at {time.strftime('%H:%M:%S')}: {stats}\n"
                        )
                    except Exception:
                        pass
        time.sleep(POLL_S)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        log(f"watchdog crashed: {e}")
        sys.exit(1)
