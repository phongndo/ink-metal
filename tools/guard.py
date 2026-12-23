#!/usr/bin/env python3
"""Run a command while protecting the Mac: pause when hot, stop on swap growth or excess SSD writes.

usage: guard.py [--cool C] [--write-gb N] [--power FILE] -- command ...

The chip throttles itself near its limits; this keeps well below them. A pause (SIGSTOP) lets queued
GPU work finish and submits no more. `--cool` waits for that GPU temperature before starting, up to 90 seconds.
A pause is reported because it invalidates a timing.

Only one guarded job runs at a time on this Mac, so timings do not disturb each other and two copies of the
model never share memory. Later jobs queue.
"""

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

PAUSE_C, RESUME_C, ABORT_C = 95.0, 65.0, 98.0
SWAP_GROWTH_MB = 256
COOL_SECONDS = 90
TIMED_BELOW_C = 70  # a job that asks for a cooler start than this is being timed
COOL_FLOOR_C = 55  # far below throttling, so waiting for less only wastes the queue's time


def swap_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.findall(r"used = ([\d.]+)M", out)[0])


def ssd_written():
    """Bytes written to the busiest physical disk since boot."""
    out = subprocess.run(["ioreg", "-rc", "IOBlockStorageDriver", "-w0"], capture_output=True, text=True).stdout
    return max(int(x) for x in re.findall(r'"Bytes \(Write\)"=(\d+)', out))


class Sensors:
    def __init__(self):
        self.p = subprocess.Popen(["macmon", "pipe", "-i", "1000"], stdout=subprocess.PIPE, text=True)

    def read(self):
        line = self.p.stdout.readline() if self.p.stdout else ""
        if not line:
            raise RuntimeError("macmon stopped")
        d = json.loads(line)
        t = d["temp"]
        return max(t["cpu_temp_avg"], t["gpu_temp_avg"]), t["gpu_temp_avg"], d.get("sys_power", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cool", type=float, default=55)
    ap.add_argument("--write-gb", type=float, default=2)
    ap.add_argument("--minutes", type=float, default=5, help="stop the job after this long, so others get the GPU")
    ap.add_argument("--first", action="store_true", help="go to the front of the queue (short, blocking jobs only)")
    ap.add_argument("--light", action="store_true", help="untimed and small in memory: skip the queue")
    ap.add_argument("--power", help="write the time and the Mac's power in watts to this file, once a second")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not shutil.which("macmon"):
        sys.exit("guard: no macmon to read temperatures with; load the project's dev shell")
    with beside() if a.light else turn(first=a.first, alone=a.cool < TIMED_BELOW_C):
        code = run(a, cmd)
    sys.exit(code)


@contextlib.contextmanager
def beside():
    """Runs next to an untimed job, but never next to a timed one."""
    with (Path.home() / ".cache/ink-metal/light.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_SH)
        yield


@contextlib.contextmanager
def turn(first, alone):
    """Waits for this job's place in the queue, then holds the GPU. Jobs run in order, `--first` ones before others."""
    root = Path.home() / ".cache/ink-metal"
    queue = root / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    ticket = queue / f"{0 if first else 1}-{time.time_ns():020d}-{os.getpid()}"
    ticket.touch()

    def waiting(t):
        try:
            os.kill(int(t.name.split("-")[2]), 0)
        except ProcessLookupError:
            t.unlink(missing_ok=True)
            return False
        return True

    try:
        while min(t for t in queue.iterdir() if waiting(t)) != ticket:
            time.sleep(0.5)
        with (root / "gpu.lock").open("w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            ticket.unlink(missing_ok=True)
            with (root / "light.lock").open("w") as light:
                if alone:
                    fcntl.flock(light, fcntl.LOCK_EX)
                yield
    finally:
        ticket.unlink(missing_ok=True)


def run(a, cmd):
    s = Sensors()
    t, gpu, _ = s.read()
    began = time.time()
    # The GPU decides when a timing may start: other CPU work can keep the whole chip warm for a long time.
    while gpu > max(a.cool, COOL_FLOOR_C) and time.time() - began < COOL_SECONDS:
        t, gpu, _ = s.read()
    began = time.time()
    swap0, wr0, start = swap_mb(), ssd_written(), t
    child = subprocess.Popen(cmd, start_new_session=True)
    peak, pw, pauses, paused, why = t, 0.0, 0, False, None
    power = []

    def send(sig):
        with contextlib.suppress(ProcessLookupError, PermissionError):  # macOS: EPERM once it has exited
            os.killpg(child.pid, sig)

    def kill(sig=signal.SIGTERM):
        send(signal.SIGCONT)
        send(sig)

    try:
        while child.poll() is None:
            t, _, sysw = s.read()
            peak, pw = max(peak, t), max(pw, sysw)
            power.append(f"{time.time():.2f} {sysw:.2f}\n")
            if t >= ABORT_C:
                why = f"{t:.0f} C"
            elif swap_mb() - swap0 > SWAP_GROWTH_MB:
                why = "swap growth"
            elif ssd_written() - wr0 > a.write_gb * 1e9:
                why = "SSD write budget"
            elif time.time() - began > a.minutes * 60:
                why = f"{a.minutes:g} minute limit"
            if why:
                kill()
                time.sleep(3)
                if child.poll() is None:
                    kill(signal.SIGKILL)
                break
            if not paused and t >= PAUSE_C:
                send(signal.SIGSTOP)
                paused = True
                pauses += 1
            elif paused and t <= RESUME_C:
                send(signal.SIGCONT)
                paused = False
    except BaseException:
        kill()
        raise
    finally:
        s.p.kill()
    rc = child.wait()
    if a.power:
        Path(a.power).write_text("".join(power))
    print(
        f"[guard] start {start:.0f}C peak {peak:.0f}C peak_sys {pw:.0f}W pauses {pauses} "
        f"swap {swap_mb() - swap0:+.0f}MB ssd_writes {(ssd_written() - wr0) / 1e9:.2f}GB"
        + (f" ABORTED: {why}" if why else "")
        + (" TIMING INVALID (paused)" if pauses else ""),
        file=sys.stderr,
    )
    return 75 if why else rc


if __name__ == "__main__":
    main()
