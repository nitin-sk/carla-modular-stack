"""Reproduce the route-24906 CARLA segfault (load_world Town03 after Town04) with map loads only.

Each trial: fresh CARLA (same flags as Bench2Drive's evaluator), sync mode dt=0.05 like the evaluator, then
load_world(town, reset_settings=False) for every town in the sequence, ticking 20 frames after each load.
Logs per load: wall time, success, GPU memory used (nvidia-smi), CARLA RSS. A sampler logs VRAM at 2 Hz.

Usage: python -I repro_load_crash.py --out <dir> --trials N --seq Town04,Town03 [--tag name]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

CARLA = Path.home() / "av/carla/CarlaUE4.sh"
PORT = 30500


def vram_mb() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return int(out[0]) if out else -1


def rss_mb(pid: int) -> float:
    try:
        tot = 0
        for p in [pid] + [int(c) for c in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True,
                                                          text=True).stdout.split()]:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("VmRSS"):
                    tot += int(line.split()[1])
        return tot / 1024
    except OSError:
        return -1.0


def server_pid() -> int | None:
    out = subprocess.run(["pgrep", "-f", f"CarlaUE4-Linux-Shipping.*carla-rpc-port={PORT}"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def trial(i: int, seq: list[str], out: Path, log) -> dict:
    import carla

    env = dict(os.environ, VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json")
    srv_log = open(out / f"carla_trial{i}.log", "w")
    proc = subprocess.Popen([str(CARLA), "-RenderOffScreen", "-nosound", f"-carla-rpc-port={PORT}",
                             "-graphicsadapter=0"], stdout=srv_log, stderr=subprocess.STDOUT,
                            start_new_session=True, env=env)
    sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used", "--format=csv,noheader",
                                "-lms", "500"], stdout=open(out / f"vram_trial{i}.csv", "w"))
    res = {"trial": i, "seq": seq, "loads": [], "crashed_at": None}
    try:
        time.sleep(30)  # same fixed wait as Bench2Drive's evaluator before its first connection
        t0 = time.time()
        while True:
            try:
                # a NEW client per attempt: rpclib connects once, at construction; a refused first
                # connection leaves that client object hanging forever
                client = carla.Client("localhost", PORT)
                client.set_timeout(60)
                world = client.get_world()
                break
            except RuntimeError:
                if time.time() - t0 > 300:
                    raise
                time.sleep(5)
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
        world.apply_settings(s)
        client.set_timeout(120)
        for k, town in enumerate(seq):
            pid = server_pid()
            before = {"vram_mb": vram_mb(), "rss_mb": rss_mb(pid) if pid else -1}
            t = time.time()
            try:
                world = client.load_world(town, reset_settings=False)
                for _ in range(20):
                    world.tick()
                ok, err = True, None
            except RuntimeError as e:
                ok, err = False, str(e)[:200]
            rec = {"k": k, "town": town, "ok": ok, "err": err, "load_s": round(time.time() - t, 2),
                   "before": before, "after": {"vram_mb": vram_mb(), "rss_mb": rss_mb(pid) if pid else -1},
                   "server_alive": proc.poll() is None and server_pid() is not None}
            res["loads"].append(rec)
            log(json.dumps(rec))
            if not ok or not rec["server_alive"]:
                res["crashed_at"] = k
                break
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        sampler.terminate()
        subprocess.run(["pkill", "-9", "-f", f"carla-rpc-port={PORT}"])
        time.sleep(5)
    srv = (out / f"carla_trial{i}.log").read_text(errors="replace")
    res["segfault_in_server_log"] = "Signal 11" in srv
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "loads.jsonl", "a")

    def log(s: str) -> None:
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    results = [trial(i, a.seq.split(","), out, log) for i in range(a.trials)]
    summary = {"tag": a.tag, "trials": a.trials,
               "crashes": [r["crashed_at"] for r in results],
               "segfaults": sum(r["segfault_in_server_log"] for r in results)}
    (out / "summary.json").write_text(json.dumps({"summary": summary, "trials": results}, indent=1))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
