"""Stage 1: dump CARLA recorder info (show_all) for selected routes of a finalized run, into scratch.

Reads <run>/seed*/recorder/*.log.zst read-only, decompresses into --scratch, asks a running CARLA server for
show_recorder_file_info(show_all=True) and saves the text (zstd-compressed) next to it.

Usage: python -I dump_recorder_info.py <run_dir> --routes 6673,23469 --scratch <dir> [--port 2000]
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--routes", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args()
    import carla

    client = carla.Client("localhost", a.port)
    client.set_timeout(300)
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    for seed_dir in sorted(Path(a.run_dir).glob("seed*")):
        for rid in a.routes.split(","):
            for zst in sorted((seed_dir / "recorder").glob(f"RouteScenario_{rid}_*.log.zst")):
                log = scratch / f"{seed_dir.name}_{zst.name[:-4]}"
                subprocess.run(["zstd", "-q", "-d", "-f", str(zst), "-o", str(log)], check=True)
                info = client.show_recorder_file_info(str(log.resolve()), True)
                txt = log.with_suffix(".info.txt")
                txt.write_text(info)
                subprocess.run(["zstd", "-q", "-f", "--rm", str(txt)], check=True)
                log.unlink()
                print(seed_dir.name, rid, len(info), flush=True)


if __name__ == "__main__":
    main()
