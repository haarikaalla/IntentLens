"""One-command driver: runs every analysis, writes figures, tables, numbers.tex and timings.

Usage: python run_analysis.py
"""
import json
import platform
import sys
import time

import numpy as np
import scipy

import common
from common import OUT, RES, write_numbers

MODULES = ["geometry", "reanalysis", "calsim", "conformal_sim", "fatigue_sim", "adaptive_sim", "reported_figs"]


def _run_module(name):
    """Run one module in a worker process, cache and return its registered numbers and results."""
    t = time.time()
    __import__(name).run()
    secs = round(time.time() - t, 1)
    CACHE.mkdir(exist_ok=True)
    (CACHE / f"{name}.json").write_text(json.dumps({"num": common.NUM, "out": common.OUT, "secs": secs},
                                                   default=common._json_default))
    return name, dict(common.NUM), dict(common.OUT), secs


CACHE = RES / "cache"


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.time()
    OUT["environment"] = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                          "platform": platform.platform()}
    only = sys.argv[1:] or MODULES
    timings, failed = {}, []
    # Modules are independent and individually seeded, so running them in parallel is reproducible.
    with ProcessPoolExecutor(max_workers=len(only)) as ex:
        futs = {ex.submit(_run_module, n): n for n in only}
        for fut in as_completed(futs):
            try:
                name, nums, outs, secs = fut.result()
            except Exception as e:  # keep the other modules' results
                failed.append(futs[fut])
                print(f"[{futs[fut]}] FAILED: {e!r}", flush=True)
                continue
            timings[name] = secs
            print(f"[{name}] done in {secs} s", flush=True)
    for name in MODULES:  # merge cached results so a subset rerun still writes complete outputs
        f = CACHE / f"{name}.json"
        if f.exists():
            d = json.loads(f.read_text())
            common.NUM.update(d["num"])
            OUT.update(d["out"])
            timings.setdefault(name, d["secs"])
    if failed:
        sys.exit(f"failed modules: {failed}")
    OUT["timings_s"] = timings
    if all((CACHE / f"{n}.json").exists() for n in MODULES):
        write_numbers()
    print(json.dumps({k: OUT[k] for k in ("grid", "sim_bounds", "fatigue_structure", "budget", "always_ask") if k in OUT},
                     indent=1, default=common._json_default))
    print(f"total {time.time() - t0:.0f} s; {len(common.NUM)} macros")


if __name__ == "__main__":
    main()
