"""Run independent QE single points and record allocated-core timing data."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from fetch_pseudos import MANIFEST as PSEUDO_MANIFEST, verify


ROOT = Path(__file__).resolve().parent
FIELDS = ["case", "fidelity", "repeat", "started_utc", "launcher", "cores",
          "wall_seconds", "allocated_core_hours", "return_code", "scf_converged",
          "job_done", "output_file", "error_file"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", default="pw.x",
                        help='Executable or MPI launcher, e.g. "mpirun -np 8 pw.x"')
    parser.add_argument("--cores", type=int, default=1,
                        help="Allocated CPU cores; used only for core-hour accounting")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--case", action="append", help="Case name; omit to run all eight")
    args = parser.parse_args()
    if args.cores < 1 or args.repeat < 1:
        parser.error("--cores and --repeat must be positive")
    command = shlex.split(args.launcher)
    if not command:
        parser.error("--launcher is empty")
    if shutil.which(command[0]) is None:
        parser.error(f"Launcher not found: {command[0]}")

    for symbol, expected in PSEUDO_MANIFEST["files"].items():
        path = ROOT / "pseudo" / f"{symbol}.upf"
        if not path.exists():
            parser.error(f"Missing {path}; run fetch_pseudos.py first")
        verify(symbol, path.read_bytes(), expected)

    cases = json.loads((ROOT / "cases.json").read_text(encoding="utf-8"))["cases"]
    selected = set(args.case or [item["case"] for item in cases])
    known = {item["case"] for item in cases}
    if selected - known:
        parser.error(f"Unknown cases: {sorted(selected - known)}")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    ledger = results / "timings.csv"
    with ledger.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if ledger.stat().st_size == 0:
            writer.writeheader()
        for index, item in enumerate(cases):
            name = item["case"]
            if name not in selected:
                continue
            for repetition in range(1, args.repeat + 1):
                # Alternate order to reduce systematic run-order effects.
                fidelities = ("pbe", "r2scan") if (index + repetition) % 2 else ("r2scan", "pbe")
                for fidelity in fidelities:
                    scratch = ROOT / "scratch" / f"{name}_{fidelity}_rep{repetition}"
                    if scratch.exists():
                        raise FileExistsError(f"Fresh-run scratch directory already exists: {scratch}")
                    scratch.mkdir(parents=True)
                    input_file = ROOT / "inputs" / name / f"{fidelity}.in"
                    input_text = input_file.read_text(encoding="ascii")
                    declared_outdir = f"./scratch/{name}_{fidelity}/"
                    if declared_outdir not in input_text:
                        raise ValueError(f"Unexpected outdir in {input_file}")
                    # Each repeat gets its own fresh directory without editing the saved input.
                    input_text = input_text.replace(declared_outdir,
                                                    f"./scratch/{scratch.name}/")
                    output = results / f"{name}_{fidelity}_rep{repetition}.out"
                    error = results / f"{name}_{fidelity}_rep{repetition}.err"
                    started = datetime.now(timezone.utc).isoformat()
                    print(f"{name} {fidelity} repeat {repetition}", flush=True)
                    begin = time.perf_counter()
                    with output.open("w", encoding="utf-8") as out, error.open("w", encoding="utf-8") as err:
                        completed = subprocess.run(command, input=input_text, text=True,
                                                   stdout=out, stderr=err, cwd=ROOT,
                                                   check=False)
                    elapsed = time.perf_counter() - begin
                    text = output.read_text(encoding="utf-8", errors="replace")
                    row = {
                        "case": name, "fidelity": fidelity, "repeat": repetition,
                        "started_utc": started, "launcher": args.launcher, "cores": args.cores,
                        "wall_seconds": f"{elapsed:.6f}",
                        "allocated_core_hours": f"{elapsed * args.cores / 3600:.8f}",
                        "return_code": completed.returncode,
                        "scf_converged": "convergence has been achieved" in text,
                        "job_done": "JOB DONE." in text,
                        "output_file": str(output.relative_to(ROOT)),
                        "error_file": str(error.relative_to(ROOT)),
                    }
                    writer.writerow(row)
                    stream.flush()
                    if not row["job_done"] or not row["scf_converged"] or completed.returncode:
                        raise RuntimeError(f"QE failed or did not converge: {output}")


if __name__ == "__main__":
    main()
