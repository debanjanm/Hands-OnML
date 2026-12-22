#!/usr/bin/env python3
"""Run every unit and report PASS / SKIP / FAIL. Changes nothing unless --save is given.

Units live in numbered folders (NN_name/). Inside them the runner runs
  * notebooks  NN-*.ipynb   (executed top to bottom; a failing cell is a FAIL)
  * scripts    NN-*.py      (executed as a program; non-zero exit is a FAIL)

A unit is SKIPPED, not failed, when an optional dependency is missing (ImportError) or Java is
missing for Spark. Nothing here needs the network.

    python run_notebooks.py                 # everything
    python run_notebooks.py 02 10_tracking  # only paths containing one of these
    python run_notebooks.py --save          # write fresh outputs back into the notebooks

Needs: nbformat, nbclient, ipykernel.
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
JAVA_HINTS = ("JAVA_HOME", "Java gateway", "java: command not found", "Unable to locate a Java Runtime")


def units(filters):
    files = sorted(p for p in ROOT.glob("[0-9][0-9]_*/[0-9][0-9]-*") if p.suffix in (".ipynb", ".py"))
    return [p for p in files if not filters or any(f in str(p.relative_to(ROOT)) for f in filters)]


def run_script(path):
    with tempfile.TemporaryDirectory() as tmp:   # run elsewhere so scripts cannot litter the repo
        proc = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, cwd=tmp, timeout=900,
                              env={**os.environ, "MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1"})
    if proc.returncode == 0:
        return "PASS", ""
    err = proc.stderr.strip()
    if "ModuleNotFoundError" in err or "ImportError" in err:
        return "SKIP", err.splitlines()[-1][:160]
    if any(h in err for h in JAVA_HINTS):
        return "SKIP", "Java not available for Spark"
    return "FAIL", (err.splitlines() or ["non-zero exit"])[-1][:200]


def run_notebook(path, save):
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    nb = nbformat.read(path, as_version=4)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": tmp}}).execute()
    except CellExecutionError as exc:
        text = str(exc)
        if "ModuleNotFoundError" in text or "ImportError" in text:
            return "SKIP", "optional library missing"
        if any(h in text for h in JAVA_HINTS):
            return "SKIP", "Java not available for Spark"
        lines = [l for l in text.strip().splitlines() if l.strip()]
        return "FAIL", lines[-1][:200] if lines else "cell error"
    if save:
        for cell in nb.cells:
            if cell.cell_type == "code":   # warnings carry local paths; keep only real results
                cell.outputs = [o for o in cell.outputs if o.get("name") != "stderr"]
        nbformat.write(nb, path)
    return "PASS", ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="run only paths containing one of these strings")
    ap.add_argument("--save", action="store_true", help="write executed outputs back into notebooks")
    args = ap.parse_args()
    todo = units(args.only)
    if not todo:
        print("nothing to run")
        return 0
    counts = {"PASS": 0, "SKIP": 0, "FAIL": 0}
    for path in todo:
        status, note = run_script(path) if path.suffix == ".py" else run_notebook(path, args.save)
        counts[status] += 1
        print(f"{status:4}  {path.relative_to(ROOT)}" + (f"   {note}" if note else ""), flush=True)
    print(f"\n{counts['PASS']} passed, {counts['SKIP']} skipped, {counts['FAIL']} failed")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
