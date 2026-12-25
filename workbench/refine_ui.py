"""Local, authenticated workbench routes. No file paths are accepted from clients."""
from pathlib import Path
import csv
import json
import re
import secrets
import shutil
import sys
import threading
import zipfile

LOCK = threading.BoundedSemaphore(1)
BASE = Path(__file__).resolve().parent
if str(BASE / "src") not in sys.path:
    sys.path.insert(0, str(BASE / "src"))


def _result_folder(work):
    root = work / "refinements"
    if root.is_symlink():
        raise ValueError("Invalid results folder.")
    root.mkdir(exist_ok=True)
    return root


def _result(root, key):
    if not re.fullmatch("[a-f0-9]{24}", key):
        raise ValueError("Invalid run.")
    path = root / key
    if not path.is_dir() or path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError("Result unavailable.")
    return path


def _write(input_dir, payload):
    from spaanno_refine.tables import make_example, INPUTS
    if payload.get("demo") is True:
        return make_example(input_dir)
    files = payload.get("files")
    if not isinstance(files, dict) or len(files) != 4 or set(files) - set(INPUTS):
        raise ValueError("Choose counts.csv, coords.csv, projection.csv and observed.csv or mask.csv.")
    input_dir.mkdir()
    for name, content in files.items():
        if not isinstance(content, str) or "\x00" in content:
            raise ValueError("UTF-8 CSV files required.")
        (input_dir / name).write_bytes(content.encode("utf-8"))


def _run(root, payload):
    from spaanno_refine.tables import run
    key = secrets.token_hex(12)
    folder = root / key
    folder.mkdir()
    try:
        inputs, out = folder / "inputs", folder / "results"
        _write(inputs, payload)
        report = run(inputs, out)
        (folder / "README.txt").write_text(
            "Local residual correction with SpaAnno. Reproduce with the installed package:\n"
            "python -m spaanno_refine --input inputs --out-dir reproduced\n"
            "Entries in updated.csv are predictions at held sites only. completed.csv includes "
            "measurements unchanged. change.csv is updated minus original prediction. "
            "See report.json for versions and file hashes.\n", encoding="utf-8")
        for kind, files in [
                ("results", list(out.glob("*")) + [folder / "README.txt"]),
                ("replay", list(out.glob("*")) + list(inputs.glob("*")) + [folder / "README.txt"]),
                ("example", list(inputs.glob("*")) if payload.get("demo") is True else [])]:
            if not files:
                continue
            with zipfile.ZipFile(folder / (kind+".zip"), "x", zipfile.ZIP_DEFLATED) as z:
                for f in files:
                    z.write(f, f.relative_to(inputs if kind=="example" else folder))
        return {"key":key, "report":report, "demo":payload.get("demo") is True}
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _preview(folder, payload):
    import numpy as np
    import pandas as pd
    from spaanno_refine.tables import _read
    inputs = folder / "inputs"
    gene, section = str(payload.get("gene")), str(payload.get("section"))
    coords = _read(inputs / "coords.csv")
    if "section" not in coords:
        coords["section"] = "1"
    if "role" not in coords:
        coords["role"] = "use"
    z = coords.loc[coords.section == section]
    if z.empty:
        raise ValueError("Section unavailable.")
    def col(path):
        t = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False,
                        usecols=["site", gene]).set_index("site")
        return t.loc[z.index, gene].replace("", np.nan).astype(float).to_numpy()
    pred = col(inputs / "projection.csv")
    after = col(folder / "results/updated.csv")
    complete = col(folder / "results/completed.csv")
    def value(x):
        return float(x) if np.isfinite(x) else None
    return {"points":[[str(k), float(x), float(y), value(p), value(a), value(v), role=="buffer"]
                      for k, x, y, p, a, v, role in zip(z.index,z.x,z.y,pred,after,complete,z.role)]}


def route(handler, path, work):
    root = _result_folder(work)
    download = re.fullmatch(r"/refine/([0-9a-f]{24})/(example|results|replay)\.zip", path)
    if download and handler.command == "GET":
        return handler.file(_result(root, download[1]) / (download[2]+".zip"))
    if handler.command != "POST" or path not in ("/api/refine", "/api/refine/preview"):
        return handler.respond({"error":"Unknown command."},404)
    length = int(handler.headers.get("Content-Length", "0"))
    if not 0 < length <= 64*1024**2:
        raise ValueError("The workbench accepts requests up to 64 MiB. Use the CLI for larger files.")
    if not LOCK.acquire(blocking=False):
        return handler.respond({"error":"Another correction is running. Try again shortly."},409)
    try:
        payload = json.loads(handler.rfile.read(length))
        if not isinstance(payload, dict):
            raise ValueError("Invalid request.")
        if path == "/api/refine":
            result = _run(root, payload)
        else:
            result = _preview(_result(root,str(payload.get("key"))), payload)
        return handler.respond(result)
    finally:
        LOCK.release()

