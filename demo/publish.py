"""Copy the interactive demo into the project page (docs/demo/app/), unchanged.

Run after demo/make_data.py whenever the demo or its data change:
    python demo/publish.py
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DST = HERE.parent / "docs" / "demo" / "app"

(DST / "data").mkdir(parents=True, exist_ok=True)
for old in (DST / "data").glob("*.json"):
    old.unlink()
shutil.copy2(HERE / "index.html", DST / "index.html")
for f in sorted((HERE / "data").glob("*.json")):
    shutil.copy2(f, DST / "data" / f.name)
print("copied", 1 + len(list((DST / "data").glob("*.json"))), "files to", DST)
