#!/usr/bin/env python3
"""One-shot upload of the final report to the Overleaf project (no daemon).

Only these names are ever written on Overleaf:
  final.tex, final_references.bib        project root      (from report/)
  figures/final_*.pdf                     figures folder    (from report/figures/, only those final.tex includes)
The script refuses to write any other name. Figures that final.tex includes under other names (e.g.
figures/consistency.pdf) must already exist on Overleaf with the same bytes as the local copy; they are never uploaded.

Text files are merged, not blindly replaced: the copy pushed last time is kept in $OLSYNC_DIR/final/ (default
~/.local/state/olsync/final/). If Overleaf's copy differs from it, someone edited it there; their edits are 3-way merged
into the local file first (backed up), and a conflict is written to report/<name>.conflict and nothing is uploaded.

After uploading, the project zip is downloaded again to check that the uploaded files match the local ones and that
every other file in the project is byte-identical to before. The project's main document is never changed.

Auth: the `overleaf_session2` cookie in $OL_COOKIE only (never stored).
usage: OL_COOKIE=... python scripts/overleaf_push.py [--dry-run]
"""
import argparse
import fnmatch
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from overleaf_sync import BASE, PID, ROOT_FOLDER, Overleaf, AuthError, merge3, same  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "report"
MAIN = "final.tex"
TEXT_FILES = ["final.tex", "final_references.bib"]
ALLOWED = ["final.tex", "final_references.bib", "figures/final_*.pdf"]
STATE = Path(os.environ.get("OLSYNC_DIR", Path.home() / ".local/state/olsync")) / "final"
MIME = {".tex": "text/x-tex", ".bib": "text/x-bibtex", ".pdf": "application/pdf"}


def h(b):
    return hashlib.sha256(b).hexdigest()


def allowed(name):
    return any(fnmatch.fnmatchcase(name, pat) for pat in ALLOWED)


def project_zip(ol):
    ol._ensure()
    r = ol.client.get(f"{BASE}/project/{PID}/download/zip")
    if "zip" not in r.headers.get("content-type", ""):
        raise AuthError(f"zip download gave HTTP {r.status_code} (cookie expired?)")
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}


def project_tree(ol):
    """Root folder of the project (with folder ids), from the editor's socket.io joinProject handshake."""
    ol._ensure()
    c = ol.client
    c.get(f"{BASE}/project/{PID}")
    r = c.get(f"{BASE}/socket.io/1/", params={"projectId": PID, "t": int(time.time() * 1000)})
    if r.status_code != 200:
        raise RuntimeError(f"socket.io handshake failed: HTTP {r.status_code}")
    sid = r.text.split(":")[0]
    try:
        for _ in range(8):
            body = c.get(f"{BASE}/socket.io/1/xhr-polling/{sid}", params={"t": int(time.time() * 1000)}).text
            frames = body.split("\ufffd")[2::2] if body.startswith("\ufffd") else [body]
            for f in frames:
                if f.startswith("5:::"):
                    msg = json.loads(f[4:])
                    if msg.get("name") == "joinProjectResponse":
                        return msg["args"][0]["project"]["rootFolder"][0]
    finally:
        c.get(f"{BASE}/socket.io/1/xhr-polling/{sid}", params={"disconnect": 1})
    raise RuntimeError("no joinProjectResponse from Overleaf")


def upload(ol, name, data, folder_id):
    assert allowed(name), name
    base = name.rsplit("/", 1)[-1]
    mime = MIME[Path(base).suffix]
    for attempt in (0, 1):
        r = ol.client.post(f"{BASE}/project/{PID}/upload", params={"folder_id": folder_id},
                           headers={"X-Csrf-Token": ol._token(), "Accept": "application/json"},
                           data={"name": base, "type": mime}, files={"qqfile": (base, data, mime)})
        if r.status_code == 403 and attempt == 0:
            ol.csrf = None
            continue
        ok = r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json") \
            and r.json().get("success")
        if not ok:
            raise RuntimeError(f"upload of {name} failed: HTTP {r.status_code} {r.text[:200]}")
        return


def included_figures(tex):
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", re.sub(r"(?<!\\)%.*", "", tex))
    return sorted(set(names))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="show what would be uploaded, change nothing")
    args = ap.parse_args()
    if not os.environ.get("OL_COOKIE"):
        sys.exit("set OL_COOKIE to the overleaf_session2 cookie (it is never stored)")

    ol = Overleaf()
    root = project_tree(ol)
    if root["_id"] != ROOT_FOLDER:
        sys.exit(f"root folder id {root['_id']} != expected {ROOT_FOLDER}")
    folders = {sub["name"]: sub["_id"] for sub in root.get("folders", [])}
    if "figures" not in folders:
        sys.exit("no figures/ folder in the Overleaf project")
    before = project_zip(ol)

    # what final.tex needs
    local = {n: (REPORT / n).read_bytes() for n in TEXT_FILES}
    figs = included_figures(local[MAIN].decode())
    plan = {}   # remote name -> bytes
    for f in figs:
        name = f if f.endswith(".pdf") else f + ".pdf"
        data = (REPORT / name).read_bytes()
        if allowed(name):
            if before.get(name) != data:
                plan[name] = data
        elif before.get(name) is None:
            sys.exit(f"{name} is included by {MAIN} but missing on Overleaf, and is not on the upload list")
        elif before[name] != data:
            sys.exit(f"{name} on Overleaf differs from the local copy; it is not on the upload list, fix by hand")

    # text files: merge Overleaf edits made since the last push
    STATE.mkdir(parents=True, exist_ok=True)
    for n in TEXT_FILES:
        text, remote = local[n].decode(), before.get(n)
        base_file = STATE / (n + ".base")
        if remote is not None:
            remote = remote.decode()
            base = base_file.read_text() if base_file.exists() else None
            if base is None and not same(remote, text):
                sys.exit(f"{n} already exists on Overleaf, differs from report/{n}, and was not pushed by this "
                         "script: merge it by hand first")
            if base is not None and not same(remote, base):        # edited on Overleaf since the last push
                merged, clean = merge3(text, base, remote)
                if not clean:
                    (REPORT / (n + ".conflict")).write_text(merged)
                    sys.exit(f"{n}: Overleaf edits conflict with local edits; see report/{n}.conflict. Nothing uploaded.")
                if not args.dry_run:
                    (STATE / f"{n}.local-before-merge.{time.strftime('%Y%m%d-%H%M%S')}").write_text(text)
                    (REPORT / n).write_text(merged)
                print(f"{n}: merged Overleaf edits into report/{n}")
                text = merged
            if same(remote, text):
                if not args.dry_run:
                    base_file.write_text(remote)
                continue
        plan[n] = text.encode()

    for name in plan:
        if not allowed(name):
            sys.exit(f"refusing to write {name}")
    if not plan:
        print("Overleaf is up to date; nothing to upload")
        return
    for name, data in plan.items():
        state = "replace" if name in before else "new"
        print(f"{'would upload' if args.dry_run else 'upload'} {name} ({len(data)} bytes, {state})")
    if args.dry_run:
        return

    for name, data in plan.items():
        upload(ol, name, data, folders["figures"] if name.startswith("figures/") else ROOT_FOLDER)

    after = project_zip(ol)
    bad = []
    for name, data in plan.items():
        got = after.get(name)
        if got is None:
            bad.append(f"{name}: missing after upload")
        elif name in TEXT_FILES:
            if not same(got.decode(), data.decode()):
                bad.append(f"{name}: content differs after upload")
        elif got != data:
            bad.append(f"{name}: bytes differ after upload")
    for name, data in before.items():
        if name not in plan and after.get(name) != data:
            bad.append(f"{name}: changed although it was not uploaded")
    extra = sorted(set(after) - set(before) - set(plan))
    if extra:
        bad.append(f"unexpected new files: {extra}")
    if bad:
        sys.exit("verification failed:\n  " + "\n  ".join(bad))
    for n in TEXT_FILES:
        if n in after:
            (STATE / (n + ".base")).write_text(after[n].decode())
    print(f"verified: {len(plan)} file(s) uploaded and identical; the other {len(before) - len(set(plan) & set(before))} "
          f"file(s) unchanged")


if __name__ == "__main__":
    main()
