#!/usr/bin/env python3
"""Two-way sync: report/main.tex  <->  Overleaf project file phase1.tex.

Runs as a daemon (see scripts/overleaf_sync.sh). Every few seconds it checks
the local file; every --poll seconds (or right after a local save) it pulls
phase1.tex out of the Overleaf project zip. Then:

  only local changed   -> upload main.tex as phase1.tex
  only Overleaf changed -> overwrite main.tex with phase1.tex
  both changed          -> 3-way merge (git merge-file) against the last synced
                           version; a clean merge goes to both sides, a
                           conflicting one is written to report/main.conflict.tex
                           and syncing pauses until you fix main.tex and delete
                           that file (your main.tex then wins).

Only phase1.tex is ever written on Overleaf (never the teammates' documents or
phase1_step3.tex). Every overwritten version, local or remote, is backed up to
$OLSYNC_DIR/backups first.

Auth: the `overleaf_session2` browser cookie, read on every request from
$OL_COOKIE or ~/.config/overleaf/cookie (so a refreshed cookie needs no restart).
"""
import argparse
import fcntl
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zipfile
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

BASE = "https://www.overleaf.com"
PID = "6abf743a0e4ab47f6b65cc56"
ROOT_FOLDER = "6abf743a0e4ab47f6b65cc55"
REMOTE_NAME = "phase1.tex"

REPO = Path(__file__).resolve().parents[1]
LOCAL = REPO / "report" / "main.tex"
CONFLICT = REPO / "report" / "main.conflict.tex"
STATE_DIR = Path(os.environ.get("OLSYNC_DIR", Path.home() / ".local/state/olsync"))
STATE = STATE_DIR / "state.json"
BASE_COPY = STATE_DIR / "base.tex"
BACKUPS = STATE_DIR / "backups"
COOKIE_FILE = Path.home() / ".config/overleaf/cookie"
KEEP_BACKUPS = 100

log = logging.getLogger("olsync")


class AuthError(RuntimeError):
    pass


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def same(a, b):
    """Equal up to trailing whitespace / line endings (Overleaf may normalise these)."""
    return a.replace("\r\n", "\n").rstrip() == b.replace("\r\n", "\n").rstrip()


# ---------------------------------------------------------------- Overleaf --
class Overleaf:
    def __init__(self):
        self.client = None
        self.cookie = None
        self.csrf = None

    def _ensure(self):
        raw = os.environ.get("OL_COOKIE") or (COOKIE_FILE.read_text().strip() if COOKIE_FILE.exists() else "")
        if not raw:
            raise AuthError(f"no cookie: set OL_COOKIE or write it to {COOKIE_FILE}")
        if raw.startswith("overleaf_session2="):
            raw = raw.split("=", 1)[1]
        if raw != self.cookie:  # new / refreshed cookie -> new session
            if self.client:
                self.client.close()
            val = raw if "%" in raw else urllib.parse.quote(raw, safe="")
            self.client = httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, cookies={"overleaf_session2": val},
                                       follow_redirects=True, timeout=120)
            self.cookie, self.csrf = raw, None

    def fetch(self):
        """Current text of phase1.tex (the zip download flushes live edits first)."""
        self._ensure()
        r = self.client.get(f"{BASE}/project/{PID}/download/zip")
        if "zip" not in r.headers.get("content-type", ""):
            raise AuthError(f"zip download gave HTTP {r.status_code} {r.headers.get('content-type')} "
                            f"(cookie expired?) final url {r.url}")
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            if REMOTE_NAME not in z.namelist():
                raise RuntimeError(f"{REMOTE_NAME} not found in the Overleaf project root")
            return z.read(REMOTE_NAME).decode("utf-8")

    def _token(self):
        if not self.csrf:
            r = self.client.get(f"{BASE}/project/{PID}")
            meta = BeautifulSoup(r.content, "html.parser").find("meta", {"name": "ol-csrfToken"})
            if meta is None:
                raise AuthError(f"no CSRF token on project page (HTTP {r.status_code}, cookie expired?)")
            self.csrf = meta["content"]
        return self.csrf

    def upload(self, text):
        """Overwrite phase1.tex (uploading an existing name replaces its contents)."""
        self._ensure()
        for attempt in (0, 1):
            r = self.client.post(f"{BASE}/project/{PID}/upload", params={"folder_id": ROOT_FOLDER},
                                 headers={"X-Csrf-Token": self._token(), "Accept": "application/json"},
                                 data={"name": REMOTE_NAME, "type": "text/x-tex"},
                                 files={"qqfile": (REMOTE_NAME, text.encode(), "text/x-tex")})
            if r.status_code == 403 and attempt == 0:
                self.csrf = None  # stale token, refetch once
                continue
            ok = r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json") \
                and r.json().get("success")
            if not ok:
                raise RuntimeError(f"upload failed: HTTP {r.status_code} {r.text[:200]}")
            return


# ------------------------------------------------------------------- state --
def load_state():
    if STATE.exists():
        st = json.loads(STATE.read_text())
        st["base"] = BASE_COPY.read_text()
        return st
    return None


def save_state(local_text, remote_text, base_text, conflict=False):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    BASE_COPY.write_text(base_text)
    STATE.write_text(json.dumps({"local_hash": sha(local_text), "remote_hash": sha(remote_text),
                                 "conflict": conflict, "updated": time.strftime("%F %T")}, indent=1))


def backup(text, tag):
    BACKUPS.mkdir(parents=True, exist_ok=True)
    (BACKUPS / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}.tex").write_text(text)
    for old in sorted(BACKUPS.iterdir())[:-KEEP_BACKUPS]:
        old.unlink()


def write_local(text):
    fd, tmp = tempfile.mkstemp(dir=LOCAL.parent, prefix=".main.tex.")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, LOCAL.stat().st_mode & 0o777)
    os.replace(tmp, LOCAL)


def merge3(local, base, remote):
    """git merge-file; returns (text, clean)."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for name, t in (("main.tex", local), ("last-sync", base), ("overleaf", remote)):
            p = Path(d) / name
            p.write_text(t)
            paths.append(str(p))
        r = subprocess.run(["git", "merge-file", "-p", "-L", "main.tex", "-L", "last-sync", "-L", "overleaf",
                            *paths], capture_output=True, text=True)
        if r.returncode < 0 or r.returncode > 127:
            raise RuntimeError(f"git merge-file failed: {r.stderr}")
        return r.stdout, r.returncode == 0


# -------------------------------------------------------------------- sync --
def push(ol, text):
    """Upload, then re-read Overleaf so its exact bytes become the new remote baseline."""
    ol.upload(text)
    after = ol.fetch()
    # If someone typed on Overleaf in the instant between upload and fetch, keep the
    # uploaded text as baseline so their edit is pulled on the next cycle.
    return after if same(after, text) else text


def sync_once(ol, st):
    """One full comparison. Returns the new state (or st unchanged)."""
    if st.get("conflict"):
        if CONFLICT.exists():
            return st  # still waiting for the user
        log.info("conflict file removed: treating main.tex as the resolution")
        st["conflict"] = False

    remote = ol.fetch()
    local = LOCAL.read_text()

    l_changed = sha(local) != st["local_hash"]
    r_changed = sha(remote) != st["remote_hash"]
    if not l_changed and not r_changed:
        return st

    if l_changed and not r_changed:
        backup(remote, "overleaf-before-push")
        r_after = push(ol, local)
        log.info("pushed main.tex -> Overleaf %s (%d lines)", REMOTE_NAME, local.count("\n"))
        save_state(local, r_after, local)
    elif r_changed and not l_changed:
        backup(local, "local-before-pull")
        write_local(remote)
        log.info("pulled Overleaf %s -> main.tex (%d lines)", REMOTE_NAME, remote.count("\n"))
        save_state(remote, remote, remote)
    elif same(local, remote):
        log.info("both sides changed identically")
        save_state(local, remote, local)
    else:
        merged, clean = merge3(local, st["base"], remote)
        if clean:
            backup(local, "local-before-merge")
            backup(remote, "overleaf-before-merge")
            write_local(merged)
            r_after = push(ol, merged)
            log.info("both sides changed: clean 3-way merge written to main.tex and Overleaf")
            save_state(merged, r_after, merged)
        else:
            CONFLICT.write_text(merged)
            # baseline becomes the Overleaf version we conflicted with; once the user
            # deletes the conflict file, their main.tex is pushed (or re-merged if
            # Overleaf moved on again).
            save_state("\0unresolved", remote, remote, conflict=True)
            log.warning("CONFLICT: both sides edited the same lines. Sync paused. Merge the "
                        "<<<<<<< / >>>>>>> hunks from %s into main.tex, then delete %s",
                        CONFLICT.name, CONFLICT.name)
    return load_state()


def init(ol, direction):
    remote, local = ol.fetch(), LOCAL.read_text()
    if direction == "auto":
        if not same(local, remote):
            sys.exit("main.tex and Overleaf phase1.tex differ and there is no sync history.\n"
                     "Pick the side that wins once:  --init local  (push main.tex)  or  --init remote  (pull phase1.tex)")
        save_state(local, remote, local)
    elif direction == "local":
        backup(remote, "overleaf-before-init")
        save_state(local, push(ol, local), local)
    else:
        backup(local, "local-before-init")
        write_local(remote)
        save_state(remote, remote, remote)
    log.info("initialised sync state (%s)", direction)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poll", type=float, default=30, help="seconds between Overleaf checks (default 30)")
    ap.add_argument("--local-poll", type=float, default=2, help="seconds between local mtime checks")
    ap.add_argument("--debounce", type=float, default=3, help="wait until main.tex is unchanged this long")
    ap.add_argument("--init", choices=["auto", "local", "remote"],
                    help="(re)initialise: auto = only if identical; local/remote = that side wins once")
    ap.add_argument("--once", action="store_true", help="run a single sync and exit")
    args = ap.parse_args()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(STATE_DIR / "olsync.log")])
    lock = open(STATE_DIR / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another olsync is already running (lock {STATE_DIR / 'lock'})")

    ol = Overleaf()
    st = load_state()
    if args.init or st is None:
        init(ol, args.init or "auto")
        st = load_state()
        if args.once:
            return
    if args.once:
        sync_once(ol, st)
        return

    log.info("watching %s <-> overleaf:%s (poll %ss)", LOCAL, REMOTE_NAME, args.poll)
    last_remote, err_delay, last_err = 0.0, 0, None
    while True:
        try:
            now = time.time()
            local_dirty = sha(LOCAL.read_text()) != st["local_hash"] and not st.get("conflict")
            if local_dirty and now - LOCAL.stat().st_mtime < args.debounce:
                local_dirty = False  # still being written / saved repeatedly; wait
            if local_dirty or now - last_remote >= args.poll or (st.get("conflict") and not CONFLICT.exists()):
                last_remote = now
                st = sync_once(ol, st)
            err_delay, last_err = 0, None
        except (AuthError, httpx.HTTPError, RuntimeError, OSError, ValueError, zipfile.BadZipFile) as e:
            if str(e) != last_err:
                log.error("%s: %s", type(e).__name__, e)
                last_err = str(e)
            err_delay = min(max(err_delay * 2, 30), 600)
            time.sleep(err_delay)
            continue
        time.sleep(args.local_poll)


if __name__ == "__main__":
    main()
