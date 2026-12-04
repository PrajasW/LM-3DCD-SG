#!/usr/bin/env bash
# Run the report/main.tex <-> Overleaf phase1.tex sync in a tmux session.
#   scripts/overleaf_sync.sh start [--init local|remote] [--poll 30]
#   scripts/overleaf_sync.sh stop | status | log | attach
# Cookie: put the overleaf_session2 cookie value in ~/.config/overleaf/cookie (chmod 600).
set -euo pipefail
SESSION=olsync
PY="${OLSYNC_PY:-$HOME/miniconda3/bin/python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
LOG="${OLSYNC_DIR:-$HOME/.local/state/olsync}/olsync.log"

cmd="${1:-status}"; shift || true
case "$cmd" in
  start)
    if tmux has-session -t "$SESSION" 2>/dev/null; then echo "already running (tmux $SESSION)"; exit 0; fi
    # one-off init/sanity run in the foreground so a bad cookie or a diverged file shows up now
    "$PY" "$HERE/overleaf_sync.py" --once "$@"
    args=(); for a in "$@"; do [[ "$a" == --init || "$a" == local || "$a" == remote || "$a" == auto ]] || args+=("$a"); done
    tmux new-session -d -s "$SESSION" "$PY $HERE/overleaf_sync.py ${args[*]:-}"
    echo "started on $(hostname) in tmux session '$SESSION'; log: $LOG" ;;
  stop)   tmux kill-session -t "$SESSION" && echo stopped ;;
  status) if tmux has-session -t "$SESSION" 2>/dev/null; then echo "running on $(hostname)"; else echo "not running on $(hostname)"; fi
          [ -f "$LOG" ] && tail -n 5 "$LOG" || true ;;
  log)    tail -n 50 -f "$LOG" ;;
  attach) tmux attach -t "$SESSION" ;;
  *) echo "usage: $0 start|stop|status|log|attach"; exit 1 ;;
esac
