#!/usr/bin/env bash
# Pull the converted MDX and conversion progress from the conversion server,
# then refresh the Qur'an verse references. Run from anywhere; commit the result
# (mdx/, web/data/) to publish it.
set -euo pipefail
cd "$(dirname "$0")/../.."

HOST="${ALIFTA_HOST:-ammar@13.140.58.218}"
KEY="${ALIFTA_KEY:-$HOME/.ssh/outofstalk_ed25519}"
DEST="${ALIFTA_DEST:-alifta}"
SSH="ssh -i $KEY -o BatchMode=yes"

rsync -az --delete -e "$SSH" "$HOST:$DEST/mdx/" ./mdx/

# Per-volume progress from the harness state DB: a volume is complete only when
# every PDF page has a saved result (title and blank pages included).
# Opened read-only, not through State(): the run may be live, and on 2026-12-10 the
# workers' WAL file vanished right after a read-write State() from this script
# (their next ~15 pages were lost). A read-only connection never checkpoints or
# deletes the WAL.
$SSH "$HOST" "cd $DEST && .venv/bin/python -" > web/data/progress.json <<'PY'
import json, sqlite3
db = sqlite3.connect("file:work/state.sqlite?mode=ro", uri=True)
out = {}
for vol, total, status in db.execute("SELECT vol, total_pages, status FROM volumes ORDER BY vol"):
    done = db.execute("SELECT COUNT(*) FROM pages WHERE vol=? AND status IN ('ok','warn','failed')", (vol,)).fetchone()[0]
    out[vol] = {"done": done, "total": total, "state": status}
print(json.dumps(out))
PY

.venv/bin/python -m alifta_mdx quran-refs --site-out web/data/quran-refs.json
echo "synced: $(find mdx -name '*.mdx' | wc -l | tr -d ' ') MDX files"
