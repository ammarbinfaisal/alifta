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
$SSH "$HOST" "cd $DEST && .venv/bin/python -" > web/data/progress.json <<'PY'
import json
from alifta_mdx.state import State
st = State()
out = {}
for v in st.db.execute("SELECT vol, total_pages, status FROM volumes ORDER BY vol"):
    done = st.db.execute("SELECT COUNT(*) FROM pages WHERE vol=? AND status IN ('ok','warn','failed')", (v["vol"],)).fetchone()[0]
    out[v["vol"]] = {"done": done, "total": v["total_pages"], "state": v["status"]}
print(json.dumps(out))
PY

.venv/bin/python -m alifta_mdx quran-refs --site-out web/data/quran-refs.json
echo "synced: $(find mdx -name '*.mdx' | wc -l | tr -d ' ') MDX files"
