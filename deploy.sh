#!/usr/bin/env bash
# Copy the harness + PDFs to the conversion server and set it up.
# Usage: ./deploy.sh            (sync + install)
#        ./deploy.sh start      (also start/resume the full run in tmux)
#
# One-time on the server (needs sudo, so run it yourself):
#   sudo apt-get install -y tesseract-ocr tesseract-ocr-ara
set -euo pipefail
cd "$(dirname "$0")"

HOST="${ALIFTA_HOST:-ammar@13.140.58.218}"
KEY="${ALIFTA_KEY:-$HOME/.ssh/outofstalk_ed25519}"
DEST="${ALIFTA_DEST:-alifta}"
SSH="ssh -i $KEY -o BatchMode=yes"

rsync -az --partial --stats -e "$SSH" \
  --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' --exclude 'node_modules/' \
  --exclude 'work/' --exclude 'trial*/' --exclude 'smoke/' --exclude 'mdx/' --exclude 'reports/' --exclude 'logs/' \
  ./ "$HOST:$DEST/"

$SSH "$HOST" bash -s <<EOF
set -euo pipefail
cd "$DEST"
command -v tesseract >/dev/null || { echo "MISSING: run  sudo apt-get install -y tesseract-ocr tesseract-ocr-ara  on the server"; exit 1; }
tesseract --list-langs 2>/dev/null | grep -qx ara || { echo "MISSING: tesseract-ocr-ara"; exit 1; }
[ -d .venv ] || uv venv -q -p 3.12 .venv
uv pip install -q -p .venv -r requirements.txt
(cd tools/mdx-check && npm ci --silent)
.venv/bin/python -c "import alifta_mdx.cli" && echo "server ready: ~/$DEST"
EOF

if [ "${1:-}" = "start" ]; then
  $SSH "$HOST" "cd $DEST && mkdir -p logs && tmux has-session -t alifta 2>/dev/null && echo 'already running: tmux attach -t alifta' || \
    tmux new-session -d -s alifta '.venv/bin/python -u -m alifta_mdx run pdfs/*.pdf --parallel ${PARALLEL:-4} 2>&1 | tee -a logs/run.log' && \
    echo 'started in tmux session alifta (attach: tmux attach -t alifta; Ctrl+C there pauses)'"
fi
