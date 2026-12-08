#!/usr/bin/env bash
# Convert all 30 volumes (10 in parallel), then audit a random sample.
# Re-running resumes: pages that already passed are skipped.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
.venv/bin/python -m alifta_mdx run pdfs/*.pdf --parallel "${PARALLEL:-10}" 2>&1 | tee -a logs/run.log
.venv/bin/python -m alifta_mdx verify --sample "${SAMPLE:-60}" 2>&1 | tee -a logs/verify.log
