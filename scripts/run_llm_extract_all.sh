#!/usr/bin/env bash
set -euo pipefail

cd /home/syyyy/桌面/codex_text
source env.sh

export PYTHONPATH=.
export EXTRACT_FLUSH_EVERY=20
unset EXTRACT_MAX_TODO
unset EXTRACT_PAPER_REGEX

.venv/bin/python scripts/01_phase1_data/05_extract_chunk_candidates_llm.py
