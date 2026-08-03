#!/bin/bash
# ============================================================================
# BrowseComp evaluation entrypoint for OpenResearcher-style browser agents.
#
# This keeps the official BrowseComp data/decryption/judge flow from
# eval_browsecomp.py, and runs a lightweight search/open/find loop that matches
# the OpenResearcher browser-agent shape without requiring its full vLLM stack.
#
# Required:
#   OPENAI_BASE_URL=http://host:port/v1
#   OPENAI_API_KEY=...
#   BROWSECOMP_MODEL=gpt-4.1
#
# Optional:
#   BROWSECOMP_SCORER_MODEL=gpt-4.1
#   BROWSECOMP_LIMIT=10
#   OUTPUT_DIR=eval_results/browsecomp_openresearcher_smoke
# ============================================================================
set -euo pipefail

SHAREDATA="${SHAREDATA:-/path/to/workspace}"
WORKSPACE="${WORKSPACE:-$SHAREDATA/workspace/KTAscendRL}"
CONDA_BASE="${CONDA_BASE:-$SHAREDATA/miniforge3}"
CONDA_ENV="${CONDA_ENV:-$CONDA_BASE/envs/verl-rl-train}"
PYTHON="${PYTHON:-$CONDA_ENV/bin/python}"

export BROWSECOMP_PROVIDER="${BROWSECOMP_PROVIDER:-openai-compatible-agent}"
export BROWSECOMP_SCORER_PROVIDER="${BROWSECOMP_SCORER_PROVIDER:-openai-compatible}"
export BROWSECOMP_WITH_BROWSING="${BROWSECOMP_WITH_BROWSING:-1}"
export BROWSECOMP_AGENT_MAX_TURNS="${BROWSECOMP_AGENT_MAX_TURNS:-12}"
export BROWSECOMP_AGENT_SEARCH_RESULTS="${BROWSECOMP_AGENT_SEARCH_RESULTS:-8}"
export BROWSECOMP_AGENT_PAGE_CHARS="${BROWSECOMP_AGENT_PAGE_CHARS:-16000}"
export BROWSECOMP_TEMPERATURE="${BROWSECOMP_TEMPERATURE:-0.0}"
export BROWSECOMP_MAX_OUTPUT_TOKENS="${BROWSECOMP_MAX_OUTPUT_TOKENS:-4096}"
export BROWSECOMP_LIMIT="${BROWSECOMP_LIMIT:-10}"
export BROWSECOMP_RESUME="${BROWSECOMP_RESUME:-1}"

exec "$WORKSPACE/scripts/eval_browsecomp.sh"
