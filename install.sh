#!/usr/bin/env bash
# Clone, install, start Oracle and create the schema. Safe to run again.
#   curl -fsSL https://raw.githubusercontent.com/jasperan/OraclePageIndex/main/install.sh | bash
set -euo pipefail

dir=${PROJECT_DIR:-OraclePageIndex}

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
need() { command -v "$1" >/dev/null || { echo "Missing: $1. Install it from $2 and run this again." >&2; exit 1; }; }

need git    https://git-scm.com
need docker https://docs.docker.com/get-docker/
need uv     https://docs.astral.sh/uv/

if [ -f pyproject.toml ] && grep -q '^name = "oracle-pageindex"' pyproject.toml; then
    dir=.
elif [ ! -d "$dir" ]; then
    say "Cloning into $dir"
    git clone --depth 1 https://github.com/jasperan/OraclePageIndex.git "$dir"
fi
cd "$dir"

say "Installing the Python package"
uv sync --no-dev

say "Starting Oracle AI Database Free (the first start downloads about 1 GB and takes a minute)"
docker compose up -d --wait
uv run --no-dev oracle-pageindex init

say "Checking everything"
if uv run --no-dev oracle-pageindex doctor; then
    say "Ready. Index the sample filing with:"
else
    say "Fix the lines marked FIX, then index the sample filing with:"
fi
echo "  cd $(pwd) && uv run oracle-pageindex index demo/apple-10k-2024.pdf"
