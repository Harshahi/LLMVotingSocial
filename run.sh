#!/usr/bin/env bash
# One-command setup and launch: installs uv if needed, creates the virtual environment with all
# dependencies (uv sync), and opens the interactive app in your browser.
set -e
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (Python package manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv sync
uv run streamlit run app.py --server.port "${PORT:-8501}"
