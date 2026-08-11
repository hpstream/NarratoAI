#!/bin/zsh
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
exec uv run streamlit run webui.py --server.maxUploadSize=2048 --browser.gatherUsageStats=false
