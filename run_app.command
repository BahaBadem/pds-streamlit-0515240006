#!/bin/zsh
set -e

project_dir="${0:A:h}"
cd "$project_dir"

if [[ -x "$project_dir/.venv/bin/python" ]]; then
    project_python="$project_dir/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    project_python="$(command -v python3)"
else
    print -r -- "Python 3.13 is required. Follow the setup instructions in README.md."
    exit 1
fi

exec "$project_python" -m streamlit run "$project_dir/app.py" "$@"
