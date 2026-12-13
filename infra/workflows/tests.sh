#!/usr/bin/env bash
# Workflow entrypoint for `.github/workflows/tests.yml`.
#
# User docs:
#   Installs Python dependencies from `requirements.txt` and runs the
#   auto-discovering repository test runner (`tools/run_tests.py`).
#
# Maintainer docs:
#   Invoked on GitHub-hosted `ubuntu-latest` for every PR and push to `main`.
set -euo pipefail

main() {
  pip install -r requirements.txt
  python3 tools/run_tests.py
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
