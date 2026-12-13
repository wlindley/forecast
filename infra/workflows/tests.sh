#!/usr/bin/env bash
set -euo pipefail

main() {
  pip install -r requirements.txt
  python3 tools/run_tests.py
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
