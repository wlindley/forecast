from __future__ import annotations

from pathlib import Path

from quality.analyzers import (
    analyze_dag,
    analyze_functions_and_depth,
    analyze_test_hygiene,
)
from quality.contract import load_allowlist, load_layer_contract
from quality.discovery import discover_repo
from quality.ratchet import evaluate_ratchet
from quality.schema import DEFAULT_MAX_FUNCTION_SLOC, QualityReport


def default_contract_paths(repo_root: Path) -> tuple[Path, Path]:
    contract_dir = repo_root.resolve() / "quality" / "contract"
    return contract_dir / "layers.json", contract_dir / "allowlist.json"


def run_quality_analysis(
    repo_root: Path,
    *,
    layers_path: Path | None = None,
    allowlist_path: Path | None = None,
    max_function_sloc: int = DEFAULT_MAX_FUNCTION_SLOC,
) -> QualityReport:
    default_layers, default_allowlist = default_contract_paths(repo_root)
    contract = load_layer_contract(layers_path or default_layers)
    allowlist = load_allowlist(allowlist_path or default_allowlist)
    repo = discover_repo(repo_root, contract)
    dag = analyze_dag(repo, contract)
    fn_depth = analyze_functions_and_depth(repo, max_sloc=max_function_sloc)
    tests = analyze_test_hygiene(repo)
    all_violations = (*dag.violations, *fn_depth.violations, *tests.violations)
    ratchet = evaluate_ratchet(all_violations, allowlist)
    return QualityReport(dag=dag, fn_depth=fn_depth, tests=tests, ratchet=ratchet)
