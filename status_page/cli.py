"""Thin CLI entrypoint for building, validating, and inspecting status-page data.

User docs:
    Build static data bundle (`data/manifest.json` + `data/sections/*.json`):
        python3 -m status_page build --out-dir site/dist --history-dir /tmp/status-data
    Validate an emitted bundle before deploy:
        python3 -m status_page validate --out-dir site/dist
    List registered status-page sections:
        python3 -m status_page list-sections [--json]
    Import an external snapshot (e.g. from localhost `forecast-data-web`):
        python3 -m status_page import-external --section active_model \
            --url http://127.0.0.1:8080/api/snapshots/active_model \
            --history-dir /tmp/status-data

Maintainer docs:
    Top-level entrypoint of the `status_page` DAG. Accepts optional `clock`,
    `git_reader`, `http_fetcher`, `registry`, `stream`, and `err_stream`
    injections so CLI boundary tests run deterministically with fakes.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO

from forecast_common.clock import Clock, SystemClock, format_iso_utc
from forecast_common.files import atomic_write_text
from status_page.boundaries import (
    DEFAULT_AGENT_LOG_DIR,
    DEFAULT_RELEASE_JSON_PATH,
    GitReader,
    GitReadError,
    HttpFetcher,
    HttpFetchError,
    LiveOpsDataReader,
    OpsDataReader,
    SubprocessGitReader,
)
from status_page.builder import BuildConfig, BuildError, SiteBuilder
from status_page.codecs import canonical_json
from status_page.external_import import ExternalImportError, import_external_snapshot
from status_page.history_store import FileSystemHistoryStore, HistoryStoreError, sync_history_dir
from status_page.ops_harness import build_ops_harness_snapshot
from status_page.registry import CollectorRegistry, create_default_registry
from status_page.validator import ValidationError, validate_bundle


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m status_page",
        description="Build and validate static status-page JSON bundles.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_build_subparser(sub)
    _add_validate_subparser(sub)
    _add_list_subparser(sub)
    _add_merge_history_subparser(sub)
    _add_import_external_subparser(sub)
    _add_collect_ops_subparser(sub)
    return parser


def _add_build_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("build", help="Collect sections, update history, and emit JSON bundle.")
    p.add_argument("--repo-dir", type=Path, default=Path("."), help="Repository checkout directory.")
    p.add_argument("--out-dir", type=Path, required=True, help="Site output root directory.")
    p.add_argument("--history-dir", type=Path, required=True, help="History store directory.")
    p.add_argument("--trigger", default="manual", help="Build trigger label (push, schedule, manual).")
    p.add_argument("--app-version", default="dev", help="Published SPA bundle version identifier.")
    p.add_argument("--strict", action="store_true", help="Fail build if any collector raises.")
    p.add_argument("--no-write-history", action="store_true", help="Skip persisting history changes.")


def _add_validate_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("validate", help="Verify manifest.json and section SHA-256 hashes.")
    p.add_argument("--out-dir", type=Path, required=True, help="Site output root directory.")


def _add_list_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("list-sections", help="List registered status-page sections.")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON array.")


def _add_merge_history_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("merge-history", help="Merge snapshot and JSONL history directories atomically.")
    p.add_argument("--src", type=Path, required=True, help="Source history directory.")
    p.add_argument("--dst", type=Path, required=True, help="Destination history directory.")


def _add_import_external_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("import-external", help="Import a validated external snapshot into a history store.")
    p.add_argument("--section", required=True, help="Target section ID (e.g. active_model).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", default=None, help="Loopback HTTP URL serving a SectionSnapshot JSON.")
    src.add_argument("--file", dest="file_path", type=Path, default=None, help="Local SectionSnapshot JSON path.")
    p.add_argument("--history-dir", type=Path, required=True, help="History store directory.")
    p.add_argument("--timeout", type=float, default=10.0, help="HTTP request timeout in seconds.")


def _add_collect_ops_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("collect-ops-harness", help="Collect local/GitHub Ops & Harness snapshot into history store.")
    p.add_argument("--history-dir", type=Path, required=True, help="History store directory.")
    p.add_argument("--agent-log-dir", type=Path, default=DEFAULT_AGENT_LOG_DIR, help="Agent runs JSON log directory.")
    p.add_argument("--code-review-cache", type=Path, default=None, help="Optional code_review cache.json path.")
    p.add_argument("--release-json", type=Path, default=DEFAULT_RELEASE_JSON_PATH, help="Live deploy release.json path.")
    p.add_argument("--repo", default="wlindley/forecast", help="GitHub repository slug (owner/name).")
    p.add_argument("--out-file", type=Path, default=None, help="Optional snapshot JSON output file.")


def _run_build(
    args: argparse.Namespace,
    *,
    clock: Clock,
    git_reader: GitReader,
    registry: CollectorRegistry,
    out: TextIO,
) -> int:
    store = FileSystemHistoryStore(args.history_dir)
    builder = SiteBuilder(registry, store, clock, git_reader)
    config = BuildConfig(
        repo_dir=args.repo_dir,
        out_dir=args.out_dir,
        trigger=args.trigger,
        app_version=args.app_version,
        strict=args.strict,
        write_history=not args.no_write_history,
    )
    result = builder.build(config)
    count = len(result.snapshots)
    sha = result.manifest.git.short_sha
    out.write(
        f"Built {count} sections -> {result.manifest_path} "
        f"(sha={sha}, trigger={result.manifest.trigger})\n"
    )
    return 0


def _run_validate(args: argparse.Namespace, *, out: TextIO) -> int:
    manifest = validate_bundle(args.out_dir)
    out.write(
        f"Valid bundle: {len(manifest.sections)} sections "
        f"(sha={manifest.git.short_sha}, generatedAt={format_iso_utc(manifest.generated_at)})\n"
    )
    return 0


def _run_list_sections(
    args: argparse.Namespace, *, registry: CollectorRegistry, out: TextIO
) -> int:
    descriptors = registry.descriptors()
    if args.as_json:
        out.write(json.dumps([d.to_dict() for d in descriptors], indent=2) + "\n")
        return 0
    for desc in descriptors:
        out.write(f"{desc.section_id}\t{desc.category.value}\t{desc.mode}\t{desc.title}\n")
    return 0


def _run_merge_history(args: argparse.Namespace, *, out: TextIO) -> int:
    count = sync_history_dir(args.src, args.dst)
    out.write(f"Synced {count} file(s) from {args.src} -> {args.dst}\n")
    return 0


def _run_import_external(
    args: argparse.Namespace,
    *,
    clock: Clock,
    http_fetcher: HttpFetcher | None,
    out: TextIO,
) -> int:
    store = FileSystemHistoryStore(args.history_dir)
    res = import_external_snapshot(
        section_id=args.section,
        store=store,
        clock=clock,
        url=args.url,
        file_path=args.file_path,
        fetcher=http_fetcher,
        timeout_seconds=args.timeout,
    )
    out.write(
        f"Imported {res.section_id} (status={res.status.value}, "
        f"history={res.history_added} added, {res.history_skipped} skipped) -> {args.history_dir}\n"
    )
    return 0


def _run_collect_ops_harness(
    args: argparse.Namespace,
    *,
    clock: Clock,
    ops_reader: OpsDataReader | None,
    out: TextIO,
) -> int:
    cr_cache = args.code_review_cache or (args.history_dir / "snapshots" / "code_review" / "cache.json")
    reader = ops_reader or LiveOpsDataReader(
        agent_log_dir=args.agent_log_dir,
        code_review_cache_path=cr_cache,
        release_json_path=args.release_json,
        repository=args.repo,
    )
    snap = build_ops_harness_snapshot(reader, clock, repository=args.repo)
    store = FileSystemHistoryStore(args.history_dir)
    store.save_latest(replace(snap, history=()))
    added = sum(1 for pt in snap.history if store.append_history(snap.section_id, pt))
    store.write_meta(clock.now_utc())
    if args.out_file is not None:
        atomic_write_text(args.out_file, canonical_json(snap.to_dict()) + "\n")
    out.write(
        f"Collected {snap.section_id} (status={snap.status.value}, "
        f"history={added} added) -> {args.history_dir}\n"
    )
    return 0


def _dispatch(
    args: argparse.Namespace,
    *,
    clock: Clock | None,
    git_reader: GitReader | None,
    http_fetcher: HttpFetcher | None,
    ops_reader: OpsDataReader | None,
    registry: CollectorRegistry,
    out: TextIO,
) -> int:
    if args.command == "build":
        return _run_build(
            args,
            clock=clock or SystemClock(),
            git_reader=git_reader or SubprocessGitReader(),
            registry=registry,
            out=out,
        )
    if args.command == "validate":
        return _run_validate(args, out=out)
    if args.command == "merge-history":
        return _run_merge_history(args, out=out)
    if args.command == "import-external":
        return _run_import_external(args, clock=clock or SystemClock(), http_fetcher=http_fetcher, out=out)
    if args.command == "collect-ops-harness":
        return _run_collect_ops_harness(args, clock=clock or SystemClock(), ops_reader=ops_reader, out=out)
    return _run_list_sections(args, registry=registry, out=out)


def main(
    argv: Sequence[str] | None = None,
    *,
    clock: Clock | None = None,
    git_reader: GitReader | None = None,
    http_fetcher: HttpFetcher | None = None,
    ops_reader: OpsDataReader | None = None,
    registry: CollectorRegistry | None = None,
    stream: TextIO | None = None,
    err_stream: TextIO | None = None,
) -> int:
    """Execute the `status_page` CLI and return a POSIX exit code."""
    args = _build_parser().parse_args(argv)
    out, err = stream or sys.stdout, err_stream or sys.stderr
    active_registry = registry if registry is not None else create_default_registry()
    try:
        return _dispatch(
            args, clock=clock, git_reader=git_reader, http_fetcher=http_fetcher,
            ops_reader=ops_reader, registry=active_registry, out=out,
        )
    except ValidationError as exc:
        for item in exc.errors:
            err.write(f"Validation error: {item}\n")
        return 1
    except (BuildError, ExternalImportError, GitReadError, HistoryStoreError, HttpFetchError, ValueError) as exc:
        err.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
