#!/usr/bin/env python3
"""Version-pinned, SHA-256-verified user-space Node 22 LTS toolchain helper.

User docs:
    Print the resolved Node `bin` directory (preferring system Node >= 20, or
    caching official Node 22 LTS under `~/.cache/forecast-node/` with zero sudo):
        python3 site/scripts/node_toolchain.py --print-bin
    Run any command with Node/npm prepended on PATH:
        python3 site/scripts/node_toolchain.py -- npm --prefix site test

Maintainer docs:
    Stdlib-only leaf utility with injectable `which`, `run_cmd`, and `download`
    boundaries for deterministic offline unit tests. Archives are verified
    against pinned official `SHASUMS256.txt` digests before extraction and
    installed atomically via temp-dir + rename.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

DEFAULT_NODE_VERSION = "22.23.5"
MIN_NODE_MAJOR = 20
_VERSION_RE = re.compile(r"^v?(\d+)\.\d+\.\d+")


class NodeToolchainError(RuntimeError):
    """Raised when Node cannot be detected, verified, or extracted."""


@dataclass(frozen=True)
class PlatformSpec:
    """Normalized OS and CPU architecture matching nodejs.org dist naming."""

    os_name: str
    arch: str

    @property
    def slug(self) -> str:
        return f"{self.os_name}-{self.arch}"


DEFAULT_SHA256_MAP: Mapping[PlatformSpec, str] = MappingProxyType({
    PlatformSpec("linux", "x64"): "cdeb8670a0c81f51b4dc4ac61919f9b1ad917b304bf8221eb939570663d240f8",
    PlatformSpec("linux", "arm64"): "2babb9eb5264860d540849f4b064a6fbdebcdc323657d9d382ce23d313fd5e09",
    PlatformSpec("darwin", "x64"): "d68bf234a07781141dfca61ae4461c24560f70bd53223d76a41529eb02e8554e",
    PlatformSpec("darwin", "arm64"): "d0c68c321161bb2c6483efea9a343010dea8e5e7f60d73c6a7eba140016d662f",
})


@dataclass(frozen=True)
class NodeToolchain:
    """Immutable resolved Node/npm binary paths and subprocess environment."""

    node_bin: Path
    npm_bin: Path
    env: Mapping[str, str]

    @property
    def bin_dir(self) -> Path:
        return self.node_bin.parent


def parse_node_major(version_output: str) -> int | None:
    """Extract the major version number from `node -v` stdout."""
    match = _VERSION_RE.match(version_output.strip())
    return int(match.group(1)) if match else None


def detect_platform() -> PlatformSpec:
    """Normalize current host OS/architecture to nodejs.org distribution keys."""
    arch_map = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
    return PlatformSpec(platform.system().lower(), arch_map.get(platform.machine().lower(), platform.machine().lower()))


def _with_prepended_path(bin_dir: Path, base_env: Mapping[str, str]) -> Mapping[str, str]:
    merged = dict(base_env)
    existing = merged.get("PATH", "")
    merged["PATH"] = f"{bin_dir}{os.pathsep}{existing}" if existing else str(bin_dir)
    return MappingProxyType(merged)


def detect_system_node(
    *, min_major: int = MIN_NODE_MAJOR, which: Callable[[str], str | None] = shutil.which,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    base_env: Mapping[str, str] | None = None,
) -> NodeToolchain | None:
    """Return system `node`/`npm` if present on PATH and >= `min_major`."""
    node_path, npm_path = which("node"), which("npm")
    if not node_path or not npm_path:
        return None
    proc = run_cmd([node_path, "-v"], capture_output=True, text=True, check=False)
    major = parse_node_major(proc.stdout or "") if proc.returncode == 0 else None
    if major is None or major < min_major:
        return None
    env = _with_prepended_path(Path(node_path).parent, os.environ if base_env is None else base_env)
    return NodeToolchain(Path(node_path), Path(npm_path), env)


def _download_file(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_verified_archive(archive_path: Path, expected_sha256: str, target_dir: Path, root_name: str) -> None:
    actual = _sha256_file(archive_path)
    if actual != expected_sha256:
        raise NodeToolchainError(f"SHA-256 mismatch for {archive_path.name}: got {actual}, expected {expected_sha256}")
    stage_dir = Path(tempfile.mkdtemp(prefix=".node-extract-", dir=target_dir.parent))
    try:
        with tarfile.open(archive_path, mode="r:xz") as tf:
            tf.extractall(stage_dir, filter="data")
        extracted = stage_dir / root_name
        if not (extracted / "bin" / "node").is_file():
            raise NodeToolchainError(f"Archive missing expected {root_name}/bin/node")
        if target_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
            return
        os.replace(extracted, target_dir)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _install_if_missing(
    target_dir: Path, root_name: str, version: str, expected_sha: str,
    download: Callable[[str, Path], None],
) -> None:
    if (target_dir / "bin" / "node").is_file() and (target_dir / "bin" / "npm").is_file():
        return
    url = f"https://nodejs.org/dist/v{version}/{root_name}.tar.xz"
    with tempfile.NamedTemporaryFile(prefix=".node-dl-", suffix=".tar.xz", dir=target_dir.parent, delete=False) as tmp:
        archive_path = Path(tmp.name)
    try:
        download(url, archive_path)
        _extract_verified_archive(archive_path, expected_sha, target_dir, root_name)
    finally:
        archive_path.unlink(missing_ok=True)


def ensure_node_toolchain(
    *,
    version: str = DEFAULT_NODE_VERSION,
    cache_dir: Path | None = None,
    platform_spec: PlatformSpec | None = None,
    sha256_map: Mapping[PlatformSpec, str] = DEFAULT_SHA256_MAP,
    which: Callable[[str], str | None] = shutil.which,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    download: Callable[[str, Path], None] = _download_file,
    base_env: Mapping[str, str] | None = None,
) -> NodeToolchain:
    """Resolve system Node >= 20, or download and verify cached Node 22 LTS."""
    env_source = os.environ if base_env is None else base_env
    if (system := detect_system_node(which=which, run_cmd=run_cmd, base_env=env_source)) is not None:
        return system
    spec = platform_spec or detect_platform()
    if (expected_sha := sha256_map.get(spec)) is None:
        raise NodeToolchainError(f"Unsupported platform for Node {version}: {spec.slug}")
    root_cache = cache_dir or (Path.home() / ".cache" / "forecast-node")
    root_cache.mkdir(parents=True, exist_ok=True)
    root_name = f"node-v{version}-{spec.slug}"
    target_dir = root_cache / root_name
    _install_if_missing(target_dir, root_name, version, expected_sha, download)
    bin_dir = target_dir / "bin"
    return NodeToolchain(bin_dir / "node", bin_dir / "npm", _with_prepended_path(bin_dir, env_source))


def main(argv: list[str] | None = None) -> int:
    """Thin CLI entrypoint: `--print-bin` or `-- <cmd...>`."""
    args = sys.argv[1:] if argv is None else argv
    tc = ensure_node_toolchain()
    if args == ["--print-bin"] or not args:
        print(tc.bin_dir)
        return 0
    cmd = args[1:] if args[0] == "--" else args
    return subprocess.run(cmd, env=dict(tc.env), check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
