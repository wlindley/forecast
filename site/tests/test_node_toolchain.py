"""Boundary tests for `site/scripts/node_toolchain.py`.

User docs:
    Run with `python3 -m unittest discover -v -s site/tests` or
    `python3 tools/run_tests.py site/tests`.

Maintainer docs:
    Uses hand-written fakes for `which`, `run_cmd`, and archive downloads plus
    real temporary `.tar.xz` archives so zero network calls happen during tests.
"""
from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from node_toolchain import (  # noqa: E402
    DEFAULT_NODE_VERSION,
    NodeToolchainError,
    PlatformSpec,
    detect_system_node,
    ensure_node_toolchain,
    parse_node_major,
)


def _make_fake_node_tarball(root_name: str, version_stdout: str = "v22.23.5") -> tuple[bytes, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tf:
        for name, script in (
            ("node", f"#!/bin/sh\necho {version_stdout}\n"),
            ("npm", "#!/bin/sh\necho 10.9.0\n"),
        ):
            payload = script.encode("utf-8")
            info = tarfile.TarInfo(name=f"{root_name}/bin/{name}")
            info.size = len(payload)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(payload))
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


class _FakeEnv:
    def __init__(self, bins: dict[str, str], versions: dict[str, tuple[int, str]]) -> None:
        self._bins = bins
        self._versions = versions

    def which(self, name: str) -> str | None:
        return self._bins.get(name)

    def run_cmd(self, cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        rc, out = self._versions.get(cmd[0], (1, ""))
        return subprocess.CompletedProcess(cmd, rc, stdout=out, stderr="")


class NodeToolchainTest(unittest.TestCase):
    def test_parse_node_major_accepts_semver_and_rejects_garbage(self) -> None:
        self.assertEqual(parse_node_major("v22.23.5\n"), 22)
        self.assertEqual(parse_node_major("20.11.0"), 20)
        self.assertIsNone(parse_node_major("not-a-version"))

    def test_detect_system_node_accepts_v20_plus_and_rejects_old(self) -> None:
        modern = _FakeEnv({"node": "/usr/bin/node", "npm": "/usr/bin/npm"}, {"/usr/bin/node": (0, "v22.1.0\n")})
        found = detect_system_node(which=modern.which, run_cmd=modern.run_cmd, base_env={"PATH": "/usr/bin"})
        self.assertIsNotNone(found)
        assert found is not None
        self.assertEqual(found.node_bin, Path("/usr/bin/node"))

        old = _FakeEnv({"node": "/usr/bin/node", "npm": "/usr/bin/npm"}, {"/usr/bin/node": (0, "v18.19.0\n")})
        self.assertIsNone(detect_system_node(which=old.which, run_cmd=old.run_cmd))

    def test_ensure_skips_download_when_system_node_is_sufficient(self) -> None:
        modern = _FakeEnv({"node": "/usr/bin/node", "npm": "/usr/bin/npm"}, {"/usr/bin/node": (0, "v22.5.0\n")})
        downloads: list[str] = []

        def fake_download(url: str, dest: Path) -> None:
            downloads.append(url)
            dest.write_bytes(b"")

        with tempfile.TemporaryDirectory() as tmp:
            tc = ensure_node_toolchain(
                cache_dir=Path(tmp), which=modern.which, run_cmd=modern.run_cmd, download=fake_download
            )
        self.assertEqual(downloads, [])
        self.assertEqual(tc.npm_bin, Path("/usr/bin/npm"))

    def test_ensure_downloads_verifies_sha256_extracts_and_caches(self) -> None:
        root_name = f"node-v{DEFAULT_NODE_VERSION}-linux-x64"
        tar_bytes, sha256 = _make_fake_node_tarball(root_name)
        downloads: list[str] = []

        def fake_download(url: str, dest: Path) -> None:
            downloads.append(url)
            dest.write_bytes(tar_bytes)

        absent = _FakeEnv({}, {})
        spec = PlatformSpec(os_name="linux", arch="x64")
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            tc1 = ensure_node_toolchain(
                cache_dir=cache,
                platform_spec=spec,
                sha256_map={spec: sha256},
                which=absent.which,
                run_cmd=absent.run_cmd,
                download=fake_download,
            )
            self.assertEqual(len(downloads), 1)
            self.assertTrue(tc1.node_bin.is_file())
            self.assertTrue(tc1.npm_bin.is_file())
            self.assertTrue(tc1.env["PATH"].startswith(str(tc1.bin_dir)))

            # Second call reuses cache with zero downloads.
            tc2 = ensure_node_toolchain(
                cache_dir=cache,
                platform_spec=spec,
                sha256_map={spec: sha256},
                which=absent.which,
                run_cmd=absent.run_cmd,
                download=fake_download,
            )
            self.assertEqual(len(downloads), 1)
            self.assertEqual(tc2.node_bin, tc1.node_bin)

    def test_ensure_rejects_sha256_mismatch_and_unsupported_platform(self) -> None:
        absent = _FakeEnv({}, {})
        spec = PlatformSpec(os_name="linux", arch="x64")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NodeToolchainError):
                ensure_node_toolchain(
                    cache_dir=Path(tmp),
                    platform_spec=spec,
                    sha256_map={spec: "0" * 64},
                    which=absent.which,
                    run_cmd=absent.run_cmd,
                    download=lambda _url, dest: dest.write_bytes(b"corrupted"),
                )
            with self.assertRaises(NodeToolchainError):
                ensure_node_toolchain(
                    cache_dir=Path(tmp),
                    platform_spec=PlatformSpec(os_name="plan9", arch="mips"),
                    which=absent.which,
                    run_cmd=absent.run_cmd,
                )


if __name__ == "__main__":
    unittest.main()
