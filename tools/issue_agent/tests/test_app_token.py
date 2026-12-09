import base64
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
from pathlib import Path

from issue_agent.app_token import (
    AppConfig, TokenCache, build_jwt, installation_token, openssl_sign,
)


def b64url_json(segment: str) -> dict:
    padded = segment + "=" * (-len(segment) % 4)
    return json.loads(base64.urlsafe_b64decode(padded))


class AppConfigTest(unittest.TestCase):
    def test_parses_valid_config(self):
        cfg = AppConfig.parse('{"app_id": 123, "installation_id": 456}', Path("/k.pem"))
        self.assertEqual((cfg.app_id, cfg.installation_id, cfg.key_path), (123, 456, Path("/k.pem")))

    def test_rejects_missing_or_non_int_ids(self):
        for bad in ('{}', '{"app_id": "123", "installation_id": 456}', '{"app_id": 0, "installation_id": 1}'):
            with self.assertRaises(ValueError):
                AppConfig.parse(bad, Path("/k.pem"))

    def test_committed_app_json_is_valid(self):
        path = Path(__file__).resolve().parents[1] / "app.json"
        cfg = AppConfig.parse(path.read_text())
        self.assertGreater(cfg.app_id, 0)
        self.assertGreater(cfg.installation_id, 0)


class BuildJwtTest(unittest.TestCase):
    def test_claims_and_signature_encoding(self):
        seen = []

        def fake_sign(data: bytes, key_path: Path) -> bytes:
            seen.append((data, key_path))
            return b"\x01\x02\x03"

        token = build_jwt(12345, Path("/key.pem"), now=1_700_000_000, sign=fake_sign)
        h_seg, p_seg, s_seg = token.split(".")
        self.assertEqual(b64url_json(h_seg), {"alg": "RS256", "typ": "JWT"})
        claims = b64url_json(p_seg)
        self.assertEqual(claims["iss"], "12345")
        self.assertEqual(claims["iat"], 1_700_000_000 - 60)
        self.assertLessEqual(claims["exp"] - 1_700_000_000, 600)
        self.assertGreater(claims["exp"], 1_700_000_000)
        self.assertNotIn("=", token)
        self.assertEqual(seen, [(f"{h_seg}.{p_seg}".encode(), Path("/key.pem"))])
        self.assertEqual(s_seg, "AQID")


class OpenSslSignTest(unittest.TestCase):
    def test_missing_key_file_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "nope.pem"
            with self.assertRaisesRegex(FileNotFoundError, "nope.pem"):
                openssl_sign(b"payload", missing)


class InstallationTokenTest(unittest.TestCase):
    def test_exchanges_jwt_for_token(self):
        seen = []

        def fake_post(url: str, headers: Mapping[str, str]) -> str:
            seen.append((url, headers))
            return json.dumps({"token": "ghs_abc123"})

        cfg = AppConfig(12, 99, Path("/k.pem"))
        tok = installation_token(cfg, now=1_700_000_000, sign=lambda d, p: b"sig", post=fake_post)
        self.assertEqual(tok, "ghs_abc123")
        url, headers = seen[0]
        self.assertEqual(url, "https://api.github.com/app/installations/99/access_tokens")
        self.assertTrue(headers["Authorization"].startswith("Bearer "))

    def test_missing_token_in_response_raises(self):
        cfg = AppConfig(12, 99, Path("/k.pem"))
        with self.assertRaisesRegex(RuntimeError, "token"):
            installation_token(cfg, now=1_700_000_000, sign=lambda d, p: b"sig", post=lambda u, h: "{}")


class TokenCacheTest(unittest.TestCase):
    def test_reuses_before_ttl_and_refreshes_after_ttl(self):
        now = [100.0]
        minted = []

        def fake_mint(cfg: AppConfig) -> str:
            minted.append(cfg.installation_id)
            return f"tok-{len(minted)}"

        cache = TokenCache(AppConfig(1, 9, Path("/k.pem")), ttl_s=1800,
                           mint=fake_mint, mono=lambda: now[0])
        self.assertEqual(cache.token(), "tok-1")
        now[0] = 1899.9
        self.assertEqual(cache.token(), "tok-1")
        now[0] = 1900.0
        self.assertEqual(cache.token(), "tok-2")
        self.assertEqual(minted, [9, 9])

    def test_concurrent_calls_serialize_and_mint_once(self):
        entered = threading.Event()
        release = threading.Event()
        mint_count = 0

        def slow_mint(_cfg: AppConfig) -> str:
            nonlocal mint_count
            mint_count += 1
            entered.set()
            release.wait(timeout=2.0)
            return f"tok-{mint_count}"

        cache = TokenCache(AppConfig(1, 9, Path("/k.pem")), ttl_s=60,
                           mint=slow_mint, mono=lambda: 10.0)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(cache.token) for _ in range(4)]
            self.assertTrue(entered.wait(timeout=2.0))
            release.set()
            results = [f.result(timeout=2.0) for f in futs]
        self.assertEqual(results, ["tok-1"] * 4)
        self.assertEqual(mint_count, 1)

    def test_rejects_non_positive_or_bool_ttl(self):
        cfg = AppConfig(1, 9, Path("/k.pem"))
        for bad in (0, -5, True, False):
            with self.assertRaises(ValueError):
                TokenCache(cfg, ttl_s=bad)


if __name__ == "__main__":
    unittest.main()
