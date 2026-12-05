"""Boundary tests for github_dispatch.py (JWT, token exchange, workflow_dispatch)."""
from __future__ import annotations

import base64
import json
import unittest

from github_dispatch import DispatchConfig, DispatchError, GitHubDispatcher, build_jwt

PEM = "-----BEGIN PRIVATE KEY-----\nfake\n-----END PRIVATE KEY-----\n"
CONFIG = DispatchConfig(6053044, 188885366, "wlindley/forecast", "issue-agent.yml", "main", PEM)


def b64url_decode(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


class FakePost:
    def __init__(self, responses: list[tuple[int, str]]):
        self._responses = list(responses)
        self.calls: list[tuple[str, dict[str, str], bytes]] = []

    def __call__(self, url: str, headers: dict[str, str], body: bytes) -> tuple[int, str]:
        self.calls.append((url, dict(headers), body))
        return self._responses.pop(0)


class GitHubDispatchTest(unittest.TestCase):
    def test_config_validation(self):
        base = dict(app_id=6053044, installation_id=188885366, repo="wlindley/forecast",
                    workflow="issue-agent.yml", ref="main", private_key_pem=PEM)
        bad = ({"app_id": 0}, {"app_id": True}, {"installation_id": -1}, {"installation_id": False},
               {"repo": "bad"}, {"workflow": ""}, {"workflow": "a/b.yml"},
               {"ref": ""}, {"ref": "bad ref"}, {"private_key_pem": ""})
        for override in bad:
            with self.subTest(override=override), self.assertRaises(ValueError):
                DispatchConfig(**(base | override))

    def test_build_jwt_claims_and_signature(self):
        seen: list[tuple[bytes, str]] = []
        token = build_jwt(6053044, PEM, now=1_700_000_000,
                          sign=lambda data, pem: (seen.append((data, pem)), b"raw-sig")[1])
        h_b64, p_b64, s_b64 = token.split(".")
        self.assertEqual(json.loads(b64url_decode(h_b64)), {"alg": "RS256", "typ": "JWT"})
        self.assertEqual(json.loads(b64url_decode(p_b64)),
                         {"iat": 1_699_999_940, "exp": 1_700_000_540, "iss": "6053044"})
        self.assertEqual(b64url_decode(s_b64), b"raw-sig")
        self.assertEqual(seen, [(f"{h_b64}.{p_b64}".encode("ascii"), PEM)])

    def test_dispatch_exchanges_token_and_posts_workflow_dispatch(self):
        post = FakePost([(201, '{"token":"ghs_secret_tok"}'), (204, "")])
        GitHubDispatcher(CONFIG, sign=lambda d, p: b"sig", post=post,
                         now=lambda: 1_700_000_000).dispatch()
        (tok_url, tok_hdrs, tok_body), (disp_url, disp_hdrs, disp_body) = post.calls
        self.assertEqual(tok_url, "https://api.github.com/app/installations/188885366/access_tokens")
        self.assertTrue(tok_hdrs["Authorization"].startswith("Bearer "))
        self.assertEqual((tok_hdrs["X-GitHub-Api-Version"], tok_body), ("2022-11-28", b""))
        self.assertEqual(
            disp_url,
            "https://api.github.com/repos/wlindley/forecast/actions/workflows/issue-agent.yml/dispatches",
        )
        self.assertEqual(disp_hdrs["Authorization"], "Bearer ghs_secret_tok")
        self.assertEqual(disp_hdrs["Content-Type"], "application/json")
        self.assertEqual(json.loads(disp_body), {"ref": "main"})

    def test_dispatch_raises_on_token_or_dispatch_errors(self):
        sequences = (
            [(401, '{"message":"Bad credentials"}')],
            [(201, "not-json")],
            [(201, '{"token":""}')],
            [(201, '{"token":"ghs_tok"}'), (403, '{"message":"Resource not accessible"}')],
        )
        for responses in sequences:
            with self.subTest(responses=responses):
                dispatcher = GitHubDispatcher(
                    CONFIG, sign=lambda d, p: b"s", post=FakePost(responses), now=lambda: 1_700_000_000)
                with self.assertRaises(DispatchError) as ctx:
                    dispatcher.dispatch()
                self.assertNotIn("ghs_tok", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
