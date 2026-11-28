"""Smoke check: can this runner reach every configured model headless?

User docs:
    python3 -m issue_agent.smoke   # run from the repo root with `tools/` on PYTHONPATH
    Sends one tiny prompt to each distinct model in models.json and prints
    one line per model (ok / quota / error), one per tier, and a verdict.
    Exit 0 = pass. Used by `.github/workflows/agy-smoke.yml`.

Maintainer docs:
    Pass means: no model failed for a non-quota reason (a bad slug, missing
    sign-in, or keyring problem must fail loudly) and every tier still has at
    least one working model. Quota on its own is expected (e.g. the default
    model's weekly limit) and is exactly what the fallback chain covers.
    Output goes to a public job log, so it shows only outcome, token count,
    and agy's short error string, never raw output.
"""
from __future__ import annotations

import enum
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from issue_agent.agy_runner import AgentRunner, AgyRunner, RunResult
from issue_agent.model_policy import TIERS, ModelChains, is_quota_error

PROMPT = "Reply with exactly: ok"
MODELS_JSON = Path(__file__).with_name("models.json")
_SMOKE_TIMEOUT_S = 180


class Outcome(enum.Enum):
    OK = "ok"
    QUOTA = "quota"
    ERROR = "error"


def _outcome(result: RunResult) -> Outcome:
    if result.ok:
        return Outcome.OK
    return Outcome.QUOTA if is_quota_error(result) else Outcome.ERROR


@dataclass(frozen=True)
class SmokeReport:
    chains: ModelChains
    results: Mapping[str | None, RunResult]

    @property
    def outcomes(self) -> dict[str | None, Outcome]:
        return {m: _outcome(r) for m, r in self.results.items()}

    def tier_ok(self, tier: str) -> bool:
        return any(self.outcomes[m] is Outcome.OK for m in getattr(self.chains, tier))

    @property
    def passed(self) -> bool:
        no_errors = Outcome.ERROR not in self.outcomes.values()
        return no_errors and all(self.tier_ok(t) for t in TIERS)

    def lines(self) -> list[str]:
        return ([_model_line(m, r) for m, r in self.results.items()]
                + [f"tier {t}: {'ok' if self.tier_ok(t) else 'FAILED'}" for t in TIERS]
                + [f"smoke: {'ok' if self.passed else 'FAILED'}"])


def _model_line(model: str | None, result: RunResult) -> str:
    detail = f"{result.usage.get('total_tokens', 0)} tokens" if result.ok else result.error
    return f"{model or '(default)'}: {_outcome(result).value} - {detail}"


def check(runner: AgentRunner, chains: ModelChains, cwd: str) -> SmokeReport:
    return SmokeReport(chains, {m: runner.run(PROMPT, cwd, m) for m in chains.models})


def main() -> int:
    report = check(AgyRunner(timeout_s=_SMOKE_TIMEOUT_S),
                   ModelChains.parse(MODELS_JSON.read_text()), os.getcwd())
    print("\n".join(report.lines()))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
