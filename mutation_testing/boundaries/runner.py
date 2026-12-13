from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from forecast_common.validation import require_finite_float, require_non_empty_str, require_non_neg_int

from mutation_testing.models import MAX_SURVIVORS_PER_MODULE, SurvivingMutant


class MutationRunnerError(RuntimeError):
    pass


def _require_pos_float(value: object, field_name: str) -> float:
    result = require_finite_float(value, field_name)
    if result <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {value!r}")
    return result


@dataclass(frozen=True)
class MutationToolInfo:

    tool_name: str
    tool_version: str

    def __post_init__(self) -> None:
        require_non_empty_str(self.tool_name, "tool_name", trimmed=True)
        require_non_empty_str(self.tool_version, "tool_version", trimmed=True)

    @property
    def version_key(self) -> str:
        return f"{self.tool_name}:{self.tool_version}"


@dataclass(frozen=True)
class ModuleMutationRequest:

    repo_dir: Path
    module_path: str
    package: str
    test_suite_dir: str
    pythonpath_entries: tuple[str, ...]
    per_mutant_timeout_seconds: float
    module_timeout_seconds: float

    def __post_init__(self) -> None:
        require_non_empty_str(self.module_path, "module_path", trimmed=True)
        require_non_empty_str(self.package, "package", trimmed=True)
        require_non_empty_str(self.test_suite_dir, "test_suite_dir", trimmed=True)
        _require_pos_float(self.per_mutant_timeout_seconds, "per_mutant_timeout_seconds")
        _require_pos_float(self.module_timeout_seconds, "module_timeout_seconds")


@dataclass(frozen=True)
class ModuleMutationOutcome:

    killed: int
    survived: int
    timeout: int
    incompetent: int
    survivors: tuple[SurvivingMutant, ...]
    timed_out_budget: bool = False

    def __post_init__(self) -> None:
        for val, name in ((self.killed, "killed"), (self.survived, "survived"), (self.timeout, "timeout"), (self.incompetent, "incompetent")):
            require_non_neg_int(val, name)
        if len(self.survivors) > MAX_SURVIVORS_PER_MODULE:
            raise ValueError(f"survivors exceeds cap {MAX_SURVIVORS_PER_MODULE}: {len(self.survivors)}")


class MutationRunner(ABC):

    @abstractmethod
    def tool_info(self) -> MutationToolInfo: ...

    @abstractmethod
    def run_module(self, request: ModuleMutationRequest) -> ModuleMutationOutcome: ...
