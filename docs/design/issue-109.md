# Issue #109: Weekly Auto-Promotion of Best Known Forecaster

Status: **implemented** (PR #118 `forecasting`, PR #121 joint multi-series `train_and_verify`, PR #122 `backtesting` candidate publisher & `--models all`, and PR 3 `infra` Sunday 17:00 Pacific timer & weekly `backtest.yml` snippet; owner one-time step: copy the updated `backtest.yml` snippet from `infra/forecast-backtest/README.md` into `.github/workflows/backtest.yml`)

## 1. Goals, Confirmed Owner Decisions & Core Invariants

Automatically promote the best verified `Forecaster` to active every Sunday at **17:00 `America/Los_Angeles`** without provisioning a new self-hosted runner, while keeping `forecast-data` and `forecast-backtest` strictly isolated across process, filesystem, cgroup, and package-layer boundaries.

### Confirmed Owner Decisions (Issue #109)
1. **Source of truth:** Accumulated GCS candidate registry (`gs://<bucket>/backtest-artifacts/candidates.json`) updated by `backtesting` whenever a canonical walk-forward `verify` or `train_and_verify` run completes on `forecast-backtest`.
2. **Ranking metric & guardrails:** Require verified evaluation on both canonical benchmark series (`heatpump/fleet_total` and `nz_emi/total/NZ`) at `horizon_seconds=3600` and `target_quantile=0.999` (excluding synthetic `monte_carlo`-only runs and calendar-filtered runs). Rank by **lowest equal-weighted mean `normalized_pinball_pct`**, require `abstention_rate_pct <= 5.0` and sufficient evaluated slots on each series, **no-op if the winner is already active**, and enforce a **`>= 1%` relative improvement hysteresis margin** over the currently active forecaster when the active forecaster is also eligible in the registry.
3. **Trained artifacts (single shared artifact across canonical series):** Support direct models and single-artifact models synced from GCS into `LocalForecasterStore` (preserving the existing `forecasting.sqlite` schema unchanged). `train_and_verify` fits one joint `Forecaster` across all `spec.series` per walk-forward fold and persists one shared final artifact (with multi-series `ArtifactManifest` v2) attached to every canonical series slice so the candidate publisher and promotion engine promote it seamlessly.
4. **Scheduling scope:** Build both:
   - The Sunday 17:00 Pacific promotion pipeline (`forecast-data-promote.{service,timer}`, auto-deployed by `deploy.yml`) + manual `python3 -m forecasting promote [--dry-run]` CLI.
   - The recommended weekly Sunday early-morning scheduled trigger (`0 11 * * 0`, 03:00 PST / 04:00 PDT) for `.github/workflows/backtest.yml` (documented and tested in `infra/forecast-backtest/README.md` for manual copy by `wlindley`, since `forecast-agent` never edits `.github/workflows/`), backed by `--models all` in `backtesting run`.

### Non-Negotiable Invariants
- **No new self-hosted runner, VM, or `forecasting.sqlite` schema migration:** Promotion runs as a hardened systemd oneshot timer (`forecast-data-promote.{service,timer}`) under the existing `forecast-data` user on `agents-vm`, reading `FORECAST_BACKUP_BUCKET` from `/etc/forecast-data/config.env` and mutating `/var/lib/forecast-data/forecasting.sqlite` strictly through `switch_active_forecaster(...)`.
- **Zero `forecasting -> backtesting` dependency:** Shared candidate registry types and GCS store live in `forecasting` and are exported via `forecasting/__init__.py`, preserving `quality/contract/layers.json` (`backtesting -> forecasting -> forecast_data -> forecast_common`) with zero edits to `layers.json` or `allowlist.json`.
- **Fail-closed integrity & no backdating:**
  - Corrupt `candidates.json`, GCS transport failures, or SHA-256 / codec mismatches on downloaded artifacts abort with non-zero exit and zero schedule mutation.
  - Downloaded artifacts are staged in a temp dir, verified end-to-end via `LocalForecasterStore.load(...)` (byte length, SHA-256, format version, codec deserialization, spec match), and swapped atomically via `forecast_common.files.swap_directory_atomic`.
  - Automatic promotion schedules `effective_from_utc` strictly after `max(align_5m_floor(now), latest_origin_utc, latest_entry.effective_from_utc)` on a Pacific weekend so it never races with the 5-minute `forecast-data-forecast.timer`.
- **Single-flight & host isolation:** Weekly backtesting stays inside `forecast-backtest.slice` (`concurrency: forecast-backtest`); `forecast-data-promote.service` uses `MemoryMax=512M`, `ProtectSystem=strict`, `ProtectHome=true`, `NoNewPrivileges=true`, `PrivateTmp=true`, `ReadWritePaths=/var/lib/forecast-data`, and `UMask=0027`, passing `forecast_deploy.unit_validator` unchanged.

### Explicitly Out of Scope
- Extending `ActiveForecasterEntry` or `forecasting.sqlite` with per-series `artifact_ids` maps.
- Directly editing `.github/workflows/backtest.yml` from agent PRs (documented snippet provided for one-step owner update).

---

## 2. Architecture & Strictly One-Way Module DAGs

```mermaid
flowchart LR
  subgraph BacktestHost["forecast-backtest runner (forecast-backtest.slice)"]
    BT_CLI["backtesting.cli run (--models all)"]
    BT_CAND["backtesting.candidates"]
  end

  subgraph GCS["Private GCS Bucket (gs://<bucket>/backtest-artifacts/)"]
    REG["candidates.json (schema v1)"]
    ART["<artifact_id>/{manifest.json,payload.bin}"]
  end

  subgraph DataHost["forecast-data user (systemd timers)"]
    PROMO_T["forecast-data-promote.timer\n(Sun 17:00 America/Los_Angeles)"]
    PROMO_S["forecast-data-promote.service\n(python -m forecasting.cli promote)"]
    FC_T["forecast-data-forecast.timer (*/5m)"]
    SQLITE["/var/lib/forecast-data/forecasting.sqlite"]
    MODELS["/var/lib/forecast-data/models/"]
  end

  BT_CLI --> BT_CAND
  BT_CAND -- "upsert via GcsCandidateRegistryStore" --> REG
  BT_CLI -- "rsync trained artifacts" --> ART
  PROMO_T --> PROMO_S
  PROMO_S -- "read candidates.json" --> REG
  PROMO_S -- "rsync + SHA-256 verify (if artifact)" --> ART
  PROMO_S -- "atomic swap" --> MODELS
  PROMO_S -- "switch_active_forecaster()" --> SQLITE
  FC_T -- "reads active schedule & issues next 5m slot" --> SQLITE
```

### 2.1 `forecasting` Package DAG (Additions)

All new modules obey the existing `forecasting` DAG (`allowedDependencies: ["forecast_common", "forecast_data"]`, zero imports from `backtesting`):

```mermaid
flowchart TD
  CLI["forecasting/cli.py (add promote subcommand)"] --> PROMO["forecasting/promotion.py"]
  CLI --> CSTORE["forecasting/candidate_store.py"]
  CLI --> BND["forecasting/boundaries/"]

  PROMO --> ARTSTORE["forecasting/artifact_store.py"]
  PROMO --> BASE["forecasting/base.py"]
  PROMO --> BND
  PROMO --> CANON["forecasting/canonical.py"]
  PROMO --> MODELS["forecasting/models.py"]
  PROMO --> REG["forecasting/registry.py"]
  PROMO --> RUNNER["forecasting/runner.py"]

  CSTORE --> BCAND["forecasting/boundaries/candidates.py"]
  CSTORE --> FDATA["forecast_data (ObjectStore)"]

  BND --> BCAND
  BCAND --> BSTORES["forecasting/boundaries/stores.py"]
  BCAND --> CANON
  BCAND --> MODELS
```

Public re-exports added to `forecasting/boundaries/__init__.py` and `forecasting/__init__.py` so `backtesting` imports exclusively from the public `forecasting` facade (zero deep imports):
- `CANDIDATE_REGISTRY_FILENAME`, `CANDIDATE_REGISTRY_SCHEMA_VERSION`
- `CandidateSeriesScore`, `CandidateRecord`, `CandidateRegistry`, `CandidateRegistryStore`
- `GcsCandidateRegistryStore`, `InMemoryCandidateRegistryStore`
- `derive_artifact_bucket_uri`, `validate_gcs_uri`
- `PromotionPolicy`, `PromotionOutcome`, `CandidateEvaluation`, `PromotionDecision`, `evaluate_candidates`, `promote_best_forecaster`, `sync_artifact_from_gcs`

### 2.2 `backtesting` Package DAG (Additions)

```mermaid
flowchart TD
  BTCLI["backtesting/cli.py (--models all, auto-publish)"] --> BTCAND["backtesting/candidates.py"]
  BTCLI --> FC["forecasting (GcsCandidateRegistryStore)"]
  BTCAND --> ENGINE["backtesting/engine.py"]
  BTCAND --> SPECS["backtesting/specs.py"]
  BTCAND --> FC
```

---

## 3. GCS Candidate Registry Schema & Store

### 3.1 URI Derivation (`derive_artifact_bucket_uri`)
Matches `infra/forecast-backtest/lib.sh::artifact_bucket_uri` so `forecast-data` derives the exact same artifact prefix from its existing `/etc/forecast-data/config.env` (`FORECAST_BACKUP_BUCKET`) without requiring any edits to `infra/deploy/forecast_deploy/unit_validator.py`:
- Precedence in `forecasting promote`:
  1. Explicit `--artifact-bucket gs://...` CLI flag
  2. `FORECAST_ARTIFACT_BUCKET` environment variable (if non-empty)
  3. `derive_artifact_bucket_uri(FORECAST_BACKUP_BUCKET)` (appends `/backtest-artifacts` idempotently if not already present)
- Registry object URI: `<artifact_bucket_uri>/candidates.json`.

### 3.2 Immutable Domain Types (`forecasting/boundaries/candidates.py`)

```python
CANDIDATE_REGISTRY_SCHEMA_VERSION: Final[int] = 1
CANDIDATE_REGISTRY_FILENAME: Final[str] = "candidates.json"

@dataclass(frozen=True)
class CandidateSeriesScore:
    series_id: str
    evaluated_slots: int
    total_slots: int
    normalized_pinball_pct: float | None
    abstention_rate_pct: float | None
    mean_pinball_kw: float | None = None
    coverage_pct: float | None = None
    pinball_skill_score: float | None = None

@dataclass(frozen=True)
class CandidateRecord:
    forecaster_id: str                           # validate_forecaster_id
    model_name: str                              # validate_identifier
    model_version: str                           # require_version
    params: tuple[tuple[str, ParamValue], ...]   # normalized & sorted, scalar ParamValue only
    artifact_id: str | None                      # validate_artifact_id if set
    artifact_gcs_uri: str | None                 # validate_gcs_uri if set; requires artifact_id != None
    horizon_seconds: int                         # aligned positive 5m span
    target_quantile: float                       # strictly in (0, 1)
    run_id: str                                  # validate_path_id(..., max_len=128)
    run_mode: str                                # strictly "verify" or "train_and_verify"
    spec_sha256: str                             # validate_sha256_hex
    subset_start_utc: int                        # aligned 5m UTC; < subset_end_utc
    subset_end_utc: int                          # aligned 5m UTC
    evaluated_at_utc: int                        # non-neg int (run completed_utc)
    series_scores: tuple[CandidateSeriesScore, ...]  # non-empty, unique & sorted by series_id

    @property
    def identity_key(self) -> tuple[str, str, tuple[tuple[str, ParamValue], ...], str | None]:
        return (self.model_name, self.model_version, self.params, self.artifact_id)

    @property
    def params_dict(self) -> dict[str, ParamValue]: ...
    @property
    def scores_by_series(self) -> dict[str, CandidateSeriesScore]: ...
    def canonical_mean_normalized_pinball_pct(
        self, required_series_ids: Sequence[str]
    ) -> float | None: ...

@dataclass(frozen=True)
class CandidateRegistry:
    schema_version: int = CANDIDATE_REGISTRY_SCHEMA_VERSION
    updated_at_utc: int = 0
    candidates: tuple[CandidateRecord, ...] = ()

    def upsert(
        self, incoming: Sequence[CandidateRecord], *, updated_at_utc: int
    ) -> CandidateRegistry: ...
```

**Upsert semantics:**
- Keyed by `CandidateRecord.identity_key` = `(model_name, model_version, params, artifact_id)`.
- Re-evaluating the same model configuration updates its record in place **iff** `incoming.evaluated_at_utc >= existing.evaluated_at_utc` (an older backfill/re-run never clobbers a newer evaluation).
- Different `model_version`, `params`, or `artifact_id` values coexist cleanly as distinct candidates.
- Serialized deterministically (`sort_keys=True`, `allow_nan=False`, sorted candidates by `(model_name, model_version, artifact_id or "", forecaster_id)`).
- Strict `from_dict()` rejects unknown keys, unsupported `schema_version`, `run_mode == "monte_carlo"`, duplicate `identity_key`s, or non-finite floats.

### 3.3 Storage Boundary & Implementations (`forecasting/candidate_store.py`)

```python
class CandidateRegistryStore(ABC):
    @abstractmethod
    def load(self) -> CandidateRegistry | None: ...
    @abstractmethod
    def save(self, registry: CandidateRegistry) -> str: ...
```

- `InMemoryCandidateRegistryStore(CandidateRegistryStore)`: zero-disk store for deterministic unit tests.
- `GcsCandidateRegistryStore(object_store: ObjectStore, artifact_bucket_uri: str)`:
  - `load()`: calls `object_store.ls(registry_uri)`; returns `None` if empty; otherwise copies `registry_uri` into a `tempfile.TemporaryDirectory`, reads UTF-8 JSON, and returns `CandidateRegistry.from_dict(...)`.
  - `save(registry)`: writes canonical JSON (`allow_nan=False`) to a temp file and uploads via `object_store.cp(tmp_path, registry_uri)`.

---

## 4. Candidate Extraction & Publishing (`backtesting/candidates.py`)

### 4.1 Eligibility for Publishing
`extract_canonical_candidates(run_result, *, artifact_bucket_uri=None, targets=CANONICAL_BENCHMARK_TARGETS)` returns `tuple[CandidateRecord, ...]`:
1. Skip entire run if `run_result.spec.mode is RunMode.MONTE_CARLO`.
2. Skip entire run if `run_result.spec.subset.calendar_filter` is non-empty (cherry-picked calendar slices are not comparable to full-window canonical runs).
3. Filter `run_result.results` to slices with `horizon_seconds == CANONICAL_HORIZON_SECONDS` (`3600`) and `target_quantile == CANONICAL_TARGET_QUANTILE` (`0.999`), grouped by `model_alias`.
4. Require every canonical target `series_id` (`heatpump/fleet_total`, `nz_emi/total/NZ`) to be present for that `model_alias`.
5. Resolve candidate configuration from `run_result.spec.models` by `alias`:
   - **`ModelKind.DIRECT`**: convert params to scalar `ParamValue` (`bool | int | float | str`); skip candidate if any param is `None` or a sequence (unrepresentable in `ActiveForecasterEntry`). Set `artifact_id=None`, `artifact_gcs_uri=None`, `forecaster_id=f"{model_alias}@{model_version}"`.
   - **`ModelKind.ARTIFACT`**: set `params=()`, `artifact_id=cand_spec.artifact_id`, `artifact_gcs_uri=f"{artifact_bucket_uri.rstrip('/')}/{artifact_id}"` (if bucket configured), `forecaster_id=f"{model_alias}@{model_version}"` (clamped/validated via `validate_forecaster_id`).
   - **`ModelKind.TRAINABLE`**: require every canonical slice to carry a `saved_artifact` AND all slices to share the **same single `artifact_id`** (automatically ready for the follow-up multi-series `train_and_verify` PR; cleanly skips today's separate per-series artifacts without emitting invalid records).
6. Convert each slice's `BacktestEvaluationSummary` into `CandidateSeriesScore`.

### 4.2 Publishing & CLI Wiring (`backtesting/cli.py`)
- `publish_candidates(run_result, store, clock, *, artifact_bucket_uri=None, forecaster_store=None, object_store=None) -> CandidatePublishSummary`:
  - Extracts canonical candidates; if empty, returns `skipped=True` without touching GCS.
  - For any extracted `ModelKind.ARTIFACT` candidate whose `artifact_id` exists in `forecaster_store` (`LocalForecasterStore`) and is not yet present in GCS (`not object_store.ls(f"{gcs_uri}/manifest.json")`), syncs it to GCS first via `object_store.rsync(...)`.
  - Loads existing `CandidateRegistry` (or empty default), upserts extracted records, saves atomically to GCS.
- `backtesting run`:
  - Supports `--models all`: expands to all registered direct models (`forecaster_registry.names`) in `verify` mode, or all registered trainable models (`forecaster_registry.trainable_names`) in `train_and_verify` mode (deduplicated if mixed with explicit tokens). Raises `ValueError` if the target registry slice is empty.
  - Automatically runs `publish_candidates(...)` whenever `--artifact-bucket` / `FORECAST_ARTIFACT_BUCKET` is configured, unless `--no-publish-candidates` is passed.
  - Includes `candidate_publish` summary in `--json` and text output.

---

## 5. Ranking, Guardrails, Artifact Sync & Promotion Engine (`forecasting/promotion.py`)

### 5.1 Policy & Outcomes

```python
@dataclass(frozen=True)
class PromotionPolicy:
    targets: tuple[CanonicalSeriesTarget, ...] = CANONICAL_BENCHMARK_TARGETS
    horizon_seconds: int = CANONICAL_HORIZON_SECONDS
    target_quantile: float = CANONICAL_TARGET_QUANTILE
    max_abstention_rate_pct: float = 5.0
    min_evaluated_slots: int = 288           # >= 24h of 5m slots (excludes tiny smoke runs)
    min_relative_improvement: float = 0.01   # 1% hysteresis margin over current active
    max_candidate_age_seconds: int | None = 30 * 86400  # prevents stale cross-season wins

class PromotionOutcome(str, Enum):
    PROMOTED = "promoted"
    DRY_RUN_WOULD_PROMOTE = "dry_run_would_promote"
    NO_REGISTRY = "no_registry"
    NO_ELIGIBLE_CANDIDATES = "no_eligible_candidates"
    ALREADY_ACTIVE = "already_active"
    BELOW_IMPROVEMENT_MARGIN = "below_improvement_margin"
```

### 5.2 Eligibility, Ranking & Hysteresis Decision Table

For each `CandidateRecord` in `candidates.json`, `evaluate_candidates(...)` checks:
1. Canonical target match (`horizon_seconds == policy.horizon_seconds`, `target_quantile == policy.target_quantile`).
2. Freshness (`policy.max_candidate_age_seconds is None` or `now_utc - cand.evaluated_at_utc <= policy.max_candidate_age_seconds`).
3. Both canonical series present (`heatpump/fleet_total`, `nz_emi/total/NZ`).
4. On **each** canonical series:
   - `evaluated_slots >= policy.min_evaluated_slots`
   - `normalized_pinball_pct is not None`
   - `abstention_rate_pct is not None and abstention_rate_pct <= policy.max_abstention_rate_pct`
5. Static resolvability against local `ForecasterRegistry`:
   - Direct (`artifact_id is None`): `model_name` registered, `spec.version == model_version`, and `registry.create(model_name, params_dict)` succeeds.
   - Artifact (`artifact_id is not None`): `(model_name, model_version)` codec registered in `registry.codec_keys`.

Eligible candidates are scored by equal-weighted mean `normalized_pinball_pct` across `policy.targets` and sorted deterministically by:
`(mean_normalized_pinball_pct, model_name, model_version, artifact_id or "", forecaster_id)`.

| Condition | Outcome | Exit Code | Mutates State? |
| --- | --- | --- | --- |
| `candidates.json` absent in GCS | `NO_REGISTRY` | `0` | No |
| Zero eligible candidates | `NO_ELIGIBLE_CANDIDATES` | `0` | No |
| Top candidate has same `identity_key` as `schedule_store.latest()` | `ALREADY_ACTIVE` | `0` | No |
| Active forecaster is also eligible in registry and `relative_improvement < min_relative_improvement` (or `active_score == 0.0`) | `BELOW_IMPROVEMENT_MARGIN` | `0` | No |
| Winner beats active by `>= min_relative_improvement`, OR active is absent / ineligible in registry, AND `dry_run=True` | `DRY_RUN_WOULD_PROMOTE` | `0` | No (works on any weekday for inspection) |
| Winner beats active by `>= min_relative_improvement`, OR active is absent / ineligible in registry, AND `dry_run=False` | `PROMOTED` | `0` | Syncs artifact (if any) + appends via `switch_active_forecaster` |
| Corrupt registry, GCS failure, artifact SHA-256/codec failure, or non-weekend `effective_from_utc` when `dry_run=False` | Raises error | `1` | No (fail closed) |

**Relative improvement formula:**
`relative_improvement = (active_score - winner_score) / active_score` when `active_score > 0.0`, else `0.0`.

### 5.3 Race-Free `effective_from_utc` Selection
When `promote` runs automatically at Sunday 17:00 PT, `forecast-data-forecast.timer` (`*:0/5`) may have just issued `origin_utc = 17:00:00 PT`. To guarantee zero `ScheduleRuleError` backdating races:
- Default `effective_from_utc` (when `--effective-from` is omitted):
  ```python
  next_slot = align_5m_floor(now_utc) + INTERVAL_SECONDS
  floor_bound = max(
      next_slot,
      (latest_entry.effective_from_utc + INTERVAL_SECONDS) if latest_entry is not None else 0,
      (latest_origin + INTERVAL_SECONDS) if latest_origin is not None else 0,
  )
  ```
- Validated via `require_pacific_weekend(floor_bound)`. At Sun 17:00:xx PT this picks **Sun 17:05:00 PT**, so the next 5-minute forecast tick switches seamlessly to the newly promoted forecaster and rebuilds `active_model/latest.json`.
- If `--effective-from <iso>` is explicitly passed, it is parsed and validated through the exact same `validate_5m_timestamp` + `require_pacific_weekend` + no-backdating rules as `forecasting switch`.

### 5.4 Atomic Verified GCS Artifact Sync (`sync_artifact_from_gcs`)
When the winning candidate has `artifact_id is not None`:
1. Fast path: if `artifact_store.load(artifact_id)` already succeeds and matches `(model_name, model_version)`, reuse the local verified artifact without network I/O.
2. Otherwise require `isinstance(artifact_store, LocalForecasterStore)` and `object_store is not None`; resolve `gcs_uri = winner.artifact_gcs_uri or f"{artifact_bucket_uri}/{winner.artifact_id}"`.
3. Create staging dir under `artifact_store.root_dir` (`tempfile.mkdtemp(prefix=".stage-sync-", dir=root_dir)`), create `stage_root / artifact_id`, and run `object_store.rsync(gcs_uri, stage_root / artifact_id)`.
4. Verify integrity **before installation** via `LocalForecasterStore(stage_root, forecaster_registry).load(artifact_id)` (checks `manifest.json`, `payload.bin`, byte length, SHA-256, codec `format_version`, deserialization, and spec match against `(winner.model_name, winner.model_version)`).
5. Atomically swap `stage_root / artifact_id` into `artifact_store.artifact_dir(artifact_id)` using `forecast_common.files.swap_directory_atomic(...)`, cleaning up `stage_root` in `finally`.

### 5.5 CLI Subcommand (`forecasting/cli.py`)
```text
python3 -m forecasting promote
  [--data-dir PATH]
  [--artifact-bucket GS_URI]
  [--dry-run]
  [--effective-from ISO_OR_NOW]
  [--max-abstention-pct FLOAT]       # default 5.0
  [--min-improvement-pct FLOAT]      # default 1.0
  [--min-evaluated-slots INT]        # default 288
  [--max-age-days INT]               # default 30 (0 disables age limit)
  [--json]
```
Outputs structured JSON (when `--json` or default machine-readable JSON consistent with `switch`/`run`) summarizing `outcome`, `activeBefore`, `winner`, `promotedEntry`, `relativeImprovementPct`, `effectiveFromPacific`, and per-candidate `evaluations` (including rejection reasons for ineligible candidates).

---

## 6. Scheduling & Host Isolation

### 6.1 Promotion Timer & Service (`infra/forecast-data/systemd/`)

**`forecast-data-promote.service`:**
```ini
[Unit]
Description=Promote best verified Forecaster candidate to active
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=forecast-data
Group=forecast-data
WorkingDirectory=/opt/forecast-data/current
EnvironmentFile=/etc/forecast-data/config.env
EnvironmentFile=-/etc/forecast-data/env
ExecStart=/opt/forecast-data/current/venv/bin/python -m forecasting.cli promote
MemoryMax=512M
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/forecast-data
UMask=0027
```

**`forecast-data-promote.timer`:**
```ini
[Unit]
Description=Promote best verified Forecaster every Sunday at 17:00 Pacific

[Timer]
OnCalendar=Sun *-*-* 17:00:00 America/Los_Angeles
RandomizedDelaySec=60s
Persistent=false
Unit=forecast-data-promote.service

[Install]
WantedBy=timers.target
```

- **Why `Persistent=false`:** If `agents-vm` is ever down over a weekend and boots on a weekday, `Persistent=true` would fire immediately on Monday and fail `require_pacific_weekend`. With `Persistent=false`, the timer only ever fires at Sunday ~17:00 Pacific; manual weekend catch-up is always available via `sudo systemctl start forecast-data-promote.service`.
- **Auto-deployment:** `infra/deploy/forecast_deploy/unit_validator.py` already permits `forecast-data-*.{service,timer}` invoking `python -m forecasting.cli ...` with these exact hardening directives, and `apply_release.py` automatically installs and runs `systemctl enable --now forecast-data-promote.timer` on merge to `main`. `infra/forecast-data/setup.sh` will also include `forecast-data-promote.timer` for fresh installs.

### 6.2 Weekly Scheduled Backtest Workflow (`infra/forecast-backtest/README.md`)
Because `forecast-agent` cannot edit `.github/workflows/`, PR 3 updates the documented workflow snippet in `infra/forecast-backtest/README.md` (verified by `infra/forecast-backtest/tests/test_setup.py`) for one-step manual application to `.github/workflows/backtest.yml`:
- Adds `schedule: - cron: "0 11 * * 0"` (Sunday 11:00 UTC = 03:00 PST / 04:00 PDT — 13 to 14 hours before the Sunday 17:00 PT promotion timer, after daily `reconcile`/`backup` and `active-model-snapshot`).
- Extends job guard from:
  `if: github.event_name == 'workflow_dispatch' && github.actor == 'wlindley'`
  to:
  `if: (github.event_name == 'workflow_dispatch' && github.actor == 'wlindley') || (github.event_name == 'schedule' && github.ref == 'refs/heads/main')`
- Defaults scheduled runs (when `inputs.*` are empty) to:
  - `mode="verify"`, `models="all"`, `series="heatpump/fleet_total,nz_emi/total/NZ"`, `horizon_seconds="3600"`, `mc_trials="0"`, rolling trailing 30-day window (`start_date=""`, `end_date=""`).
- Preserves all security invariants: no `pull_request*` triggers, `ref: main`, `runs-on: [self-hosted, forecast-backtest]`, single-flight `concurrency: forecast-backtest`, `env:` input binding, and `status-data` snapshot publishing.

---

## 7. Boundary Test Matrix (Strict TDD, Hand-Written Fakes Only)

### 7.1 `forecasting` Tests
- **`forecasting/tests/test_candidates.py`**:
  - `validate_gcs_uri` / `derive_artifact_bucket_uri` (strips trailing slashes, idempotent `/backtest-artifacts`, rejects non-`gs://`, whitespace, `..`, invalid bucket names).
  - `CandidateSeriesScore` / `CandidateRecord` / `CandidateRegistry` immutability, NaN/Inf rejection, `run_mode="monte_carlo"` rejection, `artifact_gcs_uri` without `artifact_id` rejection, unknown-key `from_dict` rejection, `schema_version != 1` rejection, strict JSON round-trip.
  - `CandidateRegistry.upsert`: inserts new candidates, updates same `identity_key` when `evaluated_at_utc >= existing`, ignores older out-of-order evaluation (`evaluated_at_utc < existing`), preserves distinct params / versions / artifacts, deterministic sort order.
- **`forecasting/tests/test_candidate_store.py`**:
  - `InMemoryCandidateRegistryStore` & `GcsCandidateRegistryStore` (backed by hand-written `FakeObjectStore(ObjectStore)` in `forecasting/tests/fakes.py`): empty bucket returns `None`, round-trip `save`/`load`, corrupt JSON fails closed (`ValueError`), GCS subprocess failure propagates.
- **`forecasting/tests/test_promotion.py`**:
  - Missing registry -> `NO_REGISTRY`; empty/all-ineligible -> `NO_ELIGIBLE_CANDIDATES`.
  - Ineligibility reasons individually verified: non-canonical horizon/quantile, stale evaluation (`> max_candidate_age_seconds`), missing either canonical series, `< min_evaluated_slots`, `abstention_rate_pct > 5.0` on heatpump only or NZ only, missing `normalized_pinball_pct`, unknown direct model, mismatched `model_version`, invalid params, missing artifact codec.
  - Equal-weighted ranking: verifies a model slightly better on `heatpump/fleet_total` and `nz_emi/total/NZ` in `normalized_pinball_pct` wins even when raw kW pinball is dominated by `nz_emi`.
  - Already active -> `ALREADY_ACTIVE` (no schedule write).
  - Hysteresis boundary: `< 1%` improvement -> `BELOW_IMPROVEMENT_MARGIN`; exact `>= 1%` improvement -> `PROMOTED`; `active_score == 0.0` -> holds active; active missing or ineligible in registry -> promotes eligible winner.
  - Race-free `effective_from_utc`: Sunday 17:00:15 PT with `latest_origin_utc == 17:00:00 PT` schedules `17:05:00 PT` without `ScheduleRuleError`.
  - Weekday invocation: `dry_run=True` succeeds with `DRY_RUN_WOULD_PROMOTE`; `dry_run=False` fails closed with `ScheduleRuleError` and zero writes.
  - Artifact promotion: downloads from `FakeObjectStore` into staging dir, verifies SHA-256 + codec, swaps into `LocalForecasterStore`, appends `ActiveForecasterEntry` with `artifact_id`, and resolves via `ForecasterResolver`. Corrupt payload / SHA-256 mismatch / spec mismatch fails closed with zero files left in `models/` and zero schedule writes. Already-local verified artifact skips GCS download.
- **`forecasting/tests/test_cli.py`**:
  - `promote` CLI boundary tests: `--dry-run`, actual promotion on Sunday, env fallback from `FORECAST_BACKUP_BUCKET` -> `/backtest-artifacts`, explicit `--artifact-bucket`, `--min-improvement-pct`, `--max-abstention-pct`, `--max-age-days`, exit 0 on no-op, exit 1 on corrupt registry or weekday non-dry-run.
- **`forecasting/tests/test_typecheck.py`**: `assert_mypy_passes` covers all new modules.

### 7.2 `backtesting` Tests
- **`backtesting/tests/test_candidates.py`**:
  - Skips `RunMode.MONTE_CARLO` and non-empty `calendar_filter`.
  - Skips partial runs (only one canonical series) or non-canonical horizon/quantile slices.
  - Extracts `ModelKind.DIRECT` (with valid scalar params; skips unrepresentable `None`/tuple params).
  - Extracts `ModelKind.ARTIFACT` and syncs local-only artifact to GCS if missing remotely.
  - `ModelKind.TRAINABLE`: skips when per-series artifacts differ (`art_hp != art_nz`), publishes cleanly when both canonical slices share one single `artifact_id`.
  - `publish_candidates`: preserves existing candidates in `candidates.json` while upserting new ones; no-ops without touching GCS when zero canonical candidates are extracted.
- **`backtesting/tests/test_cli.py`**:
  - `--models all` expands registered direct models in `verify` mode and trainable models in `train_and_verify` mode; fails cleanly on empty registry.
  - `backtesting run --artifact-bucket ...` auto-publishes `candidates.json`; `--no-publish-candidates` skips publishing.
- **`backtesting/tests/test_typecheck.py`**: `assert_mypy_passes` covers `backtesting/candidates.py`.

### 7.3 Infra & Deploy Tests
- **`infra/forecast-data/tests/test_setup.py`**: asserts `forecast-data-promote.timer` has `OnCalendar=Sun *-*-* 17:00:00 America/Los_Angeles`, `Persistent=false`, references `forecast-data-promote.service`, passes full hardening checks (`User=forecast-data`, `MemoryMax=512M`, `ProtectSystem=strict`, etc.), and is enabled by `setup.sh`.
- **`infra/deploy/tests/test_unit_validator.py`**: validates the live repo `infra/forecast-data/systemd/` directory directly via `validate_release_units(...)` so unit drift against the root deploy validator fails CI immediately.
- **`infra/forecast-backtest/tests/test_setup.py`**: verifies the updated workflow snippet in `infra/forecast-backtest/README.md` preserves security invariants (`schedule: - cron: "0 11 * * 0"`, `github.ref == 'refs/heads/main'`, no `pull_request*`, `--models all` scheduled fallback).
- **`quality/tests/test_conformance.py`**: passes with zero new allowlist entries and zero edits to `layers.json`.

---

## 8. PR Slicing & Rollout Order

To keep every PR small, focused, and safe with auto-deploy (`deploy.yml`):

1. **PR 1 (`forecasting`):** Candidate registry schema/boundary (`forecasting/boundaries/candidates.py`), GCS & in-memory stores (`forecasting/candidate_store.py`), promotion engine + atomic artifact sync (`forecasting/promotion.py`), `forecasting promote` CLI (`forecasting/cli.py`), tests, and `forecasting/README.md`. *(Auto-deploys the `promote` CLI to `agents-vm` before any timer invokes it.)*
2. **PR 2 (`backtesting`):** Canonical candidate extractor & GCS publisher (`backtesting/candidates.py`), `--models all` and auto-publish wiring in `backtesting/cli.py`, tests, and `backtesting/README.md`.
3. **PR 3 (`infra` & docs):** `infra/forecast-data/systemd/forecast-data-promote.{service,timer}`, `infra/forecast-data/setup.sh`, `infra/forecast-data/README.md`, `infra/forecast-backtest/README.md` weekly scheduled workflow snippet, infra/deploy live-unit tests, and marking `docs/design/issue-109.md` implemented. *(Auto-deploys and enables `forecast-data-promote.timer` on `agents-vm`.)*
4. **Owner one-time step after PR 3 merges:** Copy the updated `backtest.yml` workflow snippet from `infra/forecast-backtest/README.md` into `.github/workflows/backtest.yml` to activate Sunday 11:00 UTC scheduled backtesting.
