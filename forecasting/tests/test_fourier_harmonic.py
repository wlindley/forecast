from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import time
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.fourier_harmonic import (
    FourierHarmonicCodec,
    FourierHarmonicConfig,
    FourierHarmonicForecaster,
)
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.in_memory_loader import InMemoryContextLoader, InMemorySeriesData
from forecasting.models import (
    ArtifactManifest,
    ArtifactProvenance,
    ForecastContext,
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    SeriesHistory,
    SeriesRef,
)
from forecasting.registry import ForecasterRegistry, default_registry
from forecasting.scoring import pinball_loss

T0 = 1_764_547_200
NZ_SERIES = SeriesRef("nz_emi", "total", "NZ")
HP_SERIES = SeriesRef("heatpump", "fleet_total")
SLOTS_PER_DAY = 288
SLOTS_PER_WEEK = 2016


def _harmonic_signal(step: int) -> float:
    diurnal = (
        25.0 * math.sin(2.0 * math.pi * step / SLOTS_PER_DAY + 0.3)
        + 10.0 * math.cos(2.0 * math.pi * 2 * step / SLOTS_PER_DAY - 0.5)
        + 4.0 * math.sin(2.0 * math.pi * 5 * step / SLOTS_PER_DAY + 1.1)
        + 2.0 * math.cos(2.0 * math.pi * 8 * step / SLOTS_PER_DAY)
    )
    weekly = (
        14.0 * math.sin(2.0 * math.pi * step / SLOTS_PER_WEEK - 0.2)
        + 6.0 * math.cos(2.0 * math.pi * 2 * step / SLOTS_PER_WEEK + 0.7)
        + 3.0 * math.sin(2.0 * math.pi * 4 * step / SLOTS_PER_WEEK)
    )
    return 500.0 + diurnal + weekly


def _local_diurnal(ts: int, tz: ZoneInfo) -> float:
    dt = datetime.fromtimestamp(ts, tz=tz)
    tod = (dt.hour * 3600 + dt.minute * 60 + dt.second) / 86_400.0
    return 100.0 + 30.0 * math.sin(2.0 * math.pi * tod) + 10.0 * math.cos(4.0 * math.pi * tod)


def _make_context(
    points: tuple[HistoryPoint, ...],
    *,
    start_utc: int,
    as_of_utc: int,
    target_as_of_utc: int | None = None,
    tz: str = "UTC",
    series: SeriesRef = NZ_SERIES,
) -> ForecastContext:
    hist_end = as_of_utc if target_as_of_utc is None else target_as_of_utc
    return ForecastContext(series, as_of_utc, tz, SeriesHistory(series, start_utc, hist_end, points))


class FourierHarmonicCoreTest(unittest.TestCase):
    def test_exact_sinusoid_and_multi_harmonic_recovery(self) -> None:
        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1) for i in range(n_steps))
        ctx = _make_context(pts, start_utc=T0, as_of_utc=origin)
        model = FourierHarmonicForecaster()
        self.assertIsInstance(model, Forecaster)

        for horizon in (3600, 21_600, 86_400, 604_800):
            for q in (0.5, 0.999):
                with self.subTest(horizon=horizon, q=q):
                    fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=horizon, target_quantile=q))
                    assert fc is not None
                    expected = _harmonic_signal(n_steps - 1 + horizon // INTERVAL_SECONDS)
                    self.assertAlmostEqual(fc.predicted_kw, expected, places=5)
                    self.assertEqual(fc.metadata_dict["weeks_used"], "4")
                    self.assertAlmostEqual(float(fc.metadata_dict["residual_quantile_kw"]), 0.0, places=5)

        short_n = 2 * SLOTS_PER_WEEK
        short_origin = T0 + (short_n - 1) * INTERVAL_SECONDS
        short_ctx = _make_context(pts[:short_n], start_utc=T0, as_of_utc=short_origin)
        fc_short = model.predict(short_ctx, ForecastRequest(origin_utc=short_origin, horizon_seconds=3600))
        assert fc_short is not None
        self.assertEqual(fc_short.metadata_dict["weeks_used"], "2")
        self.assertAlmostEqual(fc_short.predicted_kw, _harmonic_signal(short_n - 1 + 12), places=5)

    def test_ar1_decay_projects_remainder_across_horizons(self) -> None:
        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        bump = 40.0
        pts = tuple(
            HistoryPoint(
                T0 + i * INTERVAL_SECONDS,
                _harmonic_signal(i) + (bump if i == n_steps - 1 else 0.0),
                1,
            )
            for i in range(n_steps)
        )
        ctx = _make_context(pts, start_utc=T0, as_of_utc=origin)
        model_ar = FourierHarmonicForecaster(phi=0.92)
        model_zero = FourierHarmonicForecaster(phi=0.0)

        fc_5m = model_ar.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=300, target_quantile=0.5))
        fc_1h = model_ar.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_24h = model_ar.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=86_400, target_quantile=0.5))
        fc_zero = model_zero.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        assert fc_5m is not None and fc_1h is not None and fc_24h is not None and fc_zero is not None

        ar_5m = float(fc_5m.metadata_dict["ar1_component_kw"])
        ar_1h = float(fc_1h.metadata_dict["ar1_component_kw"])
        ar_24h = float(fc_24h.metadata_dict["ar1_component_kw"])
        self.assertAlmostEqual(float(fc_zero.metadata_dict["ar1_component_kw"]), 0.0, places=6)
        self.assertGreater(ar_5m, ar_1h)
        self.assertGreater(ar_1h, ar_24h)
        self.assertAlmostEqual(ar_1h / ar_5m, 0.92 ** 11, places=4)
        self.assertLess(abs(ar_24h), 1e-6)

    def test_gap_interpolation_and_abstention_conditions(self) -> None:
        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        gap_indices = set(range(500, 506)) | set(range(2000, 2008)) | set(range(6000, 6004))
        gapped_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i in gap_indices else _harmonic_signal(i), 0 if i in gap_indices else 1)
            for i in range(n_steps)
        )
        model = FourierHarmonicForecaster()
        fc_gap = model.predict(
            _make_context(gapped_pts, start_utc=T0, as_of_utc=origin),
            ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5),
        )
        assert fc_gap is not None
        expected = _harmonic_signal(n_steps - 1 + 12)
        self.assertLess(abs(fc_gap.predicted_kw - expected), 1.5)
        self.assertGreater(float(fc_gap.metadata_dict["missing_fraction"]), 0.0)

        sparse_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1)
            for i in range(n_steps)
            if i not in gap_indices
        )
        fc_sparse = model.predict(
            _make_context(sparse_pts, start_utc=T0, as_of_utc=origin),
            ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5),
        )
        assert fc_sparse is not None
        self.assertAlmostEqual(fc_sparse.predicted_kw, fc_gap.predicted_kw, places=6)

        too_missing = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i % 5 == 0 else _harmonic_signal(i), 0 if i % 5 == 0 else 1)
            for i in range(n_steps)
        )
        self.assertIsNone(
            model.predict(_make_context(too_missing, start_utc=T0, as_of_utc=origin), ForecastRequest(origin_utc=origin))
        )

        stale_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, None if i >= n_steps - 13 else _harmonic_signal(i), 0 if i >= n_steps - 13 else 1)
            for i in range(n_steps)
        )
        self.assertIsNone(
            model.predict(_make_context(stale_pts, start_utc=T0, as_of_utc=origin), ForecastRequest(origin_utc=origin))
        )

        within_stale_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1)
            for i in range(n_steps - 3)
        )
        fc_lag = model.predict(
            _make_context(
                within_stale_pts,
                start_utc=T0,
                as_of_utc=origin,
                target_as_of_utc=origin - 3 * INTERVAL_SECONDS,
            ),
            ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5),
        )
        assert fc_lag is not None
        self.assertEqual(fc_lag.metadata_dict["staleness_seconds"], str(3 * INTERVAL_SECONDS))

        sub_week = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1) for i in range(SLOTS_PER_WEEK - 1))
        self.assertIsNone(
            model.predict(
                _make_context(sub_week, start_utc=T0, as_of_utc=T0 + (SLOTS_PER_WEEK - 2) * INTERVAL_SECONDS),
                ForecastRequest(origin_utc=T0 + (SLOTS_PER_WEEK - 2) * INTERVAL_SECONDS),
            )
        )
        empty_ctx = _make_context((), start_utc=T0, as_of_utc=origin)
        self.assertIsNone(model.predict(empty_ctx, ForecastRequest(origin_utc=origin)))

        one_week = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1) for i in range(SLOTS_PER_WEEK))
        w1_origin = T0 + (SLOTS_PER_WEEK - 1) * INTERVAL_SECONDS
        self.assertIsNone(
            model.predict(
                _make_context(one_week, start_utc=T0, as_of_utc=w1_origin),
                ForecastRequest(origin_utc=w1_origin, horizon_seconds=604_800),
            )
        )

    def test_active_entities_normalization_and_rescaling(self) -> None:
        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        half = n_steps // 2
        pts = tuple(
            HistoryPoint(
                T0 + i * INTERVAL_SECONDS,
                (_harmonic_signal(i) / 100.0) * (50 if i < half else 100),
                50 if i < half else 100,
            )
            for i in range(n_steps)
        )
        ctx = _make_context(pts, start_utc=T0, as_of_utc=origin, series=HP_SERIES)
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5)
        fc_norm = FourierHarmonicForecaster(normalize_by_active_entities=True).predict(ctx, req)
        fc_raw = FourierHarmonicForecaster(normalize_by_active_entities=False).predict(ctx, req)
        assert fc_norm is not None and fc_raw is not None

        expected = _harmonic_signal(n_steps - 1 + 12)
        self.assertAlmostEqual(fc_norm.predicted_kw, expected, places=5)
        self.assertGreater(abs(fc_raw.predicted_kw - expected), 5.0)
        self.assertGreater(abs(float(fc_raw.metadata_dict["seasonal_kw"]) - expected), 100.0)

        mean_series = SeriesRef("heatpump", "per_active_mean")
        mean_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i) / 100.0, 50 if i < half else 100) for i in range(n_steps))
        fc_mean = FourierHarmonicForecaster(normalize_by_active_entities=True).predict(
            _make_context(mean_pts, start_utc=T0, as_of_utc=origin, series=mean_series),
            req,
        )
        assert fc_mean is not None
        self.assertAlmostEqual(fc_mean.predicted_kw, expected / 100.0, places=5)

    def test_dst_phase_adjustment_crossing_and_in_window(self) -> None:
        crossing_cases = (
            ("America/Los_Angeles", datetime(2026, 3, 7, 12, 0, tzinfo=ZoneInfo("America/Los_Angeles"))),
            ("Pacific/Auckland", datetime(2026, 4, 4, 12, 0, tzinfo=ZoneInfo("Pacific/Auckland"))),
        )
        model = FourierHarmonicForecaster(n_weeks=2, diurnal_harmonics=4, weekly_harmonics=0)
        for tz_name, origin_local in crossing_cases:
            with self.subTest(mode="crossing", tz=tz_name):
                tz = ZoneInfo(tz_name)
                origin = int(origin_local.astimezone(timezone.utc).timestamp())
                n_steps = 2 * SLOTS_PER_WEEK
                start = origin - (n_steps - 1) * INTERVAL_SECONDS
                pts = tuple(HistoryPoint(start + i * INTERVAL_SECONDS, _local_diurnal(start + i * INTERVAL_SECONDS, tz), 1) for i in range(n_steps))
                ctx = _make_context(pts, start_utc=start, as_of_utc=origin, tz=tz_name)
                fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=86_400, target_quantile=0.5))
                assert fc is not None
                expected = _local_diurnal(origin + 86_400, tz)
                wrong_utc = _local_diurnal(origin, tz)
                self.assertAlmostEqual(fc.predicted_kw, expected, places=4)
                self.assertGreater(abs(expected - wrong_utc), 5.0)

        in_window_cases = (
            ("America/Los_Angeles", datetime(2026, 3, 15, 12, 0, tzinfo=ZoneInfo("America/Los_Angeles"))),
            ("Pacific/Auckland", datetime(2026, 4, 12, 12, 0, tzinfo=ZoneInfo("Pacific/Auckland"))),
        )
        for tz_name, origin_local in in_window_cases:
            with self.subTest(mode="in_window", tz=tz_name):
                tz = ZoneInfo(tz_name)
                origin = int(origin_local.astimezone(timezone.utc).timestamp())
                n_steps = 2 * SLOTS_PER_WEEK
                start = origin - (n_steps - 1) * INTERVAL_SECONDS
                pts = tuple(HistoryPoint(start + i * INTERVAL_SECONDS, _local_diurnal(start + i * INTERVAL_SECONDS, tz), 1) for i in range(n_steps))
                ctx = _make_context(pts, start_utc=start, as_of_utc=origin, tz=tz_name)
                fc = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=21_600, target_quantile=0.5))
                assert fc is not None
                expected = _local_diurnal(origin + 21_600, tz)
                self.assertLess(abs(fc.predicted_kw - expected), 0.5)


class FourierHarmonicCalibrationAndCodecTest(unittest.TestCase):
    def test_residual_tail_calibration_q999_and_beats_persistence(self) -> None:
        rng = np.random.default_rng(2026)
        total_steps = 35 * SLOTS_PER_DAY
        ar = np.zeros(total_steps, dtype=np.float64)
        innovations = rng.standard_t(df=5, size=total_steps) * 2.5
        for i in range(1, total_steps):
            ar[i] = 0.92 * ar[i - 1] + innovations[i]
        all_pts = tuple(
            HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i) + float(ar[i]), 1)
            for i in range(total_steps)
        )

        model = FourierHarmonicForecaster()
        pers = PersistenceForecaster()
        base_idx = 4 * SLOTS_PER_WEEK - 1
        origin0 = T0 + base_idx * INTERVAL_SECONDS
        ctx0 = _make_context(all_pts[: base_idx + 1], start_utc=T0, as_of_utc=origin0)
        fc_50 = model.predict(ctx0, ForecastRequest(origin_utc=origin0, horizon_seconds=3600, target_quantile=0.5))
        fc_90 = model.predict(ctx0, ForecastRequest(origin_utc=origin0, horizon_seconds=3600, target_quantile=0.9))
        fc_999 = model.predict(ctx0, ForecastRequest(origin_utc=origin0, horizon_seconds=3600, target_quantile=0.999))
        assert fc_50 is not None and fc_90 is not None and fc_999 is not None
        self.assertLess(fc_50.predicted_kw, fc_90.predicted_kw)
        self.assertLess(fc_90.predicted_kw, fc_999.predicted_kw)
        self.assertEqual(fc_50.metadata_dict["tail_mode"], "empirical")
        self.assertEqual(fc_999.metadata_dict["tail_mode"], "gpd")

        covered, model_losses, pers_losses = 0, [], []
        for idx in range(base_idx, total_steps - 12, 12):
            orig_ts = T0 + idx * INTERVAL_SECONDS
            start_idx = idx - 4 * SLOTS_PER_WEEK + 1
            ctx = _make_context(all_pts[start_idx : idx + 1], start_utc=T0 + start_idx * INTERVAL_SECONDS, as_of_utc=orig_ts)
            req = ForecastRequest(origin_utc=orig_ts, horizon_seconds=3600, target_quantile=0.999)
            fc_m, fc_p = model.predict(ctx, req), pers.predict(ctx, req)
            actual = all_pts[idx + 12].load_kw
            assert fc_m is not None and fc_p is not None and actual is not None
            if fc_m.predicted_kw >= actual:
                covered += 1
            model_losses.append(pinball_loss(fc_m.predicted_kw, actual, quantile=0.999))
            pers_losses.append(pinball_loss(fc_p.predicted_kw, actual, quantile=0.999))
        self.assertGreaterEqual(covered / len(model_losses), 0.985)
        self.assertLess(sum(model_losses), sum(pers_losses))

    def test_zero_lookahead_and_input_validation(self) -> None:
        n_steps = 2 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        base_pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1) for i in range(n_steps))
        future_pts = base_pts + tuple(
            HistoryPoint(origin + (j + 1) * INTERVAL_SECONDS, 99_999.0, 1) for j in range(24)
        )
        model = FourierHarmonicForecaster(n_weeks=2)
        loader_a = InMemoryContextLoader((InMemorySeriesData(NZ_SERIES, "UTC", points=base_pts),))
        loader_b = InMemoryContextLoader((InMemorySeriesData(NZ_SERIES, "UTC", points=future_pts),))
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        fc_a = model.predict(loader_a.load_context(NZ_SERIES, origin, model.spec.history), req)
        fc_b = model.predict(loader_b.load_context(NZ_SERIES, origin, model.spec.history), req)
        self.assertEqual(fc_a, fc_b)

        ctx = _make_context(base_pts, start_utc=T0, as_of_utc=origin)
        with self.assertRaises(ValueError):
            model.predict(ctx, ForecastRequest(origin_utc=origin - INTERVAL_SECONDS))
        with self.assertRaises(TypeError):
            model.predict("bad", req)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            model.predict(ctx, "bad")  # type: ignore[arg-type]

    def test_config_validation_codec_registry_and_latency(self) -> None:
        bad_configs: tuple[dict[str, object], ...] = (
            {"n_weeks": 0},
            {"n_weeks": True},
            {"diurnal_harmonics": -1},
            {"diurnal_harmonics": 145},
            {"weekly_harmonics": -1},
            {"weekly_harmonics": 1009},
            {"phi": -0.01},
            {"phi": 1.0},
            {"phi": math.nan},
            {"max_staleness_seconds": 100},
            {"max_missing_fraction": -0.1},
            {"max_missing_fraction": 1.0},
            {"residual_stride_seconds": 0},
            {"residual_half_life_days": 0.0},
            {"min_residual_samples": 0},
            {"tail_threshold_quantile": 0.5},
            {"tail_threshold_quantile": 1.0},
            {"normalize_by_active_entities": 1},
            {"unknown_param": 42},
        )
        for kwargs in bad_configs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    FourierHarmonicForecaster(None, **kwargs)

        with self.assertRaises(TypeError):
            FourierHarmonicForecaster(config="invalid")  # type: ignore[arg-type]

        cfg = FourierHarmonicConfig(
            n_weeks=2,
            diurnal_harmonics=6,
            weekly_harmonics=3,
            phi=0.88,
            max_staleness_seconds=1800,
            max_missing_fraction=0.1,
            residual_stride_seconds=900,
            residual_half_life_days=7.0,
            min_residual_samples=16,
            tail_threshold_quantile=0.92,
            normalize_by_active_entities=False,
        )
        model = FourierHarmonicForecaster(config=cfg)
        codec = FourierHarmonicCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        raw = codec.serialize(model)
        parsed = json.loads(raw.decode("utf-8"))
        self.assertEqual(parsed["format_version"], codec.format_version)
        self.assertEqual(parsed["config"], cfg.to_dict())

        reg = ForecasterRegistry()
        reg.register_codec(codec)
        store = InMemoryForecasterStore(reg)
        manifest = store.save(model, ArtifactProvenance("fh-1", (NZ_SERIES,), T0, 3600, 0.999, T0))
        loaded = store.load("fh-1").forecaster
        assert isinstance(loaded, FourierHarmonicForecaster)
        self.assertEqual(loaded.config, cfg)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        bad_manifest = ArtifactManifest(
            manifest.artifact_id,
            manifest.model_name,
            manifest.model_version,
            "999",
            manifest.series,
            manifest.trained_as_of_utc,
            manifest.horizon_seconds,
            manifest.target_quantile,
            HistorySpec(manifest.history.lookback_seconds),
            manifest.created_utc,
            manifest.payload_sha256,
            manifest.payload_bytes,
        )
        with self.assertRaises(ValueError):
            codec.deserialize(raw, bad_manifest)
        for bad_payload in (
            b"not-json",
            b"[]",
            json.dumps({"format_version": "2", "config": cfg.to_dict()}).encode("utf-8"),
            json.dumps({"format_version": "1", "config": {}}).encode("utf-8"),
            json.dumps({"format_version": "1", "config": {**cfg.to_dict(), "extra": 1}}).encode("utf-8"),
        ):
            with self.assertRaises(ValueError):
                codec.deserialize(bad_payload, manifest)

        created = default_registry().create("fourier_harmonic", {"phi": 0.9, "n_weeks": 2})
        assert isinstance(created, FourierHarmonicForecaster)
        self.assertEqual(created.config.phi, 0.9)
        self.assertEqual(created.config.n_weeks, 2)

        n_steps = 4 * SLOTS_PER_WEEK
        origin = T0 + (n_steps - 1) * INTERVAL_SECONDS
        pts = tuple(HistoryPoint(T0 + i * INTERVAL_SECONDS, _harmonic_signal(i), 1) for i in range(n_steps))
        ctx = _make_context(pts, start_utc=T0, as_of_utc=origin)
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        fast = FourierHarmonicForecaster(normalize_by_active_entities=False)
        self.assertIsNotNone(fast.predict(ctx, req))
        samples_ms: list[float] = []
        for _ in range(20):
            t_start = time.perf_counter()
            fc = fast.predict(ctx, req)
            samples_ms.append((time.perf_counter() - t_start) * 1000.0)
            self.assertIsNotNone(fc)
        self.assertLess(sorted(samples_ms)[len(samples_ms) // 2], 15.0)


if __name__ == "__main__":
    unittest.main()
