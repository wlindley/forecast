"""Boundary, reproducibility, and statistical-fidelity tests for `backtesting.monte_carlo`."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from backtesting.monte_carlo import (
    EmpiricalCopulaGenerator,
    FittedSeriesDistribution,
    MstlBlockBootstrapGenerator,
    SyntheticGeneratorRegistry,
    SyntheticSeriesGenerator,
    apply_stress,
    default_generator_registry,
)
from backtesting.specs import PACIFIC_TZ_NAME, StressConfig
from forecast_data import INTERVAL_SECONDS
from forecasting import (
    ForecastRequest,
    HistoryPoint,
    HistorySpec,
    InMemoryContextLoader,
    PersistenceForecaster,
    SeriesHistory,
    SeriesRef,
)

T0 = int(datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc).timestamp())  # Monday 00:00Z
DAY = 86_400
SERIES = SeriesRef("nz_emi", "network", "VECTOR")


def _make_load_history(
    days: int,
    *,
    tz_name: str = PACIFIC_TZ_NAME,
    seed: int = 7,
    none_indices: frozenset[int] = frozenset(),
    omit_indices: frozenset[int] = frozenset(),
    constant_kw: float | None = None,
) -> SeriesHistory:
    n = days * 288
    zone = ZoneInfo(tz_name)
    rng = np.random.default_rng(seed)
    eps = rng.standard_t(df=4, size=n) * 1.5
    ar = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        ar[i] = 0.85 * ar[i - 1] + eps[i]
    points: list[HistoryPoint] = []
    for i in range(n):
        if i in omit_indices:
            continue
        ts = T0 + i * INTERVAL_SECONDS
        if i in none_indices:
            points.append(HistoryPoint(ts, None, 0))
            continue
        if constant_kw is not None:
            val = constant_kw
        else:
            local = datetime.fromtimestamp(ts, tz=zone)
            slot = local.hour * 12 + local.minute // 5
            is_wknd = 1.0 if local.weekday() >= 5 else 0.0
            diurnal = 25.0 * np.sin(2.0 * np.pi * (slot - 96) / 288.0) + 6.0 * np.cos(4.0 * np.pi * slot / 288.0)
            weekly = -10.0 * is_wknd + 4.0 * np.cos(2.0 * np.pi * (local.weekday() * 288 + slot) / 2016.0)
            val = float(100.0 + diurnal + weekly + ar[i])
        points.append(HistoryPoint(ts, val, 1))
    return SeriesHistory(SERIES, T0, T0 + (n - 1) * INTERVAL_SECONDS, tuple(points))


def _diurnal_profile(points: tuple[HistoryPoint, ...], tz_name: str) -> np.ndarray:
    zone = ZoneInfo(tz_name)
    sums = np.zeros(288, dtype=np.float64)
    counts = np.zeros(288, dtype=np.int64)
    for pt in points:
        if pt.load_kw is None:
            continue
        local = datetime.fromtimestamp(pt.timestamp_utc, tz=zone)
        slot = local.hour * 12 + local.minute // 5
        sums[slot] += pt.load_kw
        counts[slot] += 1
    return sums / np.maximum(counts, 1)


def _lag1_autocorr(values: np.ndarray) -> float:
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def _residual_lag1_autocorr(points: tuple[HistoryPoint, ...], tz_name: str) -> float:
    zone = ZoneInfo(tz_name)
    profile = _diurnal_profile(points, tz_name)
    resids = np.array(
        [
            pt.load_kw - profile[datetime.fromtimestamp(pt.timestamp_utc, tz=zone).hour * 12 + datetime.fromtimestamp(pt.timestamp_utc, tz=zone).minute // 5]
            for pt in points
            if pt.load_kw is not None
        ],
        dtype=np.float64,
    )
    return _lag1_autocorr(resids)


class FittedDistributionValidationTest(unittest.TestCase):
    def test_valid_distribution_and_invalid_boundaries(self) -> None:
        dist = FittedSeriesDistribution(
            series=SERIES,
            timezone=PACIFIC_TZ_NAME,
            generator_name="mstl_block_bootstrap",
            calibration_start_utc=T0,
            calibration_as_of_utc=T0 + DAY - INTERVAL_SECONDS,
            valid_point_count=288,
            state=("opaque",),
        )
        self.assertEqual(dist.calibration_duration_seconds, DAY)

        for bad in (
            dict(series="bad", timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone="Mars/Olympus", generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="Bad-Name", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0 + 1, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0 + 600, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=0, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=True, state=1),
            dict(series=SERIES, timezone=PACIFIC_TZ_NAME, generator_name="gen_a", calibration_start_utc=T0, calibration_as_of_utc=T0 + 300, valid_point_count=1, state=None),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    FittedSeriesDistribution(**bad)  # type: ignore[arg-type]

        self.assertTrue(hasattr(SyntheticSeriesGenerator, "fit"))
        self.assertTrue(hasattr(SyntheticSeriesGenerator, "sample"))


class ApplyStressTest(unittest.TestCase):
    def test_scaling_tail_boost_level_shift_and_missingness_modes(self) -> None:
        rng = np.random.default_rng(11)
        baseline = np.full(2000, 100.0, dtype=np.float64)
        deviations = rng.normal(0.0, 5.0, size=2000)
        values = baseline + deviations

        shifted, mask_none = apply_stress(values, baseline, StressConfig(level_shift_kw=12.5), np.random.default_rng(1))
        self.assertAlmostEqual(float(np.mean(shifted - values)), 12.5, places=6)
        self.assertEqual(int(mask_none.sum()), 0)

        scaled, _ = apply_stress(values, baseline, StressConfig(residual_scale=2.0), np.random.default_rng(1))
        self.assertAlmostEqual(float(np.std(scaled - baseline)), 2.0 * float(np.std(deviations)), places=6)

        boosted, _ = apply_stress(values, baseline, StressConfig(upper_tail_boost=2.5), np.random.default_rng(1))
        self.assertGreater(float(np.quantile(boosted, 0.99)), float(np.quantile(values, 0.99)))
        self.assertGreater(float(np.max(boosted)), float(np.max(values)))
        self.assertTrue(np.allclose(boosted[deviations <= 0.0], values[deviations <= 0.0]))

        _, iid_mask = apply_stress(values, baseline, StressConfig(missingness_rate=0.15, outage_block_steps=0), np.random.default_rng(7))
        self.assertGreater(float(iid_mask.mean()), 0.10)
        self.assertLess(float(iid_mask.mean()), 0.20)

        _, blk_mask = apply_stress(values, baseline, StressConfig(missingness_rate=0.15, outage_block_steps=12), np.random.default_rng(7))
        self.assertGreater(float(blk_mask.mean()), 0.05)
        self.assertLess(float(blk_mask.mean()), 0.30)
        runs = np.diff(np.concatenate(([0], blk_mask.astype(np.int64), [0])))
        lengths = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
        self.assertTrue(lengths.size > 0 and int(np.max(lengths)) >= 12)

        s1, m1 = apply_stress(values, baseline, StressConfig(missingness_rate=0.1, outage_block_steps=6), np.random.default_rng(99))
        s2, m2 = apply_stress(values, baseline, StressConfig(missingness_rate=0.1, outage_block_steps=6), np.random.default_rng(99))
        self.assertTrue(np.array_equal(s1, s2))
        self.assertTrue(np.array_equal(m1, m2))

    def test_apply_stress_rejects_invalid_inputs(self) -> None:
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        rng = np.random.default_rng(0)
        for bad_args in (
            (arr, arr, "not-stress", rng),
            (arr, arr, StressConfig(), "not-rng"),
            (arr, np.array([1.0, 2.0]), StressConfig(), rng),
            (arr.reshape(1, 3), arr.reshape(1, 3), StressConfig(), rng),
            (np.array([1.0, float("nan"), 3.0]), arr, StressConfig(), rng),
            (arr, np.array([1.0, float("inf"), 3.0]), StressConfig(), rng),
        ):
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(ValueError):
                    apply_stress(*bad_args)


class MstlBlockBootstrapGeneratorTest(unittest.TestCase):
    def test_reproducibility_fidelity_and_loader_integration(self) -> None:
        history = _make_load_history(15)
        gen = MstlBlockBootstrapGenerator()
        self.assertEqual(gen.name, "mstl_block_bootstrap")
        dist = gen.fit(history, PACIFIC_TZ_NAME)
        self.assertEqual(dist.generator_name, "mstl_block_bootstrap")
        self.assertEqual(dist.valid_point_count, 15 * 288)

        sample_start = T0 + 20 * DAY
        syn_a = gen.sample(dist, start_utc=sample_start, duration_seconds=15 * DAY, seed=42)
        syn_b = gen.sample(dist, start_utc=sample_start, duration_seconds=15 * DAY, seed=42)
        syn_c = gen.sample(dist, start_utc=sample_start, duration_seconds=15 * DAY, seed=43)
        self.assertEqual(syn_a, syn_b)
        self.assertNotEqual(syn_a, syn_c)
        self.assertEqual(len(syn_a.points), 15 * 288)
        self.assertTrue(all(pt.active_entities == 1 and pt.load_kw is not None for pt in syn_a.points))

        real_vals = np.array([pt.load_kw for pt in history.points if pt.load_kw is not None], dtype=np.float64)
        syn_vals = np.array([pt.load_kw for pt in syn_a.points if pt.load_kw is not None], dtype=np.float64)
        diurnal_corr = float(np.corrcoef(_diurnal_profile(history.points, PACIFIC_TZ_NAME), _diurnal_profile(syn_a.points, PACIFIC_TZ_NAME))[0, 1])
        self.assertGreater(diurnal_corr, 0.90)
        self.assertGreater(_lag1_autocorr(syn_vals), 0.90)
        self.assertGreater(_residual_lag1_autocorr(syn_a.points, PACIFIC_TZ_NAME), 0.50)
        self.assertAlmostEqual(float(np.quantile(syn_vals, 0.95)), float(np.quantile(real_vals, 0.95)), delta=8.0)
        self.assertAlmostEqual(float(np.quantile(syn_vals, 0.99)), float(np.quantile(real_vals, 0.99)), delta=10.0)

        loader = InMemoryContextLoader([syn_a])
        origin = sample_start + DAY
        ctx = loader.load_context(SERIES, origin, HistorySpec(lookback_seconds=3600))
        self.assertEqual(ctx.target.as_of_utc, origin)
        self.assertEqual(ctx.target.points[-1].timestamp_utc, origin)
        forecast = PersistenceForecaster().predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600))
        self.assertEqual(forecast.predicted_kw, ctx.target.latest_valid.load_kw)  # type: ignore[union-attr]

    def test_short_history_missing_gaps_constant_and_stress_modes(self) -> None:
        gen = MstlBlockBootstrapGenerator()
        gapped = _make_load_history(3, none_indices=frozenset(range(50, 75)), omit_indices=frozenset(range(300, 320)))
        before_points = gapped.points
        dist_3d = gen.fit(gapped, PACIFIC_TZ_NAME)
        self.assertEqual(gapped.points, before_points)
        self.assertEqual(dist_3d.valid_point_count, 3 * 288 - 45)
        long_syn = gen.sample(dist_3d, start_utc=T0, duration_seconds=5 * DAY, seed=10)
        self.assertEqual(len(long_syn.points), 5 * 288)
        diurnal_corr = float(np.corrcoef(_diurnal_profile(gapped.points, PACIFIC_TZ_NAME), _diurnal_profile(long_syn.points, PACIFIC_TZ_NAME))[0, 1])
        self.assertGreater(diurnal_corr, 0.85)

        dist_1d = gen.fit(_make_load_history(1), PACIFIC_TZ_NAME)
        self.assertEqual(len(gen.sample(dist_1d, start_utc=T0, duration_seconds=DAY, seed=2).points), 288)

        dist_const = gen.fit(_make_load_history(3, constant_kw=50.0), PACIFIC_TZ_NAME)
        syn_const = gen.sample(dist_const, start_utc=T0, duration_seconds=DAY, seed=3)
        self.assertTrue(all(pt.load_kw is not None and abs(pt.load_kw - 50.0) < 1e-9 for pt in syn_const.points))

        stressed = gen.sample(
            dist_3d,
            start_utc=T0,
            duration_seconds=3 * DAY,
            seed=5,
            stress=StressConfig(level_shift_kw=15.0, missingness_rate=0.1, outage_block_steps=6),
        )
        missing_pts = [pt for pt in stressed.points if pt.load_kw is None]
        self.assertGreater(len(missing_pts), 0)
        self.assertTrue(all(pt.active_entities == 0 for pt in missing_pts))
        loader = InMemoryContextLoader([stressed])
        self.assertEqual(loader.load_context(SERIES, T0 + DAY, HistorySpec(lookback_seconds=3600)).as_of_utc, T0 + DAY)

    def test_mstl_validation_and_error_guards(self) -> None:
        gen = MstlBlockBootstrapGenerator()
        with self.assertRaises(ValueError):
            MstlBlockBootstrapGenerator(min_block_length=20, max_block_length=10)
        short = SeriesHistory(SERIES, T0, T0 + 286 * INTERVAL_SECONDS, tuple(HistoryPoint(T0 + i * 300, 10.0, 1) for i in range(287)))
        with self.assertRaises(ValueError):
            gen.fit(short, PACIFIC_TZ_NAME)
        dist = gen.fit(_make_load_history(3), PACIFIC_TZ_NAME)
        wrong_dist = FittedSeriesDistribution(SERIES, PACIFIC_TZ_NAME, "empirical_copula", T0, T0 + DAY, 288, state=1)
        bad_state = FittedSeriesDistribution(SERIES, PACIFIC_TZ_NAME, "mstl_block_bootstrap", T0, T0 + DAY, 288, state=1)
        with self.assertRaises(ValueError):
            gen.fit("not-a-history", PACIFIC_TZ_NAME)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gen.fit(_make_load_history(3), "Invalid/Zone")
        for bad_kwargs in (
            dict(dist="not-dist", start_utc=T0, duration_seconds=DAY, seed=0),
            dict(dist=wrong_dist, start_utc=T0, duration_seconds=DAY, seed=0),
            dict(dist=bad_state, start_utc=T0, duration_seconds=DAY, seed=0),
            dict(dist=dist, start_utc=T0 + 1, duration_seconds=DAY, seed=0),
            dict(dist=dist, start_utc=T0, duration_seconds=0, seed=0),
            dict(dist=dist, start_utc=T0, duration_seconds=DAY, seed=-1),
            dict(dist=dist, start_utc=T0, duration_seconds=DAY, seed=True),
            dict(dist=dist, start_utc=T0, duration_seconds=DAY, seed=0, stress="bad"),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    gen.sample(**bad_kwargs)  # type: ignore[arg-type]


class EmpiricalCopulaGeneratorTest(unittest.TestCase):
    def test_reproducibility_fidelity_weekend_separation_and_loader_integration(self) -> None:
        history = _make_load_history(15)
        gen = EmpiricalCopulaGenerator()
        self.assertEqual(gen.name, "empirical_copula")
        dist = gen.fit(history, PACIFIC_TZ_NAME)
        self.assertEqual(dist.generator_name, "empirical_copula")
        self.assertEqual(dist.valid_point_count, 15 * 288)

        sample_start = T0 + 20 * DAY
        syn_a = gen.sample(dist, start_utc=sample_start, duration_seconds=15 * DAY, seed=42)
        syn_b = gen.sample(dist, start_utc=sample_start, duration_seconds=15 * DAY, seed=42)
        syn_c = gen.sample(dist, start_utc=sample_start, duration_seconds=15 * DAY, seed=43)
        self.assertEqual(syn_a, syn_b)
        self.assertNotEqual(syn_a, syn_c)
        self.assertEqual(len(syn_a.points), 15 * 288)

        real_vals = np.array([pt.load_kw for pt in history.points if pt.load_kw is not None], dtype=np.float64)
        syn_vals = np.array([pt.load_kw for pt in syn_a.points if pt.load_kw is not None], dtype=np.float64)
        diurnal_corr = float(
            np.corrcoef(_diurnal_profile(history.points, PACIFIC_TZ_NAME), _diurnal_profile(syn_a.points, PACIFIC_TZ_NAME))[0, 1]
        )
        self.assertGreater(diurnal_corr, 0.90)
        self.assertGreater(_lag1_autocorr(syn_vals), 0.90)
        self.assertGreater(_residual_lag1_autocorr(syn_a.points, PACIFIC_TZ_NAME), 0.50)
        self.assertAlmostEqual(float(np.quantile(syn_vals, 0.95)), float(np.quantile(real_vals, 0.95)), delta=8.0)
        self.assertAlmostEqual(float(np.quantile(syn_vals, 0.99)), float(np.quantile(real_vals, 0.99)), delta=10.0)

        # Verify weekend shift (-10 kW in fixture) is preserved.
        zone = ZoneInfo(PACIFIC_TZ_NAME)
        wkday = [pt.load_kw for pt in syn_a.points if pt.load_kw is not None and datetime.fromtimestamp(pt.timestamp_utc, tz=zone).weekday() < 5]
        wkend = [pt.load_kw for pt in syn_a.points if pt.load_kw is not None and datetime.fromtimestamp(pt.timestamp_utc, tz=zone).weekday() >= 5]
        self.assertGreater(float(np.mean(wkday)) - float(np.mean(wkend)), 4.0)

        loader = InMemoryContextLoader([syn_a])
        origin = sample_start + DAY
        ctx = loader.load_context(SERIES, origin, HistorySpec(lookback_seconds=3600))
        self.assertEqual(ctx.target.as_of_utc, origin)
        forecast = PersistenceForecaster().predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600))
        self.assertEqual(forecast.predicted_kw, ctx.target.latest_valid.load_kw)  # type: ignore[union-attr]

    def test_short_weekday_only_history_missing_gaps_constant_and_stress(self) -> None:
        gen = EmpiricalCopulaGenerator()
        gapped = _make_load_history(3, none_indices=frozenset(range(20, 40)))
        before_points = gapped.points
        dist_3d = gen.fit(gapped, PACIFIC_TZ_NAME)
        self.assertEqual(gapped.points, before_points)
        # Sampling 7 days crosses a weekend even though calibration only saw Mon-Wed.
        syn_week = gen.sample(dist_3d, start_utc=T0, duration_seconds=7 * DAY, seed=17)
        self.assertEqual(len(syn_week.points), 7 * 288)
        diurnal_corr = float(
            np.corrcoef(_diurnal_profile(gapped.points, PACIFIC_TZ_NAME), _diurnal_profile(syn_week.points, PACIFIC_TZ_NAME))[0, 1]
        )
        self.assertGreater(diurnal_corr, 0.85)

        dist_const = gen.fit(_make_load_history(3, constant_kw=42.0), PACIFIC_TZ_NAME)
        syn_const = gen.sample(dist_const, start_utc=T0, duration_seconds=DAY, seed=5)
        self.assertTrue(all(pt.load_kw is not None and abs(pt.load_kw - 42.0) < 1e-9 for pt in syn_const.points))

        dist_1d = EmpiricalCopulaGenerator(ar_order=1).fit(_make_load_history(1), PACIFIC_TZ_NAME)
        self.assertEqual(len(EmpiricalCopulaGenerator(ar_order=1).sample(dist_1d, start_utc=T0, duration_seconds=DAY, seed=4).points), 288)
        dist_ar1 = EmpiricalCopulaGenerator(ar_order=1).fit(_make_load_history(3), PACIFIC_TZ_NAME)
        self.assertEqual(len(EmpiricalCopulaGenerator(ar_order=1).sample(dist_ar1, start_utc=T0, duration_seconds=DAY, seed=4).points), 288)

        base_syn = gen.sample(dist_3d, start_utc=T0, duration_seconds=3 * DAY, seed=9)
        stressed = gen.sample(
            dist_3d,
            start_utc=T0,
            duration_seconds=3 * DAY,
            seed=9,
            stress=StressConfig(residual_scale=1.5, upper_tail_boost=2.0, level_shift_kw=20.0, missingness_rate=0.1, outage_block_steps=0),
        )
        base_vals = np.array([pt.load_kw for pt in base_syn.points if pt.load_kw is not None], dtype=np.float64)
        st_vals = np.array([pt.load_kw for pt in stressed.points if pt.load_kw is not None], dtype=np.float64)
        self.assertGreater(float(np.mean(st_vals)), float(np.mean(base_vals)) + 15.0)
        self.assertGreater(len(stressed.points) - len(st_vals), 0)
        loader = InMemoryContextLoader([stressed])
        self.assertEqual(loader.load_context(SERIES, T0 + DAY, HistorySpec(lookback_seconds=3600)).as_of_utc, T0 + DAY)

    def test_copula_validation_and_error_guards(self) -> None:
        with self.assertRaises(ValueError):
            EmpiricalCopulaGenerator(ar_order=0)
        with self.assertRaises(ValueError):
            EmpiricalCopulaGenerator(ar_order=True)
        gen = EmpiricalCopulaGenerator()
        short = SeriesHistory(SERIES, T0, T0 + 286 * INTERVAL_SECONDS, tuple(HistoryPoint(T0 + i * 300, 10.0, 1) for i in range(287)))
        with self.assertRaises(ValueError):
            gen.fit(short, PACIFIC_TZ_NAME)
        mstl_dist = MstlBlockBootstrapGenerator().fit(_make_load_history(3), PACIFIC_TZ_NAME)
        bad_state = FittedSeriesDistribution(SERIES, PACIFIC_TZ_NAME, "empirical_copula", T0, T0 + DAY, 288, state=1)
        with self.assertRaises(ValueError):
            gen.sample(mstl_dist, start_utc=T0, duration_seconds=DAY, seed=1)
        with self.assertRaises(ValueError):
            gen.sample(bad_state, start_utc=T0, duration_seconds=DAY, seed=1)
        copula_dist = gen.fit(_make_load_history(3), PACIFIC_TZ_NAME)
        with self.assertRaises(ValueError):
            gen.sample(copula_dist, start_utc=T0, duration_seconds=DAY, seed=False)
        with self.assertRaises(ValueError):
            gen.sample(copula_dist, start_utc=T0, duration_seconds=DAY, seed=-5)


class SyntheticGeneratorRegistryTest(unittest.TestCase):
    def test_default_registry_and_error_guards(self) -> None:
        reg = default_generator_registry()
        self.assertEqual(reg.names, ("mstl_block_bootstrap", "empirical_copula"))
        self.assertIsInstance(reg.get("mstl_block_bootstrap"), MstlBlockBootstrapGenerator)
        self.assertIsInstance(reg.get("empirical_copula"), EmpiricalCopulaGenerator)

        with self.assertRaises(ValueError):
            reg.register(MstlBlockBootstrapGenerator())
        with self.assertRaises(KeyError):
            reg.get("unknown_generator")
        with self.assertRaises(TypeError):
            reg.register("not-a-generator")  # type: ignore[arg-type]

        custom = SyntheticGeneratorRegistry()
        self.assertEqual(custom.names, ())
        custom.register(EmpiricalCopulaGenerator())
        self.assertEqual(custom.names, ("empirical_copula",))


if __name__ == "__main__":
    unittest.main()
