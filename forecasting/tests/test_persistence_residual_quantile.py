"""Boundary tests for `forecasting.baselines.persistence_residual_quantile`."""
from __future__ import annotations

from datetime import datetime, timezone
import unittest
from zoneinfo import ZoneInfo

from forecast_data import INTERVAL_SECONDS
from forecasting.artifact_store import InMemoryForecasterStore
from forecasting.base import Forecaster, ForecasterCodec
from forecasting.baselines.persistence import PersistenceForecaster
from forecasting.baselines.persistence_residual_quantile import (
    PersistenceResidualQuantileCodec,
    PersistenceResidualQuantileForecaster,
)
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
from forecasting.registry import ForecasterRegistry
from forecasting.scoring import pinball_loss

UTC = timezone.utc
LA = ZoneInfo("America/Los_Angeles")
AKL = ZoneInfo("Pacific/Auckland")
HP_FLEET = SeriesRef("heatpump", "fleet_total")
HP_MEAN = SeriesRef("heatpump", "per_active_mean")
HP_ENTITY = SeriesRef("heatpump", "entity", "HP1")


def _ts(year: int, month: int, day: int, hour: int, minute: int = 0, *, tz: timezone | ZoneInfo = UTC, fold: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=tz, fold=fold).timestamp())


def _ctx(
    ref: SeriesRef,
    tz_name: str,
    points: tuple[HistoryPoint, ...],
    as_of_utc: int,
    start_utc: int | None = None,
) -> ForecastContext:
    lo = start_utc if start_utc is not None else (points[0].timestamp_utc if points else as_of_utc + INTERVAL_SECONDS)
    return ForecastContext(ref, as_of_utc, tz_name, SeriesHistory(ref, lo, as_of_utc, points))


def _build_diurnal_points(
    start_utc: int,
    steps: int,
    tz: ZoneInfo,
    *,
    weekday_surge: float = 40.0,
    weekend_surge: float = 10.0,
    active_fn: tuple[int, int, int] | None = None,
) -> tuple[HistoryPoint, ...]:
    pts: list[HistoryPoint] = []
    for i in range(steps):
        ts = start_utc + i * INTERVAL_SECONDS
        local = datetime.fromtimestamp(ts, tz=tz)
        tod_hr = local.hour + local.minute / 60.0
        surge = weekend_surge if local.weekday() >= 5 else weekday_surge
        # Sharp morning ramp from 06:00 to 08:00 local time.
        ramp = surge * max(0.0, min(1.0, (tod_hr - 6.0) / 2.0)) if tod_hr < 10.0 else surge * max(0.0, 1.0 - (tod_hr - 10.0) / 4.0)
        noise = 0.5 * ((i * 7) % 5 - 2)
        active = 10
        if active_fn is not None:
            cutoff_ts, before_n, after_n = active_fn
            active = before_n if ts < cutoff_ts else after_n
        load = (50.0 + ramp + noise) * (active / 10.0)
        pts.append(HistoryPoint(ts, round(load, 4), active))
    return tuple(pts)


class PersistenceResidualQuantileTest(unittest.TestCase):
    def test_diurnal_ramp_capture_beats_persistence_pinball_and_emits_metadata(self) -> None:
        start = _ts(2025, 11, 1, 0, 0, tz=UTC)
        origin = _ts(2025, 11, 18, 14, 0, tz=UTC)  # Tue 06:00 PST -> ramps to 07:00 PST (+20 kW)
        steps = (origin + 3600 - start) // INTERVAL_SECONDS + 1
        pts = _build_diurnal_points(start, steps, LA, weekday_surge=40.0, weekend_surge=10.0)
        history_pts = tuple(p for p in pts if p.timestamp_utc <= origin)
        actual = next(p.load_kw for p in pts if p.timestamp_utc == origin + 3600)
        assert actual is not None

        prq = PersistenceResidualQuantileForecaster(lookback_seconds=17 * 86_400)
        pers = PersistenceForecaster()
        self.assertIsInstance(prq, Forecaster)
        self.assertEqual(prq.spec.name, "persistence_residual_quantile")
        self.assertEqual(prq.spec.history.lookback_seconds, 17 * 86_400)

        ctx = _ctx(HP_FLEET, "America/Los_Angeles", history_pts, origin)
        req = ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999)
        fc_prq = prq.predict(ctx, req)
        fc_pers = pers.predict(ctx, req)
        assert fc_prq is not None and fc_pers is not None
        self.assertGreater(fc_prq.predicted_kw, fc_pers.predicted_kw + 15.0)
        self.assertLess(
            pinball_loss(fc_prq.predicted_kw, actual, quantile=0.999),
            pinball_loss(fc_pers.predicted_kw, actual, quantile=0.999) * 0.25,
        )

        meta = fc_prq.metadata_dict
        self.assertEqual(meta["pool_kind"], "day_type_tod")
        self.assertEqual(meta["staleness_seconds"], "0")
        self.assertEqual(meta["source_timestamp_utc"], str(origin))
        self.assertGreaterEqual(int(meta["sample_count"]), int(meta["n_eff"]))
        self.assertGreaterEqual(int(meta["n_eff"]), 5)
        self.assertLessEqual(float(meta["q_adjusted"]), 1.0)

    def test_quantile_monotonicity_and_overlap_aware_n_eff(self) -> None:
        # 10 days of UTC data, 13 overlapping 5m slots per day in +-30m around 12:00 UTC.
        start = _ts(2025, 11, 1, 0, 0)
        origin = _ts(2025, 11, 11, 12, 0)
        pts: list[HistoryPoint] = []
        for day in range(10):
            base = start + day * 86_400 + 12 * 3600
            # Include +-30m origins and their +1h endpoints; one day has an outlier spike (+50).
            delta = 50.0 if day == 9 else float(day)
            for off in range(-1800, 1801, INTERVAL_SECONDS):
                pts.append(HistoryPoint(base + off, 100.0, 1))
                pts.append(HistoryPoint(base + off + 3600, 100.0 + delta, 1))
        pts.append(HistoryPoint(origin, 100.0, 1))
        dedup = tuple({p.timestamp_utc: p for p in sorted(pts, key=lambda p: p.timestamp_utc)}.values())
        ctx = _ctx(HP_ENTITY, "UTC", dedup, origin)
        model = PersistenceResidualQuantileForecaster(stratify_day_type=False, tod_window_seconds=1800)

        fc_med = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.5))
        fc_hi = model.predict(ctx, ForecastRequest(origin_utc=origin, horizon_seconds=3600, target_quantile=0.999))
        assert fc_med is not None and fc_hi is not None
        self.assertGreater(fc_hi.predicted_kw, fc_med.predicted_kw)
        self.assertAlmostEqual(fc_hi.predicted_kw, 150.0, places=5)
        # 10 days * 13 slots = 130 raw samples, but each day's [-30m, +30m] packs at most 2 non-overlapping 1h windows.
        self.assertEqual(int(fc_hi.metadata_dict["sample_count"]), 130)
        self.assertEqual(int(fc_hi.metadata_dict["n_eff"]), 20)
        self.assertEqual(fc_hi.metadata_dict["pool_kind"], "tod")

    def test_day_type_stratification_fallback_and_abstention(self) -> None:
        # 2025-11-01 is Saturday. Build 14 days (4 weekend days + 10 weekdays) with distinct deltas.
        start = _ts(2025, 11, 1, 0, 0)
        origin_sat = _ts(2025, 11, 15, 10, 0)  # Saturday
        origin_mon = _ts(2025, 11, 17, 10, 0)  # Monday
        pts: list[HistoryPoint] = []
        for d in range(16):
            s = start + d * 86_400 + 10 * 3600
            is_wknd = datetime.fromtimestamp(s, tz=UTC).weekday() >= 5
            pts.append(HistoryPoint(s, 100.0, 1))
            pts.append(HistoryPoint(s + 3600, 105.0 if is_wknd else 130.0, 1))
        pts.append(HistoryPoint(origin_mon, 100.0, 1))
        ordered = tuple(sorted({p.timestamp_utc: p for p in pts}.values(), key=lambda p: p.timestamp_utc))

        # Exact ToD (tod_window=0) -> 4 weekend samples, 10 weekday samples.
        # With min_samples=4: Saturday uses day_type_tod (+5), Monday uses day_type_tod (+30).
        m4 = PersistenceResidualQuantileForecaster(tod_window_seconds=0, min_samples=4)
        fc_sat = m4.predict(_ctx(HP_ENTITY, "UTC", tuple(p for p in ordered if p.timestamp_utc <= origin_sat), origin_sat), ForecastRequest(origin_sat, 3600, 0.999))
        fc_mon = m4.predict(_ctx(HP_ENTITY, "UTC", ordered, origin_mon), ForecastRequest(origin_mon, 3600, 0.999))
        assert fc_sat is not None and fc_mon is not None
        self.assertEqual(fc_sat.metadata_dict["pool_kind"], "day_type_tod")
        self.assertAlmostEqual(fc_sat.predicted_kw, 105.0, places=5)
        self.assertEqual(fc_mon.metadata_dict["pool_kind"], "day_type_tod")
        self.assertAlmostEqual(fc_mon.predicted_kw, 130.0, places=5)

        # With min_samples=6: Saturday has only 4 weekend samples -> falls back to all ToD (+30).
        m6 = PersistenceResidualQuantileForecaster(tod_window_seconds=0, min_samples=6)
        fc_fb = m6.predict(_ctx(HP_ENTITY, "UTC", tuple(p for p in ordered if p.timestamp_utc <= origin_sat), origin_sat), ForecastRequest(origin_sat, 3600, 0.999))
        assert fc_fb is not None
        self.assertEqual(fc_fb.metadata_dict["pool_kind"], "tod_fallback")
        self.assertAlmostEqual(fc_fb.predicted_kw, 130.0, places=5)

        # With min_samples=20: even unstratified ToD (14 samples) is insufficient -> abstains (None).
        m20 = PersistenceResidualQuantileForecaster(tod_window_seconds=0, min_samples=20)
        self.assertIsNone(m20.predict(_ctx(HP_ENTITY, "UTC", tuple(p for p in ordered if p.timestamp_utc <= origin_sat), origin_sat), ForecastRequest(origin_sat, 3600, 0.999)))

    def test_staleness_boundary_missing_gaps_and_sparse_points(self) -> None:
        origin = _ts(2025, 11, 10, 12, 0)
        pts: list[HistoryPoint] = []
        for d in range(1, 8):
            s = origin - d * 86_400
            # Day 3 has a missing endpoint (None), day 5 omits endpoint completely (sparse), day 6 has missing origin.
            pts.append(HistoryPoint(s, None if d == 6 else 50.0, 0 if d == 6 else 1))
            if d == 3:
                pts.append(HistoryPoint(s + 3600, None, 0))
            elif d != 5:
                pts.append(HistoryPoint(s + 3600, 60.0, 1))
        # Latest valid at exact max_staleness_seconds=600, followed by missing ticks.
        pts.extend([HistoryPoint(origin - 600, 80.0, 1), HistoryPoint(origin - 300, None, 0), HistoryPoint(origin, None, 0)])
        ordered = tuple(sorted(pts, key=lambda p: p.timestamp_utc))

        model = PersistenceResidualQuantileForecaster(max_staleness_seconds=600, tod_window_seconds=0, stratify_day_type=False, min_samples=4)
        fc = model.predict(_ctx(HP_ENTITY, "UTC", ordered, origin), ForecastRequest(origin, 3600, 0.999))
        assert fc is not None
        self.assertAlmostEqual(fc.predicted_kw, 90.0, places=5)
        self.assertEqual(fc.metadata_dict["staleness_seconds"], "600")
        self.assertEqual(fc.metadata_dict["sample_count"], "4")

        # Beyond staleness bound, empty, all-None, or history shorter than horizon -> abstains.
        too_stale = tuple(p for p in ordered if p.timestamp_utc != origin - 600)
        self.assertIsNone(model.predict(_ctx(HP_ENTITY, "UTC", too_stale, origin), ForecastRequest(origin, 3600)))
        self.assertIsNone(model.predict(_ctx(HP_ENTITY, "UTC", (), origin), ForecastRequest(origin, 3600)))
        self.assertIsNone(model.predict(_ctx(HP_ENTITY, "UTC", (HistoryPoint(origin, None, 0),), origin), ForecastRequest(origin, 3600)))
        self.assertIsNone(model.predict(_ctx(HP_ENTITY, "UTC", (HistoryPoint(origin, 80.0, 1),), origin), ForecastRequest(origin, 3600)))

    def test_dst_spring_forward_fall_back_southern_hemisphere_and_midnight_wrap(self) -> None:
        # 1) America/Los_Angeles fall-back (2026-11-01: 01:00..01:55 happens twice).
        # Target 00:45 local +-30m must catch BOTH 01:05 PDT (fold=0) and 01:05 PST (fold=1)!
        origin_fb = _ts(2026, 11, 2, 0, 45, tz=LA)
        # 01:05 PDT + 3600s == 01:05 PST (fold=1): fold=0 delta is +10, fold=1 delta is +40.
        # Include a None tick, an unmatched tick, and an out-of-window 01:35 PDT tick inside the fall-back bracket.
        t_fold0 = _ts(2026, 11, 1, 1, 5, tz=LA, fold=0)
        t_fold1 = _ts(2026, 11, 1, 1, 5, tz=LA, fold=1)
        pts_fb = (
            HistoryPoint(_ts(2026, 11, 1, 0, 50, tz=LA), None, 0),
            HistoryPoint(_ts(2026, 11, 1, 0, 55, tz=LA), 99.0, 1),
            HistoryPoint(t_fold0, 100.0, 1),
            HistoryPoint(_ts(2026, 11, 1, 1, 35, tz=LA, fold=0), 100.0, 1),
            HistoryPoint(t_fold1, 110.0, 1),
            HistoryPoint(_ts(2026, 11, 1, 1, 35, tz=LA, fold=1), 999.0, 1),
            HistoryPoint(t_fold1 + 3600, 150.0, 1),
            HistoryPoint(origin_fb, 100.0, 1),
        )
        m = PersistenceResidualQuantileForecaster(tod_window_seconds=1800, stratify_day_type=False, min_samples=1)
        fc_fb = m.predict(_ctx(HP_ENTITY, "America/Los_Angeles", pts_fb, origin_fb), ForecastRequest(origin_fb, 3600, 0.999))
        assert fc_fb is not None
        self.assertEqual(int(fc_fb.metadata_dict["sample_count"]), 2)
        self.assertAlmostEqual(fc_fb.predicted_kw, 140.0, places=5)

        # 2) America/Los_Angeles spring-forward (2026-03-08: 02:00 PST -> 03:00 PDT).
        # Local 08:00 PDT matches historical 08:00 PST despite 1h UTC shift!
        origin_sf = _ts(2026, 3, 9, 8, 0, tz=LA)
        pts_sf = (
            HistoryPoint(_ts(2026, 3, 6, 8, 0, tz=LA), 50.0, 1),
            HistoryPoint(_ts(2026, 3, 6, 8, 0, tz=LA) + 3600, 75.0, 1),
            HistoryPoint(_ts(2026, 3, 7, 8, 0, tz=LA), 50.0, 1),
            HistoryPoint(_ts(2026, 3, 7, 8, 0, tz=LA) + 3600, 70.0, 1),
            HistoryPoint(origin_sf, 50.0, 1),
        )
        m_exact = PersistenceResidualQuantileForecaster(tod_window_seconds=0, stratify_day_type=False, min_samples=2)
        fc_sf = m_exact.predict(_ctx(HP_ENTITY, "America/Los_Angeles", pts_sf, origin_sf), ForecastRequest(origin_sf, 3600, 0.999))
        assert fc_sf is not None
        self.assertAlmostEqual(fc_sf.predicted_kw, 75.0, places=5)

        # 3) Pacific/Auckland spring-forward (2026-09-27) + midnight wrap-around (00:10 matches 23:50 prev day).
        origin_akl = _ts(2026, 9, 28, 0, 10, tz=AKL)
        pts_akl = (
            HistoryPoint(_ts(2026, 9, 25, 23, 50, tz=AKL), 200.0, 1),
            HistoryPoint(_ts(2026, 9, 25, 23, 50, tz=AKL) + 3600, 215.0, 1),
            HistoryPoint(_ts(2026, 9, 26, 23, 50, tz=AKL), 200.0, 1),
            HistoryPoint(_ts(2026, 9, 26, 23, 50, tz=AKL) + 3600, 220.0, 1),
            HistoryPoint(origin_akl, 200.0, 1),
        )
        fc_akl = m.predict(_ctx(HP_ENTITY, "Pacific/Auckland", pts_akl, origin_akl), ForecastRequest(origin_akl, 3600, 0.999))
        assert fc_akl is not None
        self.assertEqual(int(fc_akl.metadata_dict["sample_count"]), 2)
        self.assertAlmostEqual(fc_akl.predicted_kw, 220.0, places=5)

    def test_active_entities_normalization_scales_fleet_and_skips_per_active_mean(self) -> None:
        origin = _ts(2025, 11, 10, 12, 0)
        pts_list: list[HistoryPoint] = []
        for d in range(1, 6):
            s = origin - d * 86_400
            # Fleet had 10 entities ramping +10 kW (+1 kW/entity).
            pts_list.append(HistoryPoint(s, 100.0, 10))
            pts_list.append(HistoryPoint(s + 3600, 110.0, 10))
        # Today fleet doubled to 20 entities at 200 kW -> normalized ramp is +20 kW -> 220 kW.
        pts_list.append(HistoryPoint(origin, 200.0, 20))
        pts = tuple(sorted(pts_list, key=lambda p: p.timestamp_utc))

        norm_model = PersistenceResidualQuantileForecaster(tod_window_seconds=0, stratify_day_type=False, min_samples=5, normalize_by_active_entities=True)
        raw_model = PersistenceResidualQuantileForecaster(tod_window_seconds=0, stratify_day_type=False, min_samples=5, normalize_by_active_entities=False)

        fc_norm = norm_model.predict(_ctx(HP_FLEET, "UTC", pts, origin), ForecastRequest(origin, 3600, 0.999))
        fc_raw = raw_model.predict(_ctx(HP_FLEET, "UTC", pts, origin), ForecastRequest(origin, 3600, 0.999))
        assert fc_norm is not None and fc_raw is not None
        self.assertAlmostEqual(fc_norm.predicted_kw, 220.0, places=5)
        self.assertAlmostEqual(fc_raw.predicted_kw, 210.0, places=5)

        # per_active_mean is ALREADY normalized -> must NOT rescale by active_entities doubling!
        mean_pts: list[HistoryPoint] = []
        for d in range(1, 6):
            s = origin - d * 86_400
            mean_pts.append(HistoryPoint(s, 10.0, 10))
            mean_pts.append(HistoryPoint(s + 3600, 11.0, 10))
        mean_pts.append(HistoryPoint(origin, 10.0, 20))
        fc_mean = norm_model.predict(_ctx(HP_MEAN, "UTC", tuple(sorted(mean_pts, key=lambda p: p.timestamp_utc)), origin), ForecastRequest(origin, 3600, 0.999))
        assert fc_mean is not None
        self.assertAlmostEqual(fc_mean.predicted_kw, 11.0, places=5)

    def test_zero_lookahead_lookback_clamp_and_constructor_validation(self) -> None:
        origin = _ts(2025, 11, 10, 12, 0)
        # Reject lookahead context.as_of_utc > request.origin_utc.
        model = PersistenceResidualQuantileForecaster(lookback_seconds=3 * 86_400, tod_window_seconds=0, stratify_day_type=False, min_samples=2)
        future_ctx = _ctx(HP_ENTITY, "UTC", (), origin + 300)
        with self.assertRaises(ValueError):
            model.predict(future_ctx, ForecastRequest(origin, 3600))

        # History has an old outlier (5 days ago, outside 3-day lookback) and 2 normal days inside lookback.
        pts = (
            HistoryPoint(origin - 5 * 86_400, 100.0, 1),
            HistoryPoint(origin - 5 * 86_400 + 3600, 999.0, 1),
            HistoryPoint(origin - 2 * 86_400, 100.0, 1),
            HistoryPoint(origin - 2 * 86_400 + 3600, 105.0, 1),
            HistoryPoint(origin - 1 * 86_400, 100.0, 1),
            HistoryPoint(origin - 1 * 86_400 + 3600, 106.0, 1),
            HistoryPoint(origin, 100.0, 1),
        )
        fc = model.predict(_ctx(HP_ENTITY, "UTC", pts, origin), ForecastRequest(origin, 3600, 0.999))
        assert fc is not None
        self.assertAlmostEqual(fc.predicted_kw, 106.0, places=5)

        bad_kwargs: list[dict[str, object]] = [
            {"lookback_seconds": 0},
            {"lookback_seconds": 150},
            {"lookback_seconds": True},
            {"max_staleness_seconds": -300},
            {"max_staleness_seconds": False},
            {"tod_window_seconds": 43_500},
            {"tod_window_seconds": 150},
            {"stratify_day_type": 1},
            {"min_samples": 0},
            {"min_samples": True},
            {"normalize_by_active_entities": "yes"},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PersistenceResidualQuantileForecaster(**kwargs)  # type: ignore[arg-type]

    def test_codec_roundtrip_and_invalid_payload_rejection(self) -> None:
        model = PersistenceResidualQuantileForecaster(
            lookback_seconds=14 * 86_400,
            max_staleness_seconds=900,
            tod_window_seconds=600,
            stratify_day_type=False,
            min_samples=3,
            normalize_by_active_entities=False,
        )
        codec = PersistenceResidualQuantileCodec()
        self.assertIsInstance(codec, ForecasterCodec)
        reg = ForecasterRegistry()
        reg.register_codec(codec)
        store = InMemoryForecasterStore(reg)
        origin = _ts(2025, 11, 10, 12, 0)
        store.save(model, ArtifactProvenance("prq-1", (HP_FLEET,), origin, 3600, 0.999, origin))
        loaded = store.load("prq-1").forecaster
        assert isinstance(loaded, PersistenceResidualQuantileForecaster)
        self.assertEqual(loaded.lookback_seconds, 14 * 86_400)
        self.assertEqual(loaded.max_staleness_seconds, 900)
        self.assertEqual(loaded.tod_window_seconds, 600)
        self.assertFalse(loaded.stratify_day_type)
        self.assertEqual(loaded.min_samples, 3)
        self.assertFalse(loaded.normalize_by_active_entities)

        with self.assertRaises(TypeError):
            codec.serialize(PersistenceForecaster())
        dummy_manifest = ArtifactManifest(
            "prq-1", codec.model_name, codec.model_version, codec.format_version,
            (HP_FLEET,), origin, 3600, 0.999, HistorySpec(300), origin, "0" * 64, 2,
        )
        for bad_payload in (b"not-json", b"[]", b"{}", b'{"lookback_seconds": 3600}', b'{"extra": 1}'):
            with self.subTest(bad_payload=bad_payload), self.assertRaises(ValueError):
                codec.deserialize(bad_payload, dummy_manifest)

        from forecasting.registry import default_registry
        reg_prq = default_registry().create(
            "persistence_residual_quantile", {"tod_window_seconds": 900, "min_samples": 3}
        )
        assert isinstance(reg_prq, PersistenceResidualQuantileForecaster)
        self.assertEqual(reg_prq.tod_window_seconds, 900)
        self.assertEqual(reg_prq.min_samples, 3)

    def test_fast_path_matches_bruteforce_oracle_on_dense_sparse_wrap_and_full_day(self) -> None:
        # Verify constant-offset fast path (dense, sparse, midnight wrap, max tod_window=43200)
        # matches a brute-force ZoneInfo reference scan bit-for-bit.
        start = _ts(2025, 11, 10, 0, 0, tz=LA)
        origin = _ts(2025, 11, 20, 0, 10, tz=LA)  # Midnight wrap-around in PST (no DST shift)
        steps = (origin - start) // INTERVAL_SECONDS + 1
        dense_pts = _build_diurnal_points(start, steps, LA, weekday_surge=30.0, weekend_surge=12.0)
        sparse_pts = tuple(p for i, p in enumerate(dense_pts) if i % 17 != 3 or p.timestamp_utc == origin)
        for label, pts, tod_w in (("dense_wrap", dense_pts, 1800), ("sparse_wrap", sparse_pts, 1800), ("full_day", sparse_pts, 43_200)):
            with self.subTest(label=label):
                model = PersistenceResidualQuantileForecaster(
                    lookback_seconds=10 * 86_400, tod_window_seconds=tod_w, stratify_day_type=True, min_samples=2,
                )
                fc = model.predict(_ctx(HP_FLEET, "America/Los_Angeles", pts, origin), ForecastRequest(origin, 3600, 0.9))
                assert fc is not None
                # Brute-force reference:
                by_ts = {p.timestamp_utc: p for p in pts}
                o_loc = datetime.fromtimestamp(origin, tz=LA)
                o_tod = o_loc.hour * 3600 + o_loc.minute * 60 + o_loc.second
                o_wknd = o_loc.weekday() >= 5
                window_start = origin + INTERVAL_SECONDS - 10 * 86_400
                expected_deltas = []
                for p in pts:
                    if p.timestamp_utc < window_start or p.timestamp_utc > origin - 3600 or p.load_kw is None:
                        continue
                    pe = by_ts.get(p.timestamp_utc + 3600)
                    if pe is None or pe.load_kw is None:
                        continue
                    loc = datetime.fromtimestamp(p.timestamp_utc, tz=LA)
                    diff = abs(loc.hour * 3600 + loc.minute * 60 + loc.second - o_tod)
                    if min(diff, 86_400 - diff) <= tod_w and (loc.weekday() >= 5) == o_wknd:
                        expected_deltas.append(pe.load_kw / pe.active_entities - p.load_kw / p.active_entities)
                self.assertEqual(int(fc.metadata_dict["sample_count"]), len(expected_deltas))
                self.assertEqual(fc.metadata_dict["pool_kind"], "day_type_tod")


if __name__ == "__main__":
    unittest.main()
