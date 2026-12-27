"""Unit tests for SkyDraftDB core telemetry database and ML engine."""

import unittest

from app import (
    SkyDraftDB,
    TelemetrySnapshot,
    WinProbabilityModel,
    compute_draft_synergy,
    run_demo,
)


class TestDraftSynergy(unittest.TestCase):
    def test_empty_composition_returns_zero(self) -> None:
        self.assertEqual(compute_draft_synergy([]), 0.0)

    def test_diverse_comp_scores_higher_than_duplicate_comp(self) -> None:
        balanced = ["Vanguard", "Controller", "Marksman", "Mage", "Enchanter"]
        stacked = ["Assassin", "Assassin", "Assassin", "Assassin", "Assassin"]
        self.assertGreater(compute_draft_synergy(balanced), compute_draft_synergy(stacked))
        self.assertLessEqual(compute_draft_synergy(balanced), 2.0)


class TestWinProbabilityModel(unittest.TestCase):
    def test_neutral_snapshot_predicts_fifty_percent(self) -> None:
        model = WinProbabilityModel()
        res = model.predict(TelemetrySnapshot(10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(res.win_prob_blue, 0.5, places=4)
        self.assertAlmostEqual(res.win_prob_red, 0.5, places=4)
        self.assertEqual(res.confidence, "CONTESTED")

    def test_strong_blue_lead_predicts_high_confidence(self) -> None:
        model = WinProbabilityModel()
        res = model.predict(TelemetrySnapshot(25, 6.5, 4.0, 10.0, 18.0, 3.0, 0.4))
        self.assertGreater(res.win_prob_blue, 0.90)
        self.assertEqual(res.confidence, "HIGH")
        self.assertIn("CONVERT LEAD", res.recommendation)

    def test_online_training_reduces_loss(self) -> None:
        model = WinProbabilityModel()
        samples = [
            (TelemetrySnapshot(20, 5.0, 3.0, 7.0, 12.0, 2.5, 0.3), 1),
            (TelemetrySnapshot(22, -4.5, -2.0, -6.0, -10.0, -2.0, -0.3), 0),
            (TelemetrySnapshot(18, 3.2, 2.0, 4.0, 8.0, 1.5, 0.2), 1),
            (TelemetrySnapshot(24, -5.5, -3.0, -8.0, -14.0, -3.0, -0.4), 0),
        ]
        loss_after_1 = model.fit_online(samples, learning_rate=0.05, epochs=1)
        loss_after_30 = model.fit_online(samples, learning_rate=0.05, epochs=30)
        self.assertLess(loss_after_30, loss_after_1)


class TestSkyDraftDB(unittest.TestCase):
    def setUp(self) -> None:
        self.db = SkyDraftDB(":memory:")

    def tearDown(self) -> None:
        self.db.close()

    def test_ingest_timeline_and_find_biggest_swing(self) -> None:
        meta = self.db.register_match(
            match_id="M-001",
            blue_team="Cloud9",
            red_team="RivalX",
            blue_comp=["Vanguard", "Controller", "Marksman", "Mage", "Enchanter"],
            red_comp=["Assassin", "Bruiser", "Marksman", "Sentinel", "Assassin"],
            winner="BLUE",
        )
        syn = float(meta["synergy_diff"])
        self.db.ingest_tick("M-001", TelemetrySnapshot(5, 0.0, 0, 0, 0, 0.0, syn))
        self.db.ingest_tick("M-001", TelemetrySnapshot(15, -2.5, -2, -4, -6, -2.0, syn))
        self.db.ingest_tick("M-001", TelemetrySnapshot(22, 4.5, 3, 6, 12, 3.0, syn))

        timeline = self.db.get_match_timeline("M-001")
        self.assertEqual(len(timeline), 3)
        self.assertEqual([t["minute"] for t in timeline], [5, 15, 22])

        swing = self.db.find_biggest_swing("M-001")
        self.assertIsNotNone(swing)
        self.assertEqual(swing["minute"], 22)
        self.assertGreater(swing["delta"], 0.5)

    def test_retrain_and_team_summary(self) -> None:
        self.db.register_match(
            "M-002", "Cloud9", "Alpha", ["Vanguard", "Marksman"], ["Assassin", "Assassin"], "BLUE"
        )
        self.db.ingest_tick("M-002", TelemetrySnapshot(25, 4.0, 2, 5, 10, 2.0, 0.2))
        self.db.register_match(
            "M-003", "Nebula", "Omega", ["Assassin", "Assassin"], ["Vanguard", "Marksman"], "RED"
        )
        self.db.ingest_tick("M-003", TelemetrySnapshot(25, -4.0, -2, -5, -10, -2.0, -0.2))

        loss = self.db.retrain_from_completed_matches(epochs=20)
        self.assertGreaterEqual(loss, 0.0)
        self.assertLess(loss, 0.5)

        summary = self.db.get_team_summary()
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary[0]["team"], "Cloud9")
        self.assertEqual(summary[0]["wins"], 1)

    def test_run_demo_end_to_end(self) -> None:
        out = run_demo()
        self.assertEqual(out["match"]["match_id"], "C9-JB-2026-G1")
        self.assertGreater(out["latest_prediction"].win_prob_blue, 0.9)
        self.assertEqual(out["biggest_swing"]["minute"], 20)


if __name__ == "__main__":
    unittest.main()
