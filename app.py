"""SkyDraftDB: Esports Telemetry Database + Real-Time AI Win-Probability Engine.

Built for Cloud9 x JetBrains: Sky's The Limit Hackathon 2026.
Combines an indexed SQLite esports telemetry store, a pure-Python logistic
regression win-probability & explainability engine, and a tactical AI coach.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    blue_team TEXT NOT NULL,
    red_team TEXT NOT NULL,
    blue_comp TEXT NOT NULL,
    red_comp TEXT NOT NULL,
    winner TEXT CHECK (winner IN ('BLUE', 'RED', 'LIVE')) NOT NULL DEFAULT 'LIVE',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS telemetry_ticks (
    tick_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    minute INTEGER NOT NULL,
    gold_diff REAL NOT NULL,
    objective_diff REAL NOT NULL,
    kill_diff REAL NOT NULL,
    vision_diff REAL NOT NULL,
    momentum REAL NOT NULL,
    synergy_diff REAL NOT NULL,
    win_prob_blue REAL NOT NULL,
    FOREIGN KEY (match_id) REFERENCES matches(match_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ticks_match_minute
    ON telemetry_ticks (match_id, minute);
"""

# Curated champion/agent archetype ratings (engage, scaling, objective, pick)
ARCHETYPE_VECTORS: Dict[str, Tuple[float, float, float, float]] = {
    "Vanguard": (0.90, 0.55, 0.70, 0.45),
    "Controller": (0.65, 0.70, 0.90, 0.55),
    "Marksman": (0.25, 0.95, 0.85, 0.40),
    "Assassin": (0.55, 0.50, 0.45, 0.95),
    "Enchanter": (0.35, 0.85, 0.65, 0.30),
    "Bruiser": (0.80, 0.70, 0.75, 0.65),
    "Mage": (0.45, 0.85, 0.80, 0.60),
    "Sentinel": (0.40, 0.75, 0.85, 0.50),
}


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Single point-in-time match state from an esports game feed."""

    minute: int
    gold_diff: float       # Blue - Red in thousands of gold/credits (e.g., +3.5)
    objective_diff: float  # Blue - Red major objectives (turrets/drakes/sites)
    kill_diff: float       # Blue - Red eliminations
    vision_diff: float     # Blue - Red vision/map-control score delta
    momentum: float        # Recent 3-min swing in [-5.0, +5.0]
    synergy_diff: float = 0.0  # Draft synergy edge in [-2.0, +2.0]


@dataclass(frozen=True)
class PredictionResult:
    """Win-probability prediction with per-feature attribution and coaching call."""

    win_prob_blue: float
    win_prob_red: float
    logit: float
    attributions: Dict[str, float]
    recommendation: str
    confidence: str


def compute_draft_synergy(composition: Sequence[str]) -> float:
    """Score a 1-5 unit draft composition for balance, engage, and scaling.

    Returns a normalized synergy score in [0.0, 2.0].
    """
    if not composition:
        return 0.0

    vectors = [ARCHETYPE_VECTORS.get(role, (0.5, 0.5, 0.5, 0.5)) for role in composition]
    n = len(vectors)
    avg_engage = sum(v[0] for v in vectors) / n
    avg_scaling = sum(v[1] for v in vectors) / n
    avg_objective = sum(v[2] for v in vectors) / n
    avg_pick = sum(v[3] for v in vectors) / n

    # Diversity bonus rewards covering distinct tactical dimensions
    unique_roles = len(set(composition))
    diversity_bonus = min(unique_roles / 5.0, 1.0) * 0.45

    # Balanced core score (engage + scaling + objective + pick)
    balance_score = (
        0.28 * avg_engage
        + 0.27 * avg_scaling
        + 0.25 * avg_objective
        + 0.20 * avg_pick
    ) * 1.55

    return round(min(max(balance_score + diversity_bonus, 0.0), 2.0), 4)


class WinProbabilityModel:
    """Explainable logistic-regression model with online SGD calibration."""

    FEATURE_NAMES: Tuple[str, ...] = (
        "gold_diff",
        "objective_diff",
        "kill_diff",
        "vision_diff",
        "momentum",
        "synergy_diff",
    )

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        bias: float = 0.0,
    ) -> None:
        self.weights: Dict[str, float] = dict(
            weights
            or {
                "gold_diff": 0.34,
                "objective_diff": 0.42,
                "kill_diff": 0.11,
                "vision_diff": 0.04,
                "momentum": 0.28,
                "synergy_diff": 0.55,
            }
        )
        self.bias: float = bias

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def _feature_map(self, snap: TelemetrySnapshot) -> Dict[str, float]:
        # Scale gold slightly higher in late game (minute factor)
        time_scale = 1.0 + min(max(snap.minute, 0), 45) / 90.0
        return {
            "gold_diff": snap.gold_diff * time_scale,
            "objective_diff": snap.objective_diff,
            "kill_diff": snap.kill_diff,
            "vision_diff": snap.vision_diff / 10.0,
            "momentum": snap.momentum,
            "synergy_diff": snap.synergy_diff,
        }

    def predict(self, snap: TelemetrySnapshot) -> PredictionResult:
        """Compute Blue/Red win probabilities, attributions, and AI callout."""
        features = self._feature_map(snap)
        attributions = {
            name: round(self.weights[name] * features[name], 4)
            for name in self.FEATURE_NAMES
        }
        logit = self.bias + sum(attributions.values())
        prob_blue = self._sigmoid(logit)
        prob_red = 1.0 - prob_blue

        distance = abs(prob_blue - 0.5)
        if distance >= 0.30:
            confidence = "HIGH"
        elif distance >= 0.14:
            confidence = "MEDIUM"
        else:
            confidence = "CONTESTED"

        recommendation = self._recommend_action(snap, attributions, prob_blue)
        return PredictionResult(
            win_prob_blue=round(prob_blue, 4),
            win_prob_red=round(prob_red, 4),
            logit=round(logit, 4),
            attributions=attributions,
            recommendation=recommendation,
            confidence=confidence,
        )

    @staticmethod
    def _recommend_action(
        snap: TelemetrySnapshot,
        attributions: Dict[str, float],
        prob_blue: float,
    ) -> str:
        weakest_feature = min(attributions, key=attributions.get)
        weakest_val = attributions[weakest_feature]

        if prob_blue >= 0.68:
            if snap.objective_diff >= 1:
                return "CONVERT LEAD: Force Baron/major objective with vision choke."
            return "PRESS ADVANTAGE: Group mid-to-side and deny enemy economy."
        if prob_blue <= 0.35:
            if weakest_feature == "vision_diff" or weakest_val < -0.5:
                return "STABILIZE: Reclaim defensive vision and trade cross-map waves."
            return "COMEBACK CALL: Avoid 5v5; hunt isolated picks and stall for scaling."
        if weakest_feature == "objective_diff":
            return "CONTEST OBJECTIVE: Prioritize next neutral spawn setup 45s early."
        if weakest_feature == "gold_diff":
            return "ECON DISCIPLINE: Sync side-lane farm and avoid low-percentage skirmishes."
        if weakest_feature == "momentum":
            return "RESET TEMPO: Disengage, spend banked gold, and reset lane states."
        return "BALANCED STATE: Play around draft win condition and track enemy cooldowns."

    def fit_online(
        self,
        samples: Iterable[Tuple[TelemetrySnapshot, int]],
        learning_rate: float = 0.05,
        epochs: int = 25,
        l2_reg: float = 0.001,
    ) -> float:
        """Train/calibrate weights via regularized gradient descent.

        Args:
            samples: Iterable of (TelemetrySnapshot, label) where label is 1 for Blue win, 0 for Red win.
            learning_rate: SGD step size.
            epochs: Number of passes over samples.
            l2_reg: L2 regularization penalty.

        Returns:
            Final average binary cross-entropy loss.
        """
        dataset = list(samples)
        if not dataset:
            return 0.0

        loss = 0.0
        for _ in range(max(1, epochs)):
            total_loss = 0.0
            for snap, label in dataset:
                feats = self._feature_map(snap)
                logit = self.bias + sum(
                    self.weights[k] * feats[k] for k in self.FEATURE_NAMES
                )
                pred = self._sigmoid(logit)
                eps = 1e-9
                total_loss += -(
                    label * math.log(max(pred, eps))
                    + (1 - label) * math.log(max(1.0 - pred, eps))
                )
                error = pred - label
                self.bias -= learning_rate * error
                for k in self.FEATURE_NAMES:
                    grad = error * feats[k] + l2_reg * self.weights[k]
                    self.weights[k] -= learning_rate * grad
            loss = total_loss / len(dataset)
        return round(loss, 6)


class SkyDraftDB:
    """SQLite-backed esports telemetry database + ML analytics orchestrator."""

    def __init__(
        self,
        db_path: str = ":memory:",
        model: Optional[WinProbabilityModel] = None,
    ) -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.executescript(SCHEMA_SQL)
        self.model = model or WinProbabilityModel()

    def close(self) -> None:
        self.conn.close()

    def register_match(
        self,
        match_id: str,
        blue_team: str,
        red_team: str,
        blue_comp: Sequence[str],
        red_comp: Sequence[str],
        winner: str = "LIVE",
    ) -> Dict[str, object]:
        """Insert or update a match and compute its draft synergy delta."""
        blue_syn = compute_draft_synergy(blue_comp)
        red_syn = compute_draft_synergy(red_comp)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO matches (match_id, blue_team, red_team, blue_comp, red_comp, winner)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id) DO UPDATE SET
                    blue_team = excluded.blue_team,
                    red_team = excluded.red_team,
                    blue_comp = excluded.blue_comp,
                    red_comp = excluded.red_comp,
                    winner = excluded.winner
                """,
                (
                    match_id,
                    blue_team,
                    red_team,
                    ",".join(blue_comp),
                    ",".join(red_comp),
                    winner,
                ),
            )
        return {
            "match_id": match_id,
            "blue_synergy": blue_syn,
            "red_synergy": red_syn,
            "synergy_diff": round(blue_syn - red_syn, 4),
        }

    def ingest_tick(
        self,
        match_id: str,
        snapshot: TelemetrySnapshot,
    ) -> PredictionResult:
        """Score a telemetry snapshot with the ML model and persist it to SQLite."""
        result = self.model.predict(snapshot)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO telemetry_ticks (
                    match_id, minute, gold_diff, objective_diff, kill_diff,
                    vision_diff, momentum, synergy_diff, win_prob_blue
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    match_id,
                    snapshot.minute,
                    snapshot.gold_diff,
                    snapshot.objective_diff,
                    snapshot.kill_diff,
                    snapshot.vision_diff,
                    snapshot.momentum,
                    snapshot.synergy_diff,
                    result.win_prob_blue,
                ),
            )
        return result

    def get_match_timeline(self, match_id: str) -> List[Dict[str, object]]:
        """Fetch ordered telemetry ticks and win-probability history for a match."""
        rows = self.conn.execute(
            """
            SELECT minute, gold_diff, objective_diff, kill_diff,
                   vision_diff, momentum, synergy_diff, win_prob_blue
            FROM telemetry_ticks
            WHERE match_id = ?
            ORDER BY minute ASC, tick_id ASC
            """,
            (match_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def find_biggest_swing(self, match_id: str) -> Optional[Dict[str, object]]:
        """Identify the largest single-tick win-probability swing via SQL window logic."""
        rows = self.conn.execute(
            """
            WITH swings AS (
                SELECT
                    minute,
                    win_prob_blue,
                    win_prob_blue - LAG(win_prob_blue) OVER (ORDER BY minute, tick_id) AS delta
                FROM telemetry_ticks
                WHERE match_id = ?
            )
            SELECT minute, win_prob_blue, ROUND(delta, 4) AS delta
            FROM swings
            WHERE delta IS NOT NULL
            ORDER BY ABS(delta) DESC
            LIMIT 1
            """,
            (match_id,),
        ).fetchone()
        return dict(rows) if rows else None

    def get_team_summary(self) -> List[Dict[str, object]]:
        """Aggregate team performance and average win probability across stored matches."""
        rows = self.conn.execute(
            """
            SELECT
                m.blue_team AS team,
                COUNT(DISTINCT m.match_id) AS matches_played,
                SUM(CASE WHEN m.winner = 'BLUE' THEN 1 ELSE 0 END) AS wins,
                ROUND(AVG(t.win_prob_blue), 4) AS avg_win_prob
            FROM matches m
            LEFT JOIN telemetry_ticks t ON m.match_id = t.match_id
            GROUP BY m.blue_team
            ORDER BY avg_win_prob DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def retrain_from_completed_matches(self, epochs: int = 30) -> float:
        """Pull all completed matches from SQLite and calibrate the ML model."""
        rows = self.conn.execute(
            """
            SELECT
                t.minute, t.gold_diff, t.objective_diff, t.kill_diff,
                t.vision_diff, t.momentum, t.synergy_diff,
                CASE WHEN m.winner = 'BLUE' THEN 1 ELSE 0 END AS label
            FROM telemetry_ticks t
            JOIN matches m ON m.match_id = t.match_id
            WHERE m.winner IN ('BLUE', 'RED')
            """
        ).fetchall()

        samples = [
            (
                TelemetrySnapshot(
                    minute=int(r["minute"]),
                    gold_diff=float(r["gold_diff"]),
                    objective_diff=float(r["objective_diff"]),
                    kill_diff=float(r["kill_diff"]),
                    vision_diff=float(r["vision_diff"]),
                    momentum=float(r["momentum"]),
                    synergy_diff=float(r["synergy_diff"]),
                ),
                int(r["label"]),
            )
            for r in rows
        ]
        return self.model.fit_online(samples, epochs=epochs)


def run_demo() -> Dict[str, object]:
    """Run an end-to-end in-memory demo showcasing DB + ML + Esports coaching."""
    db = SkyDraftDB(":memory:")
    try:
        meta = db.register_match(
            match_id="C9-JB-2026-G1",
            blue_team="Cloud9",
            red_team="Titan Five",
            blue_comp=["Vanguard", "Controller", "Marksman", "Mage", "Enchanter"],
            red_comp=["Assassin", "Assassin", "Bruiser", "Marksman", "Sentinel"],
            winner="BLUE",
        )
        syn_diff = float(meta["synergy_diff"])
        ticks = [
            TelemetrySnapshot(5, 0.4, 0, 1, 4, 0.3, syn_diff),
            TelemetrySnapshot(12, -1.2, -1, -2, -3, -1.1, syn_diff),
            TelemetrySnapshot(20, 2.8, 2, 4, 9, 2.4, syn_diff),
            TelemetrySnapshot(28, 6.1, 4, 9, 16, 3.2, syn_diff),
        ]
        latest = None
        for snap in ticks:
            latest = db.ingest_tick("C9-JB-2026-G1", snap)

        swing = db.find_biggest_swing("C9-JB-2026-G1")
        loss = db.retrain_from_completed_matches(epochs=15)
        return {
            "match": meta,
            "latest_prediction": latest,
            "biggest_swing": swing,
            "calibration_loss": loss,
            "team_summary": db.get_team_summary(),
        }
    finally:
        db.close()


if __name__ == "__main__":
    summary = run_demo()
    print("SkyDraftDB Demo Summary:")
    print(f"  Match: {summary['match']}")
    print(f"  Latest Prediction: {summary['latest_prediction']}")
    print(f"  Biggest Swing: {summary['biggest_swing']}")
    print(f"  Calibration Loss: {summary['calibration_loss']}")
