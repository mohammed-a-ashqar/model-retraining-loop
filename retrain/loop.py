"""Champion / challenger retraining loop for a model whose world keeps changing.

Simulates 26 weekly batches of fraud-detection traffic where fraud patterns
shift over time (concept drift) and the input mix shifts too (data drift).
Every week the loop:
  1. scores the week with the current champion and, once labels arrive,
     measures its real ROC-AUC
  2. checks data drift (PSI) against the champion's training data
  3. if performance dropped below the floor OR drift is high, trains a
     challenger on a sliding window of recent labelled data
  4. promotes the challenger only if it beats the champion on a held-out
     slice of the newest data (never promote on faith)
Each decision is logged to MLflow (and to Weights & Biases when WANDB_PROJECT
is set) and the champion is moved with a registry alias, so serving pods
pick up the new version without a redeploy.

    python -m retrain.loop             # full simulation, prints the timeline
    python -m retrain.loop --once      # one scheduled run (what the K8s CronJob calls)
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

N_FEATURES = 8


def week_batch(week: int, n: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fraud traffic for one week. The decision boundary rotates slowly and the input mean drifts."""
    rng = np.random.default_rng(seed * 1000 + week)
    shift = 0.04 * week
    X = rng.normal(loc=shift, scale=1.0, size=(n, N_FEATURES))
    angle = 0.09 * week
    w = np.array([1.6 * np.cos(angle), 1.6 * np.sin(angle), -1.0, 0.8, 0, 0, 0.5 * np.sin(angle), 0])
    logit = X @ w + 0.9 * X[:, 0] * X[:, 3] - 3.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def max_psi(ref: np.ndarray, cur: np.ndarray) -> float:
    return max(psi(ref[:, j], cur[:, j]) for j in range(ref.shape[1]))


def train(X: np.ndarray, y: np.ndarray):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=0).fit(X, y)


def auc(model, X, y) -> float:
    return round(float(roc_auc_score(y, model.predict_proba(X)[:, 1])), 4)


@dataclass
class Policy:
    auc_floor: float = 0.85
    psi_alert: float = 0.25
    window_weeks: int = 4
    min_gain: float = 0.005


class Tracker:
    """MLflow always (local sqlite), W&B when WANDB_PROJECT is set."""

    def __init__(self, uri: str):
        self.mlflow = None
        self.wandb = None
        try:
            import mlflow

            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment("retraining-loop")
            self.mlflow = mlflow
            self.run = mlflow.start_run(run_name="weekly-loop")
        except ImportError:
            pass
        if os.getenv("WANDB_PROJECT"):
            import wandb

            self.wandb = wandb.init(project=os.environ["WANDB_PROJECT"], job_type="retraining-loop")

    def log(self, step: int, metrics: dict) -> None:
        nums = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, bool))}
        if self.mlflow:
            self.mlflow.log_metrics(nums, step=step)
        if self.wandb:
            self.wandb.log(nums, step=step)

    def promote(self, model, week: int) -> None:
        if not self.mlflow:
            return
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient

        mlflow.sklearn.log_model(
            model, name=f"model-w{week}", registered_model_name="fraud-detector",
            # model trained in this process: its tree type is trusted
            skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
        )
        client = MlflowClient()
        latest = max(client.search_model_versions("name='fraud-detector'"), key=lambda v: int(v.version))
        client.set_registered_model_alias("fraud-detector", "champion", latest.version)

    def close(self) -> None:
        if self.mlflow:
            self.mlflow.end_run()
        if self.wandb:
            self.wandb.finish()


def simulate(weeks: int = 26, policy: Policy = Policy(), tracker: Tracker | None = None) -> list[dict]:
    history = [week_batch(w) for w in range(weeks)]
    X0, y0 = history[0]
    champion, static = train(X0, y0), train(X0, y0)
    ref_X, champion_week = X0, 0
    timeline = []

    for w in range(1, weeks):
        X, y = history[w]
        row = {"week": w, "champion_from_week": champion_week, "auc_champion": auc(champion, X, y),
               "auc_never_retrained": auc(static, X, y), "max_psi": round(max_psi(ref_X, X), 3)}
        reasons = []
        if row["auc_champion"] < policy.auc_floor:
            reasons.append("performance")
        if row["max_psi"] > policy.psi_alert:
            reasons.append("drift")
        row["trigger"] = "+".join(reasons) or "-"
        row["decision"] = "keep"

        if reasons:
            lo = max(0, w - policy.window_weeks + 1)
            Xw = np.vstack([history[i][0] for i in range(lo, w + 1)])
            yw = np.concatenate([history[i][1] for i in range(lo, w + 1)])
            cut = len(Xw) - len(X) // 2  # newest half-week is the held-out promotion test
            challenger = train(Xw[:cut], yw[:cut])
            ch, cp = auc(challenger, Xw[cut:], yw[cut:]), auc(champion, Xw[cut:], yw[cut:])
            row.update({"auc_challenger_holdout": ch, "auc_champion_holdout": cp})
            if ch >= cp + policy.min_gain:
                champion, champion_week, ref_X = train(Xw, yw), w, Xw
                row["decision"] = "PROMOTED"
                if tracker:
                    tracker.promote(champion, w)
            else:
                row["decision"] = "rejected"
        if tracker:
            tracker.log(w, {k: v for k, v in row.items() if k != "trigger" and k != "decision"} |
                        {"promoted": row["decision"] == "PROMOTED"})
        timeline.append(row)
    return timeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=26)
    ap.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    ap.add_argument("--out", default="reports/timeline.json")
    args = ap.parse_args()

    tracker = Tracker(args.tracking_uri)
    timeline = simulate(args.weeks, tracker=tracker)
    tracker.close()

    print(f"{'wk':>3} {'champ':>6} {'static':>7} {'PSI':>6}  {'trigger':18} decision")
    for r in timeline:
        print(f"{r['week']:>3} {r['auc_champion']:>6.3f} {r['auc_never_retrained']:>7.3f} {r['max_psi']:>6.2f}  "
              f"{r['trigger']:18} {r['decision']}")
    mean = lambda k: np.mean([r[k] for r in timeline])
    summary = {
        "mean_auc_with_loop": round(float(mean("auc_champion")), 4),
        "mean_auc_never_retrained": round(float(mean("auc_never_retrained")), 4),
        "final_week_auc_with_loop": timeline[-1]["auc_champion"],
        "final_week_auc_never_retrained": timeline[-1]["auc_never_retrained"],
        "retrains_triggered": sum(r["trigger"] != "-" for r in timeline),
        "promotions": sum(r["decision"] == "PROMOTED" for r in timeline),
    }
    print("\n" + json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "timeline": timeline}, indent=2))


if __name__ == "__main__":
    main()
