# model-retraining-loop

A **champion / challenger retraining loop** for a fraud model whose world keeps changing, with the Kubernetes manifests to run it weekly.

Every week the loop measures the champion's real ROC-AUC on the labelled batch and the data drift (PSI) against its training data. When performance falls below the floor or drift is high, it trains a challenger on a sliding window of recent data and **promotes it only if it beats the champion on held-out newest data**. Each decision is logged to MLflow (and Weights & Biases when `WANDB_PROJECT` is set), and promotion moves the `champion` alias in the MLflow model registry.

## Result: 26 weeks of drifting traffic

| | model never retrained | with the loop |
|---|---|---|
| mean ROC-AUC over 25 weeks | 0.791 | **0.870** |
| ROC-AUC in the final week | 0.690 | **0.855** |
| retrainings / promotions | - | 2 / 2 |

```
 wk  champ  static    PSI  trigger            decision
  8  0.854   0.854   0.15  -                  keep
  9  0.837   0.837   0.15  performance        PROMOTED
 10  0.894   0.835   0.02  -                  keep
 ...
 17  0.842   0.750   0.16  performance        PROMOTED
 18  0.890   0.725   0.02  -                  keep
 25  0.855   0.690   0.16  -                  keep
```

The loop retrains only twice in 25 weeks: it does not retrain on a timer, only when there is evidence.

## Kubernetes (`k8s/retraining.yaml`)

* **CronJob** every Monday 03:00, `concurrencyPolicy: Forbid`, deadline and resource limits
* **Deployment** serving `models:/fraud-detector@champion` with readiness and liveness probes and zero-downtime rolling updates
* **HorizontalPodAutoscaler** 2 to 10 replicas at 70 % CPU
* ConfigMap for the MLflow tracking URI, optional secret for the W&B key

CI runs the tests, the full 26-week simulation, and validates the manifests with kubeconform.

## Run

```bash
pip install -r requirements.txt
python -m retrain.loop                 # timeline + summary, logged to ./mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db
WANDB_PROJECT=fraud-detector python -m retrain.loop
pytest -q
```
