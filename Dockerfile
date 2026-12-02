FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy scikit-learn mlflow wandb
COPY retrain ./retrain
CMD ["python", "-m", "retrain.loop"]
