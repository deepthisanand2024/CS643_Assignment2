# 🍷 Wine Quality Prediction - AWS EMR + Docker

This package includes:
- train_emr.py: Spark MLlib training script (works with EMR, saves locally if S3 write fails)
- predict_emr.py: Prediction script (loads model locally)
- Dockerfile: Containerizes prediction app
- requirements.txt: Python dependencies
- TrainingDataset-1.csv & ValidationDataset-1.csv

## Usage
Refer to the provided execution guide for AWS EMR and Docker steps.
