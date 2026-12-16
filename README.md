# Week-3-Deep-learning-and-NLP-Assessment

Four reproducible tasks covering NumPy neural networks, PyTorch training, classical NLP and DistilBERT serving.

## Setup
```powershell
pip install -r requirements.txt
```

## Tasks
[.py files or jupyter notebooks]

1. Task_1 
2. Task_2
3. Task_3
4. Task_4

## Reproducibility and honest reporting

- Fixed random seeds are used where practical.
- Metrics are calculated from held-out data; no expected/example metric is hardcoded.
- Transformer downloads require internet on first run. Fine-tuning is compute-intensive; use a GPU/Colab if available.
- Save generated outputs and screenshots in the corresponding `reports/` folders.
- Do not commit virtual environments, API keys, credentials, or large model checkpoints.

## API
After fine-tuning, run:
```powershell
uvicorn Task_4_App:app --reload
```
Open `http://127.0.0.1:8000/docs` and test `POST /predict`.
