# Aegis Analytics Engine V5

Complete GitHub-ready project for correlated network and endpoint security analytics.

## Included

- `requirements.txt`
- 4 synchronized synthetic datasets
- 4 ML models
- 2 sources per dataset: network and endpoint
- 32 experiments
- all trained models saved
- best network and endpoint model selection
- fusion engine
- Threat Dashboard shown first
- Model Details page
- simulated Live SOC Monitor
- Colab training notebook

## Setup — Windows Git Bash

```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

## Run pipeline

```bash
python pipeline.py
```

## Start dashboard

```bash
streamlit run app.py
```

## Tests

```bash
pytest
```

The included datasets are synthetic and intended for development/demo use.
