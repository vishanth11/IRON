# IRON

Replay-based evaluation of a lightweight edge-AI pipeline for transformer fault classification using recorded electrical and thermal data.

## Current status

The workspace had no supplied recordings at inspection. The app supports CSV/Parquet inspection and manual upload of the named five-file primary dataset. No transformer measurements or model results are bundled or claimed. Source-specific column mappings remain pending actual schema inspection.

## Setup

Use Python 3.12 or a compatible recent Python version. From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Inspect a dataset

```powershell
python main.py path\to\recording.csv --timestamp timestamp
```

For the upload interface:

```powershell
streamlit run app.py
```

CSV and Parquet (`.parquet` or `.pq`) files are supported. Parquet reading requires an installed engine such as `pyarrow`. The original dataset is not changed.

## Primary dataset

The requested primary source is [Distributed Transformer Monitoring](https://www.kaggle.com/datasets/sreshta140/ai-transformer-monitoring). Download its files from Kaggle and place the original CSVs in `data/raw/distributed_transformer_monitoring/`. Review the source page's current terms before redistribution. Do not substitute synthetic or unrelated data for the primary dataset. The current workspace has no Kaggle credentials and no dataset files, so dataset-specific facts and experiment results remain unavailable.

## Tests

```powershell
python -m pytest -q
```

## Research and safety boundaries

The prototype is intended for academic transformer-monitoring research. It is not a certified transformer protection system. AI predictions must support qualified engineering decisions and must not independently control critical electrical equipment. Replay-based evaluation is not live field deployment. Results must be measured from actual experiments and tied to documented data sources.
