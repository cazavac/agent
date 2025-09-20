# Deep Agents EDA Pipeline — One Agent per Step (Auto‑discover, Any Dataset, Train/Test inference)

This project provides a LangChain Deep Agents–based EDA pipeline, split into **one agent per step**, with automatic **file discovery**, **train/test inference**, and **smart combining** of datasets (concat identical schemas or merge on a detected key).

## Features
- **Auto-discover** any number of files under `DATA_DIR` (`*.csv`, `*.parquet`)
- **Infer splits**: detects `train` / `test` by filename patterns; else **80/20** random split
- **Smart combine**: concat identical schemas; otherwise **merge** on an inferred key (prefers `id`, `customer_id`, `cxid`, etc.)
- **Per-step agents**: 10 steps (Load → Save) each in its own file
- **Split-aware**: Most steps accept `{"use": "train|test|combined|null"}`
- **Artifacts**: plots saved to `./artifacts/`
- **Saves**: write cleaned CSV(s) for one or **all** splits

## Quickstart

### Command Line Interface
```bash
pip install -r requirements.txt
python run_pipeline.py
```
- Set your data folder in `run_pipeline.py`: `DATA_DIR = "./data"`
- Put your datasets under `./data/`
- The loader will scan and infer splits automatically.

### Streamlit GUI (Recommended)
```bash
pip install -r requirements.txt
python run_gui.py
```
- Interactive web interface for managing the pipeline
- Visual pipeline flow diagram
- Step-by-step execution with parameter configuration
- Real-time status tracking and results preview
- Artifact management and download

## Project layout
```
.
├─ run_pipeline.py           # Command line interface
├─ run_gui.py               # GUI launcher script
├─ streamlit_app.py         # Streamlit web interface
├─ requirements.txt
├─ README.md
├─ artifacts/               # plots, outputs
├─ data/                    # your data files go here
└─ agents/
   ├─ __init__.py
   ├─ base.py
   ├─ agent_load.py
   ├─ agent_understand.py
   ├─ agent_missing.py
   ├─ agent_duplicates.py
   ├─ agent_types.py
   ├─ agent_univariate.py
   ├─ agent_bimulti.py
   ├─ agent_outliers.py
   ├─ agent_features.py
   └─ agent_save.py
```

## Orchestrator usage
`run_pipeline.py` shows a default sequence (train split). Adjust `{"use": ...}` arguments per your needs.

## Notes
- Supported file types: `.csv`, `.parquet`
- If you need more formats (Excel, SPSS/Stata), add readers in `agent_load.py`.
- The code uses **LangChain Labs Deep Agents** (`deepagents`) and **LangChain** tools.

---

## License
MIT
