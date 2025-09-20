# Data Directory

Place your data files here. The EDA pipeline supports:

- **CSV files** (`.csv`)
- **Parquet files** (`.parquet`)

## File Naming Conventions

The pipeline can automatically detect train/test splits based on filename patterns:

- Files containing `train` → training data
- Files containing `test` → test data
- Files containing `val`, `valid`, or `validation` → validation data

## Examples

```
data/
├── train.csv          # Training data
├── test.csv           # Test data
├── data.csv           # Single dataset (will be split 80/20)
├── sales_train.parquet # Training data
└── sales_test.parquet  # Test data
```

If no train/test pattern is detected, the pipeline will automatically split your data 80/20.
