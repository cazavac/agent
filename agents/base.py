from __future__ import annotations
import os, json, textwrap, fnmatch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

ARTIFACT_DIR = os.path.abspath("artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

@dataclass
class DataContext:
    df: Optional[pd.DataFrame] = None
    train_df: Optional[pd.DataFrame] = None
    test_df: Optional[pd.DataFrame] = None
    combined_df: Optional[pd.DataFrame] = None
    info: Dict[str, Any] = field(default_factory=dict)

CTX = DataContext()

def select_df(which: Optional[str]) -> pd.DataFrame:
    if which == "train":
        if CTX.train_df is not None: return CTX.train_df
        raise ValueError("train_df not set")
    if which == "test":
        if CTX.test_df is not None: return CTX.test_df
        raise ValueError("test_df not set")
    if which == "combined":
        if CTX.combined_df is not None: return CTX.combined_df
        if CTX.df is not None: return CTX.df
        raise ValueError("combined_df not set")
    if CTX.train_df is not None: return CTX.train_df
    if CTX.df is not None: return CTX.df
    if CTX.combined_df is not None: return CTX.combined_df
    if CTX.test_df is not None: return CTX.test_df
    raise ValueError("No DataFrame loaded yet.")

def set_df(which: Optional[str], df: pd.DataFrame) -> None:
    if which == "train":
        CTX.train_df = df
    elif which == "test":
        CTX.test_df = df
    elif which == "combined":
        CTX.combined_df = df
    else:
        CTX.df = df

def ensure_any_df():
    try:
        _ = select_df(None)
    except Exception:
        raise ValueError("No DataFrame loaded yet. Run step 1: Load.")

def save_plot(fig, name: str) -> str:
    path = os.path.join(ARTIFACT_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path

KEY_CANDIDATES = [
    "id", "ID", "Id", "index", "idx", "customer_id", "client_id", "user_id", "account_id", "cxid"
]
