import json
from typing import List, Optional
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import select_df, set_df, ensure_any_df
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
import numpy as np
import pandas as pd

@tool("feature_engineering", return_direct=True)
def feature_engineering_tool(payload: str) -> str:
    """
    JSON: {"use":"train|test|combined|null", "categorical": [..]|null, "numeric": [..]|null, "drop": [..]|null, "scale": true}
    Replaces the chosen split with transformed matrix DataFrame.
    """
    ensure_any_df()
    p = json.loads(payload or "{}")
    use = p.get("use")
    cat_cols: Optional[List[str]] = p.get("categorical")
    num_cols: Optional[List[str]] = p.get("numeric")
    drop_cols: Optional[List[str]] = p.get("drop") or []
    scale = bool(p.get("scale", True))

    df = select_df(use).drop(columns=drop_cols, errors="ignore").copy()
    if cat_cols is None:
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if num_cols is None:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    transformers = []
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))
    if num_cols:
        transformers.append(("num", StandardScaler() if scale else "passthrough", num_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    X = ct.fit_transform(df)

    new_cols = []
    if cat_cols:
        new_cols.extend(ct.named_transformers_["cat"].get_feature_names_out(cat_cols).tolist())
    if num_cols:
        new_cols.extend([f"{c}_scaled" if scale else c for c in num_cols])

    df_t = pd.DataFrame(X, columns=new_cols, index=df.index)
    set_df(use, df_t)
    return json.dumps({"use": use or "auto", "result_shape": list(df_t.shape), "categorical": cat_cols, "numeric": num_cols, "scaled": scale}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[feature_engineering_tool],
        instructions=("You are the Feature Engineering agent. Encode and scale on the selected split."),
    )
