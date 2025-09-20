import json
from typing import List, Optional
from deepagents import create_deep_agent
from langchain.tools import tool
import numpy as np
from .base import select_df, set_df, ensure_any_df

@tool("handle_missing", return_direct=True)
def handle_missing_tool(payload: str) -> str:
    """JSON: {"use": "train|test|combined|null", "strategy": "drop|mean|median|mode", "columns": [..]|null} """
    ensure_any_df()
    p = json.loads(payload or "{}")
    strategy = p.get("strategy", "drop")
    use = p.get("use")
    columns: Optional[List[str]] = p.get("columns")
    df = select_df(use).copy()

    if strategy == "drop":
        out = df.dropna()
        set_df(use, out)
        return json.dumps({"use": use or "auto", "strategy": strategy, "rows_remaining": int(len(out))}, indent=2)

    if strategy in ("mean", "median"):
        targets = columns or df.select_dtypes(include=[np.number]).columns.tolist()
    elif strategy == "mode":
        targets = columns or df.columns.tolist()
    else:
        raise ValueError("Unsupported strategy")

    for c in targets:
        if strategy == "mean":
            val = df[c].mean(numeric_only=True)
        elif strategy == "median":
            val = df[c].median(numeric_only=True)
        else:
            m = df[c].mode(dropna=True)
            val = m.iloc[0] if not m.empty else 0
        df[c] = df[c].fillna(val)

    set_df(use, df)
    return json.dumps({"use": use or "auto", "strategy": strategy, "columns": targets}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[handle_missing_tool],
        instructions=("You are the Missing Values agent. Impute or drop on the selected split."),
    )
