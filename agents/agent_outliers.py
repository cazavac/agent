import json
from typing import List, Optional, Dict
import numpy as np
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import select_df, set_df, ensure_any_df

@tool("outlier_detection", return_direct=True)
def outlier_detection_tool(payload: str) -> str:
    """JSON: {"use":"train|test|combined|null", "columns": [..]|null, "method": "cap|remove"} """
    ensure_any_df()
    p = json.loads(payload or "{}")
    use = p.get("use")
    cols: Optional[List[str]] = p.get("columns")
    method = p.get("method", "cap")
    df = select_df(use).copy()
    changed: Dict[str, int] = {}
    cols = cols or df.select_dtypes(include=[np.number]).columns.tolist()
    
    if method == "remove":
        # For remove method, collect all outlier indices first, then remove in one operation
        outlier_indices = set()
        for c in cols:
            if c not in df.columns or not np.issubdtype(df[c].dtype, np.number):
                continue
            q1, q3 = df[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            before_len = len(df)
            # Find outlier indices for this column
            col_outliers = df[(df[c] < lower) | (df[c] > upper)].index
            outlier_indices.update(col_outliers)
            changed[c] = len(col_outliers)
        # Remove all outliers in one operation
        df = df.drop(index=outlier_indices).reset_index(drop=True)
    else:
        # For cap method, process each column individually
        for c in cols:
            if c not in df.columns or not np.issubdtype(df[c].dtype, np.number):
                continue
            q1, q3 = df[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            if method == "cap":
                before = ((df[c] < lower) | (df[c] > upper)).sum()
                df[c] = np.clip(df[c], lower, upper)
                after = ((df[c] < lower) | (df[c] > upper)).sum()
                changed[c] = int(before - after)
            else:
                raise ValueError("method must be 'cap' or 'remove'")
    set_df(use, df)
    return json.dumps({"use": use or "auto", "treated": changed, "method": method}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[outlier_detection_tool],
        instructions=("You are the Outliers agent. Treat outliers via IQR on the selected split."),
    )
