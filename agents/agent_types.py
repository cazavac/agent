import json
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import select_df, set_df, ensure_any_df
import pandas as pd

@tool("convert_dtypes", return_direct=True)
def convert_dtypes_tool(payload: str) -> str:
    """JSON: {"use": "train|test|combined|null", "mapping": {"col": "int64|float64|category|datetime64[ns]"}} """
    ensure_any_df()
    p = json.loads(payload or "{}")
    use = p.get("use")
    mapping = p.get("mapping", {})
    df = select_df(use).copy()
    for col, dtype in mapping.items():
        if col not in df.columns:
            continue
        if str(dtype).startswith("datetime"):
            df[col] = pd.to_datetime(df[col], errors="coerce")
        elif dtype == "category":
            df[col] = df[col].astype("category")
        else:
            df[col] = df[col].astype(dtype, errors="ignore")
    set_df(use, df)
    return json.dumps({"use": use or "auto", "applied": mapping}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[convert_dtypes_tool],
        instructions=("You are the Dtypes agent. Set correct types on the selected split."),
    )
