import json
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import select_df, ensure_any_df

@tool("understand_data", return_direct=True)
def understand_data_tool(payload: str = "{}") -> str:
    """Return shape/dtypes/missing/describe for a chosen split. JSON: {"use": "train|test|combined|null"} """
    ensure_any_df()
    try:
        p = json.loads(payload or "{}")
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON payload: {str(e)}"}, indent=2)
    use = p.get("use")
    df = select_df(use)
    info = {
        "which": use or "auto",
        "shape": list(df.shape),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": df.isna().sum().to_dict(),
        "describe": df.describe(include="all", datetime_is_numeric=True).to_dict(),
    }
    return json.dumps(info, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[understand_data_tool],
        instructions=("You are the Understand agent. Summarize the selected split."),
    )
