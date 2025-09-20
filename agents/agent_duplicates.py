import json
from typing import List, Optional
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import select_df, set_df, ensure_any_df

@tool("handle_duplicates", return_direct=True)
def handle_duplicates_tool(payload: str = "{}") -> str:
    """JSON: {"use": "train|test|combined|null", "subset": [..]|null, "keep": "first|last|False"} """
    ensure_any_df()
    p = json.loads(payload or "{}")
    use = p.get("use")
    subset: Optional[List[str]] = p.get("subset")
    keep = p.get("keep", "first")
    # Convert string "False" to boolean False for pandas compatibility
    if keep == "False":
        keep = False
    df = select_df(use)
    before = len(df)
    out = df.drop_duplicates(subset=subset, keep=keep)
    set_df(use, out)
    return json.dumps({"use": use or "auto", "removed": int(before - len(out)), "remaining": int(len(out))}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[handle_duplicates_tool],
        instructions=("You are the Duplicates agent. De-duplicate the selected split."),
    )
