import json, os
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import CTX, select_df, ensure_any_df, ARTIFACT_DIR

@tool("save_cleaned", return_direct=True)
def save_cleaned_tool(payload: str) -> str:
    """
    Save CSV(s).
    JSON: {"use": "train|test|combined|all|null", "path": "./artifacts/cleaned.csv"}
    If use == "all", writes train.csv, test.csv, and combined.csv if present.
    """
    ensure_any_df()
    p = json.loads(payload or "{}")
    use = p.get("use")
    path = p.get("path", os.path.join(ARTIFACT_DIR, "cleaned.csv"))
    
    # Validate file path to prevent directory traversal
    path = os.path.abspath(path)
    if not path.startswith(os.path.abspath(ARTIFACT_DIR)):
        raise ValueError("File path must be within the allowed artifact directory")

    saved = {}
    if use == "all":
        if CTX.train_df is not None:
            ptrain = os.path.join(ARTIFACT_DIR, "train_cleaned.csv")
            CTX.train_df.to_csv(ptrain, index=False); saved["train"] = os.path.abspath(ptrain)
        if CTX.test_df is not None:
            ptest = os.path.join(ARTIFACT_DIR, "test_cleaned.csv")
            CTX.test_df.to_csv(ptest, index=False); saved["test"] = os.path.abspath(ptest)
        if CTX.combined_df is not None:
            pcomb = os.path.join(ARTIFACT_DIR, "combined_cleaned.csv")
            CTX.combined_df.to_csv(pcomb, index=False); saved["combined"] = os.path.abspath(pcomb)
    else:
        df = select_df(use)
        df.to_csv(path, index=False)
        saved[use or "auto"] = os.path.abspath(path)

    return json.dumps({"saved": saved}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[save_cleaned_tool],
        instructions=("You are the Save agent. Persist selected split(s) to CSV."),
    )
