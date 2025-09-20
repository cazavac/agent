import json
import numpy as np
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import select_df, ensure_any_df, save_plot
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

@tool("bi_multi_analysis", return_direct=True)
def bi_multi_analysis_tool(payload: str = "{}") -> str:
    """JSON: {"use": "train|test|combined|null", "sample": 2000} """
    ensure_any_df()
    p = json.loads(payload or "{}")
    use = p.get("use")
    sample_raw = p.get("sample", 2000)
    # Validate sample size to prevent resource exhaustion
    try:
        sample_n = int(sample_raw)
        # Set reasonable limits: minimum 1, maximum 100000
        sample_n = max(1, min(sample_n, 100000))
    except (ValueError, TypeError):
        sample_n = 2000  # Default fallback
    df = select_df(use)
    saved = []
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        corr = num_df.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8,6)); sns.heatmap(corr, ax=ax); ax.set_title("Correlation Heatmap")
        saved.append(save_plot(fig, f"corr_heatmap_{use or 'auto'}.png"))
    work = df.sample(min(len(df), sample_n), random_state=42)
    num_cols = work.select_dtypes(include=[np.number]).columns.tolist()[:6]
    if len(num_cols) >= 2:
        pd.plotting.scatter_matrix(work[num_cols], diagonal='kde', figsize=(10,8))
        fig = plt.gcf(); saved.append(save_plot(fig, f"scatter_matrix_{use or 'auto'}.png"))
    return json.dumps({"use": use or "auto", "artifacts": saved}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[bi_multi_analysis_tool],
        instructions=("You are the Bi/Multivariate agent. Produce heatmap & scatter matrix for the selected split."),
    )
