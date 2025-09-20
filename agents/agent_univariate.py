import json
import numpy as np
from deepagents import create_deep_agent
from langchain.tools import tool
from .base import select_df, ensure_any_df, save_plot
import matplotlib.pyplot as plt

@tool("univariate_analysis", return_direct=True)
def univariate_analysis_tool(payload: str) -> str:
    """JSON: {"use": "train|test|combined|null", "max_plots": 12} """
    ensure_any_df()
    p = json.loads(payload or "{}")
    use = p.get("use")
    max_plots_raw = p.get("max_plots", 12)
    # Validate max_plots to prevent excessive resource usage
    try:
        max_plots = int(max_plots_raw)
        # Set reasonable limits: minimum 1, maximum 50
        max_plots = max(1, min(max_plots, 50))
    except (ValueError, TypeError):
        max_plots = 12  # Default fallback
    df = select_df(use)
    saved = []
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:max_plots]
    for c in num_cols:
        fig, ax = plt.subplots(); ax.hist(df[c].dropna()); ax.set_title(f"Histogram: {c}")
        saved.append(save_plot(fig, f"hist_{use or 'auto'}_{c}.png"))
        fig, ax = plt.subplots(); ax.boxplot(df[c].dropna(), labels=[c]); ax.set_title(f"Boxplot: {c}")
        saved.append(save_plot(fig, f"box_{use or 'auto'}_{c}.png"))
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()[:max_plots]
    for c in cat_cols:
        fig, ax = plt.subplots(); df[c].value_counts(dropna=False).plot(kind="bar", ax=ax); ax.set_title(f"Count: {c}")
        saved.append(save_plot(fig, f"count_{use or 'auto'}_{c}.png"))
    return json.dumps({"use": use or "auto", "artifacts": saved}, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[univariate_analysis_tool],
        instructions=("You are the Univariate agent. Produce and save basic plots for the selected split."),
    )
