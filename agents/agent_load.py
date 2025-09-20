import os, re, json, glob
from typing import List, Optional, Dict
from deepagents import create_deep_agent
from langchain.tools import tool
import pandas as pd
from sklearn.model_selection import train_test_split
from .base import CTX, set_df, KEY_CANDIDATES

SUPPORTED_EXTS = (".csv", ".parquet")

def _scan_files(data_dir: str, patterns: Optional[List[str]] = None) -> List[str]:
    files: List[str] = []
    if not os.path.isdir(data_dir):
        raise ValueError(f"data_dir not found: {data_dir}")
    if patterns:
        for pat in patterns:
            files.extend(glob.glob(os.path.join(data_dir, "**", pat), recursive=True))
    else:
        for root, _, fnames in os.walk(data_dir):
            for f in fnames:
                if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS:
                    files.append(os.path.join(root, f))
    return sorted(list({os.path.abspath(p) for p in files}))

def _load_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {ext}")

def _infer_train_test(files: List[str]) -> Dict[str, List[str]]:
    train = [p for p in files if re.search(r"(^|[^a-z])train([^a-z]|$)", os.path.basename(p), re.I)]
    test  = [p for p in files if re.search(r"(^|[^a-z])test([^a-z]|$)",  os.path.basename(p), re.I)]
    val   = [p for p in files if re.search(r"(^|[^a-z])(val|valid|validation)([^a-z]|$)", os.path.basename(p), re.I)]
    return {"train": train, "test": test, "val": val}

def _common_schema(frames: List[pd.DataFrame]) -> bool:
    if not frames:
        return False
    cols0 = set(frames[0].columns)
    return all(set(f.columns) == cols0 for f in frames[1:])

def _choose_merge_key(frames: List[pd.DataFrame]) -> Optional[str]:
    if not frames:
        return None
    common_cols = set(frames[0].columns)
    for f in frames[1:]:
        common_cols &= set(f.columns)
    for k in KEY_CANDIDATES:
        if k in common_cols:
            return k
    if common_cols:
        return list(common_cols)[0]
    return None

@tool("load_data", return_direct=True)
def load_data_tool(payload: str) -> str:
    p = json.loads(payload or "{}")
    data_dir = p.get("data_dir")
    if not data_dir:
        raise ValueError("'data_dir' is required")
    
    # Validate data_dir to prevent path traversal attacks
    data_dir = os.path.abspath(data_dir)
    if ".." in data_dir or not os.path.exists(data_dir):
        raise ValueError("Invalid data_dir: path traversal not allowed or directory does not exist")
    patterns = p.get("patterns")
    merge_on = p.get("merge_on")
    infer_tt = bool(p.get("infer_train_test", True))
    do_random_split = bool(p.get("random_split_if_missing", True))
    split_seed = int(p.get("split_seed", 42))

    files = _scan_files(data_dir, patterns)
    if not files:
        raise ValueError(f"No supported files found in {data_dir}")

    tt = _infer_train_test(files) if infer_tt else {"train": [], "test": [], "val": []}
    info = {"discovered": files, "splits": tt}

    if tt["train"] and tt["test"]:
        train_frames = [_load_any(f) for f in tt["train"]]
        test_frames  = [_load_any(f) for f in tt["test"]]
        if _common_schema(train_frames):
            train_df = pd.concat(train_frames, ignore_index=True)
        else:
            mkey = merge_on or _choose_merge_key(train_frames)
            base = max(train_frames, key=lambda d: len(d))
            for f in train_frames:
                if f is base: continue
                if mkey and mkey in f.columns and mkey in base.columns:
                    base = base.merge(f, on=mkey, how="left")
            train_df = base
        if _common_schema(test_frames):
            test_df = pd.concat(test_frames, ignore_index=True)
        else:
            mkey = merge_on or _choose_merge_key(test_frames)
            base = max(test_frames, key=lambda d: len(d))
            for f in test_frames:
                if f is base: continue
                if mkey and mkey in f.columns and mkey in base.columns:
                    base = base.merge(f, on=mkey, how="left")
            test_df = base
        set_df("train", train_df)
        set_df("test", test_df)
        try:
            common = set(train_df.columns) & set(test_df.columns)
            combined = pd.concat([train_df[list(common)], test_df[list(common)]], ignore_index=True)
        except Exception:
            combined = train_df.copy()
        set_df("combined", combined)
        set_df(None, train_df)
        info.update({"train_rows": int(len(train_df)), "test_rows": int(len(test_df)), "mode": "explicit_splits"})
        CTX.info = info
        return json.dumps(info, indent=2)

    frames = [_load_any(f) for f in files]
    if _common_schema(frames):
        combined = pd.concat(frames, ignore_index=True)
    else:
        mkey = merge_on or _choose_merge_key(frames)
        base = max(frames, key=lambda d: len(d))
        for f in frames:
            if f is base: continue
            if mkey and mkey in f.columns and mkey in base.columns:
                base = base.merge(f, on=mkey, how="left")
        combined = base
    set_df("combined", combined)

    if do_random_split:
        train_df, test_df = train_test_split(combined, test_size=0.2, random_state=split_seed, shuffle=True)
        set_df("train", train_df.reset_index(drop=True))
        set_df("test", test_df.reset_index(drop=True))
        set_df(None, train_df)
        mode = "random_split_80_20"
    else:
        set_df(None, combined)
        mode = "combined_only"

    info.update({
        "combined_rows": int(len(combined)),
        "train_rows": int(len(CTX.train_df)) if CTX.train_df is not None else None,
        "test_rows": int(len(CTX.test_df)) if CTX.test_df is not None else None,
        "mode": mode
    })
    CTX.info = info
    return json.dumps(info, indent=2)

def create_agent():
    return create_deep_agent(
        tools=[load_data_tool],
        instructions=(
            "You are the Load step agent. Auto-discover files, infer train/test if present, "
            "and build DataFrames suitable for downstream steps."
        ),
    )
