import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, LabelEncoder


def load_builtin_dataset(dataset_name):
    if dataset_name == "Breast Cancer (Classification)":
        raw = load_breast_cancer()
        df = pd.DataFrame(raw.data, columns=raw.feature_names)
        df["target"] = raw.target
        return df, "target", "classification"
    raw = load_diabetes()
    df = pd.DataFrame(raw.data, columns=raw.feature_names)
    df["target"] = raw.target
    return df, "target", "regression"


def infer_task_type(series):
    clean = series.dropna()
    if len(clean) == 0:
        return "classification"
    if clean.dtype == object or str(clean.dtype) == "category" or clean.dtype == bool:
        return "classification"
    n_unique = clean.nunique()
    if n_unique <= 15 and np.all(np.equal(np.mod(clean.values, 1), 0)):
        return "classification"
    return "regression"


def preprocess_dataset(
    df,
    target_col,
    task_type,
    test_size=0.2,
    num_impute_strategy="mean",
    col_null_threshold=0.5,
    random_state=42,
):
    working_df = df.copy()
    initial_rows = len(working_df)
    initial_cols = len(working_df.columns) - 1

    working_df = working_df.replace(r"^\s*$", np.nan, regex=True)

    target_null_mask = working_df[target_col].isna()
    dropped_target_rows = int(target_null_mask.sum())
    working_df = working_df.loc[~target_null_mask].copy()

    before_dedup = len(working_df)
    working_df = working_df.drop_duplicates().copy()
    dropped_duplicate_rows = int(before_dedup - len(working_df))

    X_df = working_df.drop(columns=[target_col]).copy()
    y_raw = working_df[target_col].values

    dropped_high_null_cols = []
    dropped_constant_cols = []
    dropped_id_cols = []

    for col in list(X_df.columns):
        null_ratio = float(X_df[col].isna().mean())
        if null_ratio > col_null_threshold:
            dropped_high_null_cols.append(col)
            X_df = X_df.drop(columns=[col])
            continue

        non_null = X_df[col].dropna()
        if non_null.nunique() <= 1:
            dropped_constant_cols.append(col)
            X_df = X_df.drop(columns=[col])
            continue

        col_lower = str(col).strip().lower()
        if (col_lower == "id" or col_lower.endswith("_id")) and non_null.nunique() == len(non_null):
            dropped_id_cols.append(col)
            X_df = X_df.drop(columns=[col])

    for col in X_df.columns:
        if X_df[col].dtype == object:
            converted = pd.to_numeric(X_df[col], errors="coerce")
            orig_non_null = int(X_df[col].notna().sum())
            conv_non_null = int(converted.notna().sum())
            if orig_non_null > 0 and (conv_non_null / orig_non_null) >= 0.85:
                X_df[col] = converted

    if task_type == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        class_names = [str(c) for c in le.classes_]
        class_counts = np.bincount(y)
        stratify_arg = y if len(np.unique(y)) > 1 and np.min(class_counts) >= 2 else None
    else:
        y = pd.to_numeric(pd.Series(y_raw), errors="coerce").values.astype(np.float64)
        valid_y = ~np.isnan(y)
        if not np.all(valid_y):
            dropped_target_rows += int((~valid_y).sum())
            X_df = X_df.loc[valid_y].copy()
            y = y[valid_y]
        class_names = []
        stratify_arg = None

    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]

    num_nulls_filled = int(X_df[num_cols].isna().sum().sum()) if num_cols else 0
    cat_nulls_filled = int(X_df[cat_cols].isna().sum().sum()) if cat_cols else 0

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
    )

    train_parts = []
    test_parts = []
    feature_names = []

    if num_cols:
        num_imputer = SimpleImputer(strategy=num_impute_strategy)
        train_parts.append(num_imputer.fit_transform(X_train_df[num_cols]))
        test_parts.append(num_imputer.transform(X_test_df[num_cols]))
        feature_names.extend(num_cols)

    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_tr_cat = cat_imputer.fit_transform(X_train_df[cat_cols].astype(str))
        X_te_cat = cat_imputer.transform(X_test_df[cat_cols].astype(str))
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        train_parts.append(encoder.fit_transform(X_tr_cat))
        test_parts.append(encoder.transform(X_te_cat))
        feature_names.extend(cat_cols)

    X_train_raw = np.hstack(train_parts)
    X_test_raw = np.hstack(test_parts)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    y_scaler = None
    if task_type == "regression":
        y_scaler = StandardScaler()
        y_scaler.fit(y_train.reshape(-1, 1))

    feature_stats = {}
    for idx, fname in enumerate(feature_names):
        col_vals = X_train_raw[:, idx]
        feature_stats[fname] = {
            "min": float(np.min(col_vals)),
            "max": float(np.max(col_vals)),
            "median": float(np.median(col_vals)),
        }

    summary = {
        "initial_rows": initial_rows,
        "initial_cols": initial_cols,
        "total_rows": len(X_df),
        "n_features": len(feature_names),
        "num_features": len(num_cols),
        "cat_features": len(cat_cols),
        "missing_before": num_nulls_filled + cat_nulls_filled,
        "num_nulls_filled": num_nulls_filled,
        "cat_nulls_filled": cat_nulls_filled,
        "num_impute_strategy": num_impute_strategy,
        "dropped_target_rows": dropped_target_rows,
        "dropped_duplicate_rows": dropped_duplicate_rows,
        "dropped_high_null_cols": dropped_high_null_cols,
        "dropped_constant_cols": dropped_constant_cols,
        "dropped_id_cols": dropped_id_cols,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "class_names": class_names,
        "scaler": scaler,
        "y_scaler": y_scaler,
        "feature_stats": feature_stats,
        "summary": summary,
    }
