import os
import time
import pickle
import numpy as np
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBClassifier, XGBRegressor
from core.scratch_models import (
    fit_decision_tree,
    predict_decision_tree,
    compute_tree_feature_importance,
    fit_adaboost_scratch,
    predict_adaboost_scratch,
    optimize_nn_with_ga,
    predict_ga_neural_net,
)


DEFAULT_CONFIGS = {
    "Decision Tree (Scratch)": {"max_depth": 4, "min_samples_split": 4, "min_samples_leaf": 2, "threshold": 0.5},
    "AdaBoost (Scratch)": {"n_estimators": 35, "learning_rate": 0.6, "max_depth": 2, "threshold": 0.5},
    "Bagging": {"n_estimators": 50, "max_samples": 0.8, "max_features": 0.8, "max_depth": 5, "threshold": 0.5},
    "Gradient Boosting": {"n_estimators": 60, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.85, "threshold": 0.5},
    "XGBoost": {"n_estimators": 60, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.85, "threshold": 0.5},
    "Stacking": {"cv_folds": 4, "meta_reg": 1.0, "passthrough": False, "threshold": 0.5},
    "GA-Neural Network (Scratch)": {
        "population_size": 50,
        "generations": 80,
        "crossover_rate": 0.6,
        "mutation_rate": 0.1,
        "selection_method": "Roulette Wheel",
        "hidden_units": 16,
        "threshold": 0.5,
    },
}


def compute_classification_metrics(y_test, y_proba, threshold=0.5, elapsed=0.0):
    if y_proba.shape[1] == 2:
        y_pred = (y_proba[:, 1] >= threshold).astype(int)
        avg_mode = "binary"
    else:
        y_pred = np.argmax(y_proba, axis=1)
        avg_mode = "weighted"

    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "F1": float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        "Time (s)": round(float(elapsed), 3),
    }
    return y_pred, metrics


def predict_with_artifact(artifact, X_scaled):
    model_type = artifact["model_name"]
    task_type = artifact["task_type"]
    threshold = artifact["params"].get("threshold", 0.5)
    raw_obj = artifact["model_obj"]

    if model_type == "Decision Tree (Scratch)":
        out = predict_decision_tree(raw_obj, X_scaled)
        if task_type == "classification":
            preds = (out[:, 1] >= threshold).astype(int) if out.shape[1] == 2 else np.argmax(out, axis=1)
            return preds, out
        return out, None

    if model_type == "AdaBoost (Scratch)":
        out = predict_adaboost_scratch(raw_obj, X_scaled)
        if task_type == "classification":
            preds = (out[:, 1] >= threshold).astype(int) if out.shape[1] == 2 else np.argmax(out, axis=1)
            return preds, out
        return out, None

    if model_type == "GA-Neural Network (Scratch)":
        out = predict_ga_neural_net(raw_obj, X_scaled)
        if task_type == "classification":
            preds = (out[:, 1] >= threshold).astype(int) if out.shape[1] == 2 else np.argmax(out, axis=1)
            return preds, out
        return out, None

    if task_type == "classification":
        proba = raw_obj.predict_proba(X_scaled)
        preds = (proba[:, 1] >= threshold).astype(int) if proba.shape[1] == 2 else np.argmax(proba, axis=1)
        return preds, proba

    return raw_obj.predict(X_scaled), None


def train_and_evaluate(model_name, params, data_bundle, task_type, progress_callback=None):
    X_train = data_bundle["X_train"]
    X_test = data_bundle["X_test"]
    y_train = data_bundle["y_train"]
    y_test = data_bundle["y_test"]
    n_features = X_train.shape[1]
    threshold = params.get("threshold", 0.5)

    t0 = time.perf_counter()
    tree_struct = None
    ga_info = None
    y_proba = None
    model_obj = None
    feat_imp = None

    if model_name == "Decision Tree (Scratch)":
        n_classes = len(np.unique(y_train)) if task_type == "classification" else 1
        tree_struct = fit_decision_tree(
            X_train,
            y_train,
            task_type,
            max_depth=int(params["max_depth"]),
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            n_classes=n_classes,
        )
        model_obj = tree_struct
        feat_imp = compute_tree_feature_importance(tree_struct, n_features)
        raw_pred = predict_decision_tree(tree_struct, X_test)
        if task_type == "classification":
            y_proba = raw_pred
        else:
            y_pred = raw_pred

    elif model_name == "AdaBoost (Scratch)":
        model_obj = fit_adaboost_scratch(
            X_train,
            y_train,
            task_type,
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
        )
        if model_obj["learners"]:
            tree_struct = model_obj["learners"][0]
            imp_acc = np.zeros(n_features)
            for t_item, alpha in zip(model_obj["learners"], model_obj["alphas"]):
                imp_acc += abs(float(alpha)) * compute_tree_feature_importance(t_item, n_features)
            feat_imp = imp_acc / (np.sum(imp_acc) + 1e-10)
        raw_pred = predict_adaboost_scratch(model_obj, X_test)
        if task_type == "classification":
            y_proba = raw_pred
        else:
            y_pred = raw_pred

    elif model_name == "Bagging":
        if task_type == "classification":
            model_obj = BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=int(params["max_depth"]), random_state=42),
                n_estimators=int(params["n_estimators"]),
                max_samples=float(params["max_samples"]),
                max_features=float(params["max_features"]),
                random_state=42,
            )
            model_obj.fit(X_train, y_train)
            y_proba = model_obj.predict_proba(X_test)
        else:
            model_obj = BaggingRegressor(
                estimator=DecisionTreeRegressor(max_depth=int(params["max_depth"]), random_state=42),
                n_estimators=int(params["n_estimators"]),
                max_samples=float(params["max_samples"]),
                max_features=float(params["max_features"]),
                random_state=42,
            )
            model_obj.fit(X_train, y_train)
            y_pred = model_obj.predict(X_test)
        n_classes = len(np.unique(y_train)) if task_type == "classification" else 1
        tree_struct = fit_decision_tree(X_train, y_train, task_type, max_depth=int(params["max_depth"]), n_classes=n_classes)
        feat_imp = compute_tree_feature_importance(tree_struct, n_features)

    elif model_name == "Gradient Boosting":
        if task_type == "classification":
            model_obj = GradientBoostingClassifier(
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                max_depth=int(params["max_depth"]),
                subsample=float(params["subsample"]),
                random_state=42,
            )
            model_obj.fit(X_train, y_train)
            y_proba = model_obj.predict_proba(X_test)
        else:
            model_obj = GradientBoostingRegressor(
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                max_depth=int(params["max_depth"]),
                subsample=float(params["subsample"]),
                random_state=42,
            )
            model_obj.fit(X_train, y_train)
            y_pred = model_obj.predict(X_test)
        feat_imp = model_obj.feature_importances_
        n_classes = len(np.unique(y_train)) if task_type == "classification" else 1
        tree_struct = fit_decision_tree(X_train, y_train, task_type, max_depth=int(params["max_depth"]), n_classes=n_classes)

    elif model_name == "XGBoost":
        if task_type == "classification":
            model_obj = XGBClassifier(
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                max_depth=int(params["max_depth"]),
                subsample=float(params["subsample"]),
                eval_metric="logloss",
                random_state=42,
            )
            model_obj.fit(X_train, y_train)
            y_proba = model_obj.predict_proba(X_test)
        else:
            model_obj = XGBRegressor(
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                max_depth=int(params["max_depth"]),
                subsample=float(params["subsample"]),
                random_state=42,
            )
            model_obj.fit(X_train, y_train)
            y_pred = model_obj.predict(X_test)
        feat_imp = model_obj.feature_importances_
        n_classes = len(np.unique(y_train)) if task_type == "classification" else 1
        tree_struct = fit_decision_tree(X_train, y_train, task_type, max_depth=int(params["max_depth"]), n_classes=n_classes)

    elif model_name == "Stacking":
        safe_cv = int(params["cv_folds"])
        if task_type == "classification":
            min_cls = int(np.min(np.bincount(y_train)))
            safe_cv = max(2, min(safe_cv, min_cls))
            estimators = [
                ("dt", DecisionTreeClassifier(max_depth=4, random_state=42)),
                ("gb", GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=42)),
                ("xgb", XGBClassifier(n_estimators=40, max_depth=3, eval_metric="logloss", random_state=42)),
            ]
            model_obj = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(C=float(params["meta_reg"]), max_iter=500),
                cv=safe_cv,
                passthrough=bool(params["passthrough"]),
            )
            model_obj.fit(X_train, y_train)
            y_proba = model_obj.predict_proba(X_test)
        else:
            safe_cv = max(2, min(safe_cv, len(y_train)))
            estimators = [
                ("dt", DecisionTreeRegressor(max_depth=4, random_state=42)),
                ("gb", GradientBoostingRegressor(n_estimators=40, max_depth=3, random_state=42)),
                ("xgb", XGBRegressor(n_estimators=40, max_depth=3, random_state=42)),
            ]
            model_obj = StackingRegressor(
                estimators=estimators,
                final_estimator=Ridge(alpha=float(params["meta_reg"])),
                cv=safe_cv,
                passthrough=bool(params["passthrough"]),
            )
            model_obj.fit(X_train, y_train)
            y_pred = model_obj.predict(X_test)
        feat_imp = model_obj.estimators_[1].feature_importances_
        n_classes = len(np.unique(y_train)) if task_type == "classification" else 1
        tree_struct = fit_decision_tree(X_train, y_train, task_type, max_depth=4, n_classes=n_classes)

    elif model_name == "GA-Neural Network (Scratch)":
        ga_info = optimize_nn_with_ga(
            X_train,
            y_train,
            task_type,
            pop_size=int(params["population_size"]),
            generations=int(params["generations"]),
            crossover_rate=float(params["crossover_rate"]),
            mutation_rate=float(params["mutation_rate"]),
            selection_method=str(params["selection_method"]),
            hidden_units=int(params["hidden_units"]),
            y_scaler=data_bundle["y_scaler"],
            progress_callback=progress_callback,
        )
        model_obj = ga_info
        feat_imp = ga_info["feature_importance"]
        raw_pred = predict_ga_neural_net(ga_info, X_test)
        if task_type == "classification":
            y_proba = raw_pred
        else:
            y_pred = raw_pred

    elapsed = time.perf_counter() - t0

    if task_type == "classification":
        y_pred, metrics = compute_classification_metrics(y_test, y_proba, threshold=threshold, elapsed=elapsed)
    else:
        mse = float(mean_squared_error(y_test, y_pred))
        metrics = {
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_test, y_pred)),
            "Time (s)": round(elapsed, 3),
        }

    return {
        "model_name": model_name,
        "task_type": task_type,
        "metrics": metrics,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "tree_struct": tree_struct,
        "ga_info": ga_info,
        "model_obj": model_obj,
        "feature_importance": feat_imp,
        "params": params.copy(),
    }


def load_or_build_baselines(dataset_key, data_bundle, task_type):
    if os.path.exists("baseline_runs.pkl"):
        with open("baseline_runs.pkl", "rb") as f:
            saved = pickle.load(f)
        if dataset_key in saved and all("feature_importance" in r and "model_obj" in r for r in saved[dataset_key]):
            return saved[dataset_key]

    os.makedirs("saved_runs", exist_ok=True)
    cache_name = "breast_cancer_v7.pkl" if task_type == "classification" else "diabetes_v7.pkl"
    cache_path = os.path.join("saved_runs", cache_name)
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    runs = []
    for name, cfg in DEFAULT_CONFIGS.items():
        runs.append(train_and_evaluate(name, cfg, data_bundle, task_type))
    with open(cache_path, "wb") as f:
        pickle.dump(runs, f)
    return runs
