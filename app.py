import io
import zipfile
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

from core.preprocessing import load_builtin_dataset, infer_task_type, preprocess_dataset
from core.ensembles import (
    train_and_evaluate,
    load_or_build_baselines,
    predict_with_artifact,
    compute_classification_metrics,
    DEFAULT_CONFIGS,
)
from core.scratch_models import plot_custom_tree

st.set_page_config(page_title="Ensemble & GA-NN Studio", layout="wide", initial_sidebar_state="expanded")

PALETTE = ["#E07A5F", "#52B788", "#F2CC8F", "#5C9EAD", "#D4A373", "#84A98C", "#E76F51"]

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background-color: #0D1016;
        color: #E2E8F0;
    }

    section[data-testid="stSidebar"] {
        background-color: #131720;
        border-right: 1px solid #222836;
    }

    .studio-banner {
        background: #141822;
        border: 1px solid #232A38;
        border-left: 4px solid #E07A5F;
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }

    .studio-title {
        font-size: 1.5rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.03em;
    }

    .studio-sub {
        font-size: 0.86rem;
        color: #94A3B8;
        margin: 4px 0 0 0;
    }

    .badge-row {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }

    .studio-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 5px 11px;
        border-radius: 6px;
        background-color: #1B212E;
        border: 1px solid #2B3447;
        color: #CBD5E1;
    }

    .studio-badge.accent {
        border-color: #E07A5F;
        color: #F4A28C;
        background-color: #261918;
    }

    .studio-badge.sage {
        border-color: #52B788;
        color: #8CE0B8;
        background-color: #152620;
    }

    .audit-strip {
        background: #131823;
        border: 1px solid #253042;
        border-left: 4px solid #5C9EAD;
        border-radius: 10px;
        padding: 12px 18px;
        margin: 12px 0;
        font-size: 0.85rem;
        color: #CBD5E1;
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        align-items: center;
    }

    .champion-strip {
        background: #141C24;
        border: 1px solid #273747;
        border-left: 4px solid #52B788;
        border-radius: 10px;
        padding: 12px 18px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }

    div[data-testid="stMetric"] {
        background-color: #141822;
        border: 1px solid #232A38;
        border-top: 2px solid #E07A5F;
        border-radius: 10px;
        padding: 13px 16px;
    }

    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        color: #F8FAFC !important;
        font-size: 1.4rem !important;
        font-weight: 700 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #131720;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #222836;
    }

    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 7px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0 16px;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1F2636 !important;
        color: #F8FAFC !important;
        border: 1px solid #323D54 !important;
    }

    .stButton > button[kind="primary"] {
        background-color: #E07A5F;
        color: #0D1016;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1rem;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #EC8C72;
        color: #0D1016;
    }

    .stButton > button {
        border-radius: 8px;
        border: 1px solid #2B3447;
        background-color: #181D29;
        color: #E2E8F0;
        font-weight: 600;
    }

    .stButton > button:hover {
        border-color: #E07A5F;
        color: #F8FAFC;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_ax(ax, fig):
    fig.patch.set_facecolor("#11141B")
    ax.set_facecolor("#161B26")
    ax.tick_params(colors="#94A3B8", labelsize=9)
    ax.xaxis.label.set_color("#CBD5E1")
    ax.yaxis.label.set_color("#CBD5E1")
    ax.title.set_color("#F8FAFC")
    ax.title.set_fontsize(11)
    ax.title.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_color("#252D3D")
    ax.grid(True, linestyle="--", alpha=0.22, color="#64748B")


@st.cache_data
def get_cached_builtin(name):
    return load_builtin_dataset(name)


@st.cache_data
def get_cached_preprocessed(df, target_col, task_type, test_size, num_impute_strategy, col_null_threshold):
    return preprocess_dataset(
        df,
        target_col,
        task_type,
        test_size=test_size,
        num_impute_strategy=num_impute_strategy,
        col_null_threshold=col_null_threshold,
    )


@st.cache_data
def build_report_bundle_zip(cache_sig, comp_df, task_type, feature_names):
    history = st.session_state["history"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"metrics_comparison_{task_type}.csv", comp_df.to_csv(index=False))

        metric_cols = [c for c in comp_df.columns if c not in ["Model", "Time (s)"]]
        fig_c, ax_c = plt.subplots(figsize=(9.0, 4.8), dpi=220)
        style_ax(ax_c, fig_c)
        x = np.arange(len(comp_df))
        width = 0.76 / len(metric_cols)
        for idx_m, m_name in enumerate(metric_cols):
            ax_c.bar(x + idx_m * width, comp_df[m_name], width=width, label=m_name, color=PALETTE[idx_m % len(PALETTE)])
        ax_c.set_xticks(x + width * (len(metric_cols) - 1) / 2)
        ax_c.set_xticklabels(comp_df["Model"], rotation=24, ha="right")
        ax_c.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
        ax_c.set_title("Model Performance Comparison")
        plt.tight_layout()
        img_comp = io.BytesIO()
        fig_c.savefig(img_comp, format="png", dpi=220, bbox_inches="tight")
        plt.close(fig_c)
        zf.writestr(f"chart_comparison_{task_type}.png", img_comp.getvalue())

        ga_items = [r for r in history if r.get("ga_info") is not None]
        if ga_items:
            ga = ga_items[-1]["ga_info"]
            fig_g, ax_g = plt.subplots(figsize=(8.5, 4.2), dpi=220)
            style_ax(ax_g, fig_g)
            gens = np.arange(1, len(ga["best_history"]) + 1)
            ax_g.plot(gens, ga["best_history"], color="#E07A5F", linewidth=2.4, label="Best Fitness")
            ax_g.plot(gens, ga["avg_history"], color="#52B788", linestyle="--", linewidth=2.0, label="Average Fitness")
            ax_g.set_xlabel("Generation")
            ax_g.set_ylabel("Fitness")
            ax_g.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
            ax_g.set_title("GA-Neural Network Fitness Evolution")
            plt.tight_layout()
            img_ga = io.BytesIO()
            fig_g.savefig(img_ga, format="png", dpi=220, bbox_inches="tight")
            plt.close(fig_g)
            zf.writestr(f"chart_ga_fitness_{task_type}.png", img_ga.getvalue())

            fig_d, ax_d = plt.subplots(figsize=(6.0, 4.5), dpi=220)
            style_ax(ax_d, fig_d)
            if task_type == "classification":
                cm = confusion_matrix(ga_items[-1]["y_test"], ga_items[-1]["y_pred"])
                ax_d.imshow(cm, cmap="YlOrBr")
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax_d.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")
                ax_d.set_xlabel("Predicted")
                ax_d.set_ylabel("Actual")
                ax_d.set_title("GA-NN Confusion Matrix")
            else:
                yt, yp = ga_items[-1]["y_test"], ga_items[-1]["y_pred"]
                ax_d.scatter(yt, yp, color="#E07A5F", alpha=0.8)
                ax_d.plot([yt.min(), yt.max()], [yt.min(), yt.max()], "--", color="#52B788", linewidth=2)
                ax_d.set_xlabel("Actual Values")
                ax_d.set_ylabel("Predicted Values")
                ax_d.set_title("GA-NN Predicted vs. Actual")
            plt.tight_layout()
            img_diag = io.BytesIO()
            fig_d.savefig(img_diag, format="png", dpi=220, bbox_inches="tight")
            plt.close(fig_d)
            zf.writestr(f"chart_ga_diagnostics_{task_type}.png", img_diag.getvalue())

        dt_items = [r for r in history if r.get("tree_struct") is not None]
        if dt_items:
            fig_t = plot_custom_tree(dt_items[0]["tree_struct"], feature_names, task_type, max_plot_depth=3)
            img_tree = io.BytesIO()
            fig_t.savefig(img_tree, format="png", dpi=200, bbox_inches="tight")
            plt.close(fig_t)
            zf.writestr(f"chart_decision_tree_{task_type}.png", img_tree.getvalue())

    return buf.getvalue()


if "history" not in st.session_state:
    st.session_state["history"] = []
if "last_run" not in st.session_state:
    st.session_state["last_run"] = None
if "active_dataset_key" not in st.session_state:
    st.session_state["active_dataset_key"] = ""
if "ds_source_mode" not in st.session_state:
    st.session_state["ds_source_mode"] = "Built-in Benchmarks"
if "builtin_choice" not in st.session_state:
    st.session_state["builtin_choice"] = "Breast Cancer (Classification)"
if "test_split_val" not in st.session_state:
    st.session_state["test_split_val"] = 0.20

st.sidebar.markdown("## Model Workbench")
model_name = st.sidebar.selectbox("Algorithm", list(DEFAULT_CONFIGS.keys()))
st.sidebar.markdown("### Hyperparameters")
params = {}

if model_name == "Decision Tree (Scratch)":
    params["max_depth"] = st.sidebar.slider("Max Tree Depth", 1, 15, 4)
    params["min_samples_split"] = st.sidebar.slider("Min Samples Split", 2, 30, 4)
    params["min_samples_leaf"] = st.sidebar.slider("Min Samples Leaf", 1, 20, 2)

elif model_name == "AdaBoost (Scratch)":
    params["n_estimators"] = st.sidebar.slider("Number of Estimators", 5, 120, 35, 5)
    params["learning_rate"] = st.sidebar.slider("Learning Rate", 0.05, 2.0, 0.60, 0.05)
    params["max_depth"] = st.sidebar.slider("Weak Learner Depth", 1, 5, 2)

elif model_name == "Bagging":
    params["n_estimators"] = st.sidebar.slider("Number of Estimators", 10, 150, 50, 10)
    params["max_samples"] = st.sidebar.slider("Max Samples Ratio", 0.2, 1.0, 0.8, 0.1)
    params["max_features"] = st.sidebar.slider("Max Features Ratio", 0.2, 1.0, 0.8, 0.1)
    params["max_depth"] = st.sidebar.slider("Base Tree Depth", 2, 15, 5)

elif model_name == "Gradient Boosting":
    params["n_estimators"] = st.sidebar.slider("Boosting Stages", 10, 200, 60, 10)
    params["learning_rate"] = st.sidebar.slider("Learning Rate", 0.01, 0.5, 0.10, 0.01)
    params["max_depth"] = st.sidebar.slider("Max Tree Depth", 1, 10, 3)
    params["subsample"] = st.sidebar.slider("Subsample Ratio", 0.4, 1.0, 0.85, 0.05)

elif model_name == "XGBoost":
    params["n_estimators"] = st.sidebar.slider("Boosting Rounds", 10, 200, 60, 10)
    params["learning_rate"] = st.sidebar.slider("Learning Rate (Eta)", 0.01, 0.5, 0.10, 0.01)
    params["max_depth"] = st.sidebar.slider("Max Tree Depth", 1, 10, 3)
    params["subsample"] = st.sidebar.slider("Row Subsample", 0.4, 1.0, 0.85, 0.05)

elif model_name == "Stacking":
    params["cv_folds"] = st.sidebar.slider("Cross-Validation Folds", 2, 8, 4)
    params["meta_reg"] = st.sidebar.slider("Meta Regularization (C / Alpha)", 0.1, 10.0, 1.0, 0.1)
    params["passthrough"] = st.sidebar.checkbox("Passthrough Raw Features", value=False)

elif model_name == "GA-Neural Network (Scratch)":
    params["population_size"] = st.sidebar.slider("Population Size", 20, 150, 50, 10)
    params["generations"] = st.sidebar.slider("Generations", 20, 250, 80, 10)
    params["crossover_rate"] = st.sidebar.slider("Crossover Rate", 0.1, 1.0, 0.60, 0.05)
    params["mutation_rate"] = st.sidebar.slider("Mutation Rate", 0.01, 0.50, 0.10, 0.01)
    params["selection_method"] = st.sidebar.selectbox("Selection Operator", ["Roulette Wheel", "Tournament"])
    params["hidden_units"] = st.sidebar.slider("Hidden Layer Width", 8, 32, 16, 4)

st.sidebar.divider()
col_b1, col_b2 = st.sidebar.columns(2)
train_btn = col_b1.button("Train Model", type="primary", use_container_width=True)
clear_btn = col_b2.button("Reset Runs", use_container_width=True)
benchmark_all_btn = st.sidebar.button("Benchmark All 7 Models", use_container_width=True)

st.markdown(
    """
    <div class="studio-banner">
        <div>
            <h1 class="studio-title">Ensemble & Evolutionary Neural Network Studio</h1>
            <p class="studio-sub">Gradient-Free Genetic Optimization vs. Classical & Boosted Ensemble Architectures</p>
        </div>
        <div class="badge-row">
            <span class="studio-badge accent">EVOLUTIONARY WEIGHT OPTIMIZER</span>
            <span class="studio-badge sage">AUTO-PREPROCESSING PIPELINE</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_data, tab_diag, tab_ga, tab_comp, tab_infer = st.tabs(
    [
        "01 · Data & Upload Studio",
        "02 · Diagnostics & Tree X-Ray",
        "03 · GA Evolution Lab",
        "04 · Multi-Model Arena",
        "05 · Live Inference Sandbox",
    ]
)

with tab_data:
    ctrl1, ctrl2, ctrl3 = st.columns([1.1, 1.4, 1.0])
    with ctrl1:
        source_mode = st.radio(
            "Dataset Source",
            ["Built-in Benchmarks", "Upload Custom Dataset"],
            horizontal=True,
            key="ds_source_mode",
        )
    with ctrl2:
        if source_mode == "Built-in Benchmarks":
            builtin_name = st.selectbox(
                "Benchmark Dataset",
                ["Breast Cancer (Classification)", "Diabetes (Regression)"],
                key="builtin_choice",
            )
            uploaded_file = None
        else:
            uploaded_file = st.file_uploader("Upload CSV or Excel (.xlsx)", type=["csv", "xlsx"])
            builtin_name = None
    with ctrl3:
        test_split = st.slider("Test Split Ratio", 0.10, 0.40, 0.20, 0.05, key="test_split_val")

    with st.expander("Preprocessing Pipeline Settings (Missing Values, Column Pruning & StandardScaler)", expanded=False):
        p_set1, p_set2 = st.columns(2)
        with p_set1:
            num_impute_choice = st.selectbox(
                "Numeric Missing Value Strategy (Categorical uses Mode)",
                ["mean", "median"],
                index=0,
            )
        with p_set2:
            null_col_pct = st.slider(
                "Drop Columns With Nulls Above (%)",
                20,
                90,
                50,
                5,
            )

    if source_mode == "Upload Custom Dataset":
        if uploaded_file is None:
            st.info("Upload any CSV or Excel file above. Missing values, categorical columns, and StandardScaler preprocessing run automatically.")
            st.stop()
        raw_df = pd.read_excel(uploaded_file) if uploaded_file.name.endswith(".xlsx") else pd.read_csv(uploaded_file)
        u_col1, u_col2 = st.columns([1.2, 1.0])
        with u_col1:
            target_col = st.selectbox("Select Target Column", raw_df.columns.tolist(), index=len(raw_df.columns) - 1)
        detected_task = infer_task_type(raw_df[target_col])
        with u_col2:
            task_type = st.radio(
                "Problem Type (Auto-Detected)",
                ["classification", "regression"],
                index=0 if detected_task == "classification" else 1,
                horizontal=True,
            )
        dataset_key = f"Custom: {uploaded_file.name} ({target_col})"
        is_builtin = False
    else:
        raw_df, target_col, task_type = get_cached_builtin(builtin_name)
        dataset_key = builtin_name
        is_builtin = True

    data_bundle = get_cached_preprocessed(
        raw_df,
        target_col,
        task_type,
        test_split,
        num_impute_choice,
        null_col_pct / 100.0,
    )
    state_sig = f"{dataset_key}_{task_type}_{test_split}_{num_impute_choice}_{null_col_pct}"

    if st.session_state["active_dataset_key"] != state_sig:
        st.session_state["active_dataset_key"] = state_sig
        if is_builtin and abs(test_split - 0.20) < 1e-6:
            preloaded = load_or_build_baselines(dataset_key, data_bundle, task_type)
            st.session_state["history"] = [item.copy() for item in preloaded]
            st.session_state["last_run"] = preloaded[-1] if preloaded else None
        else:
            st.session_state["history"] = []
            st.session_state["last_run"] = None

    if clear_btn:
        st.session_state["history"] = []
        st.session_state["last_run"] = None

    live_ga_placeholder = st.empty()

    if train_btn:
        if task_type == "classification":
            params["threshold"] = 0.5

        if model_name == "GA-Neural Network (Scratch)":
            def on_ga_step(gen_now, gen_total, best_hist, avg_hist, w1_snap):
                with live_ga_placeholder.container():
                    st.markdown(f"**Live GA Evolution — Generation {gen_now} / {gen_total}  |  Best Fitness: `{best_hist[-1]:.4f}`**")
                    fig_live, axes_live = plt.subplots(1, 2, figsize=(10.5, 2.8), dpi=105, gridspec_kw={"width_ratios": [1.5, 1.0]})
                    style_ax(axes_live[0], fig_live)
                    g_axis = np.arange(1, len(best_hist) + 1)
                    axes_live[0].plot(g_axis, best_hist, color="#E07A5F", linewidth=2.2, label="Best Fitness")
                    axes_live[0].plot(g_axis, avg_hist, color="#52B788", linestyle="--", linewidth=1.8, label="Avg Fitness")
                    axes_live[0].set_xlim(1, gen_total)
                    axes_live[0].set_xlabel("Generation")
                    axes_live[0].set_ylabel("Fitness")
                    axes_live[0].legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9", fontsize=8)
                    axes_live[0].set_title("Live Fitness Convergence")

                    style_ax(axes_live[1], fig_live)
                    axes_live[1].imshow(w1_snap[: min(20, w1_snap.shape[0]), :], aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
                    axes_live[1].set_xlabel("Hidden Neurons")
                    axes_live[1].set_ylabel("Input Features")
                    axes_live[1].set_title("Evolving Layer-1 Weights (W1)")
                    plt.tight_layout()
                    st.pyplot(fig_live)
                    plt.close(fig_live)

            res = train_and_evaluate(model_name, params, data_bundle, task_type, progress_callback=on_ga_step)
            live_ga_placeholder.empty()
        else:
            with st.spinner(f"Training {model_name}..."):
                res = train_and_evaluate(model_name, params, data_bundle, task_type)

        st.session_state["last_run"] = res
        st.session_state["history"] = [r for r in st.session_state["history"] if r["model_name"] != model_name]
        st.session_state["history"].append(res)
        st.toast(f"{model_name} finished in {res['metrics']['Time (s)']}s")

    if benchmark_all_btn:
        with st.spinner("Running full 7-model benchmark suite..."):
            all_runs = []
            for m_name, m_cfg in DEFAULT_CONFIGS.items():
                all_runs.append(train_and_evaluate(m_name, m_cfg.copy(), data_bundle, task_type))
        st.session_state["history"] = all_runs
        st.session_state["last_run"] = all_runs[-1]
        st.toast("All 7 models benchmarked successfully!")

    s = data_bundle["summary"]
    dropped_cols_total = len(s["dropped_high_null_cols"]) + len(s["dropped_constant_cols"]) + len(s["dropped_id_cols"])
    dropped_rows_total = s["dropped_target_rows"] + s["dropped_duplicate_rows"]

    st.markdown(
        f"""
        <div class="audit-strip">
            <span><strong>Preprocessing Audit:</strong></span>
            <span class="studio-badge">Dropped Rows: {dropped_rows_total} (Null Target: {s['dropped_target_rows']}, Duplicates: {s['dropped_duplicate_rows']})</span>
            <span class="studio-badge">Dropped Cols: {dropped_cols_total}</span>
            <span class="studio-badge sage">Imputed Nulls: {s['num_nulls_filled']} Numeric ({s['num_impute_strategy'].upper()}) + {s['cat_nulls_filled']} Cat (MODE)</span>
            <span class="studio-badge accent">StandardScaler: Fitted on Train Only</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clean Samples", s["total_rows"])
    c2.metric("Active Features", s["n_features"])
    c3.metric("Numeric / Categorical", f"{s['num_features']} / {s['cat_features']}")
    c4.metric("Nulls Imputed", s["missing_before"])
    c5.metric("Train / Test Rows", f"{s['train_rows']} / {s['test_rows']}")

    @st.fragment
    def render_data_charts():
        st.markdown("")
        left_d, right_d = st.columns([1.05, 1.25])

        with left_d:
            target_chart = st.selectbox(
                "Target Distribution Chart",
                ["Donut Chart", "Pie Chart", "Bar Chart", "Histogram"],
                key="target_viz_type",
            )
            fig, ax = plt.subplots(figsize=(5.6, 3.9), dpi=110)
            style_ax(ax, fig)

            if task_type == "classification":
                vals, counts = np.unique(data_bundle["y_train"], return_counts=True)
                labels = [data_bundle["class_names"][v] if v < len(data_bundle["class_names"]) else str(v) for v in vals]
                if target_chart in ["Donut Chart", "Pie Chart"]:
                    wedge_w = 0.45 if target_chart == "Donut Chart" else 1.0
                    ax.pie(
                        counts,
                        labels=labels,
                        autopct="%1.1f%%",
                        startangle=90,
                        colors=PALETTE[: len(counts)],
                        wedgeprops=dict(width=wedge_w, edgecolor="#11141B", linewidth=2),
                        textprops=dict(color="#F1F5F9", fontsize=9, fontweight="bold"),
                    )
                    ax.set_title("Class Balance (Train Split)")
                elif target_chart == "Bar Chart":
                    bars = ax.bar(labels, counts, color=PALETTE[: len(counts)], width=0.48, edgecolor="#11141B")
                    for b in bars:
                        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, str(int(b.get_height())), ha="center", color="#F1F5F9", fontsize=9)
                    ax.set_ylabel("Sample Count")
                    ax.set_title("Class Counts (Train Split)")
                else:
                    ax.hist(data_bundle["y_train"], bins=len(vals), color="#E07A5F", edgecolor="#11141B", rwidth=0.65)
                    ax.set_title("Target Histogram")
            else:
                y_tr = data_bundle["y_train"]
                if target_chart in ["Donut Chart", "Pie Chart"]:
                    quartiles = pd.qcut(y_tr, q=4, duplicates="drop")
                    q_counts = quartiles.value_counts()
                    wedge_w = 0.45 if target_chart == "Donut Chart" else 1.0
                    ax.pie(
                        q_counts.values,
                        labels=[str(i) for i in q_counts.index],
                        autopct="%1.1f%%",
                        colors=PALETTE[: len(q_counts)],
                        wedgeprops=dict(width=wedge_w, edgecolor="#11141B", linewidth=2),
                        textprops=dict(color="#F1F5F9", fontsize=8),
                    )
                    ax.set_title("Target Quartile Share")
                elif target_chart == "Bar Chart":
                    hist_vals, bin_edges = np.histogram(y_tr, bins=8)
                    bin_labels = [f"{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}" for i in range(len(hist_vals))]
                    ax.bar(bin_labels, hist_vals, color="#52B788", edgecolor="#11141B")
                    ax.tick_params(axis="x", rotation=30)
                    ax.set_title("Target Binned Frequency")
                else:
                    ax.hist(y_tr, bins=20, color="#52B788", edgecolor="#11141B", alpha=0.92)
                    ax.set_xlabel(target_col)
                    ax.set_ylabel("Frequency")
                    ax.set_title("Continuous Target Distribution")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with right_d:
            feat_viz = st.selectbox(
                "Feature Analysis Visualization",
                ["Standardized Feature Boxplot", "Feature Violin Distribution", "Feature Correlation Matrix"],
                key="feat_viz_mode",
            )
            fig2, ax2 = plt.subplots(figsize=(6.2, 3.9), dpi=110)
            style_ax(ax2, fig2)
            top_k = min(8, data_bundle["X_train"].shape[1])
            short_names = [f[:11] for f in data_bundle["feature_names"][:top_k]]

            if feat_viz == "Standardized Feature Boxplot":
                bp = ax2.boxplot(
                    data_bundle["X_train"][:, :top_k],
                    patch_artist=True,
                )
                ax2.set_xticks(range(1, top_k + 1))
                ax2.set_xticklabels(short_names, rotation=25)
                for patch, color in zip(bp["boxes"], PALETTE * 2):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.78)
                    patch.set_edgecolor("#E2E8F0")
                for median in bp["medians"]:
                    median.set_color("#FFFFFF")
                    median.set_linewidth(1.8)
                for whisker in bp["whiskers"]:
                    whisker.set_color("#94A3B8")
                for cap in bp["caps"]:
                    cap.set_color("#94A3B8")
                ax2.set_title("Standardized Feature Spread (First 8 Features)")

            elif feat_viz == "Feature Violin Distribution":
                vp = ax2.violinplot(data_bundle["X_train"][:, :top_k], showmeans=True, showmedians=True)
                for body, color in zip(vp["bodies"], PALETTE * 2):
                    body.set_facecolor(color)
                    body.set_edgecolor("#E2E8F0")
                    body.set_alpha(0.75)
                for part in ["cbars", "cmins", "cmaxes", "cmeans", "cmedians"]:
                    if part in vp:
                        vp[part].set_color("#F8FAFC")
                ax2.set_xticks(range(1, top_k + 1))
                ax2.set_xticklabels(short_names, rotation=25)
                ax2.set_title("Feature Density Violin Plot (First 8 Features)")

            else:
                if top_k >= 2:
                    corr = np.corrcoef(data_bundle["X_train"][:, :top_k], rowvar=False)
                    im = ax2.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
                    ax2.set_xticks(range(top_k))
                    ax2.set_yticks(range(top_k))
                    ax2.set_xticklabels(short_names, rotation=35, ha="right")
                    ax2.set_yticklabels(short_names)
                    fig2.colorbar(im, ax=ax2, fraction=0.046)
                    ax2.set_title("Feature Correlation Matrix")
                else:
                    ax2.text(0.5, 0.5, "Need at least 2 features for correlation matrix", ha="center", color="#F1F5F9")

            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    render_data_charts()

    with st.expander("Inspect Raw Dataset vs. Scaled Feature Matrix & Download Clean CSV", expanded=False):
        p1, p2 = st.columns(2)
        p1.markdown("**Raw Uploaded / Loaded Sample (First 10 Rows)**")
        p1.dataframe(raw_df.head(10), use_container_width=True)
        p2.markdown("**Preprocessed & Standardized Features (Train)**")
        scaled_df = pd.DataFrame(data_bundle["X_train"], columns=data_bundle["feature_names"])
        scaled_df["target"] = data_bundle["y_train"]
        p2.dataframe(scaled_df.head(10), use_container_width=True)
        st.download_button(
            "Download Cleaned & Scaled Dataset (CSV)",
            data=scaled_df.to_csv(index=False).encode("utf-8"),
            file_name=f"cleaned_scaled_{task_type}.csv",
            mime="text/csv",
        )

with tab_diag:
    @st.fragment
    def render_diagnostics_tab():
        run = st.session_state["last_run"]
        if run is None:
            st.info("Select an algorithm in the sidebar and click Train Model to inspect diagnostics.")
            return

        top_diag_l, top_diag_r = st.columns([1.4, 1.0])
        with top_diag_l:
            st.markdown(f"### Active Model: `{run['model_name']}`")

        active_threshold = run["params"].get("threshold", 0.5)
        if run["task_type"] == "classification" and run["y_proba"] is not None and run["y_proba"].shape[1] == 2:
            with top_diag_r:
                active_threshold = st.slider(
                    "Instant Decision Threshold (0ms Recalculation)",
                    0.05,
                    0.95,
                    float(active_threshold),
                    0.05,
                    key=f"live_thresh_{run['model_name']}_{state_sig}",
                )
            active_y_pred, active_metrics = compute_classification_metrics(
                run["y_test"], run["y_proba"], threshold=active_threshold, elapsed=run["metrics"]["Time (s)"]
            )
            run["y_pred"] = active_y_pred
            run["metrics"] = active_metrics
            run["params"]["threshold"] = active_threshold
        else:
            active_y_pred = run["y_pred"]
            active_metrics = run["metrics"]

        baseline_dt = next((r for r in st.session_state["history"] if r["model_name"] == "Decision Tree (Scratch)"), None)
        m_cols = st.columns(len(active_metrics))
        for col, (k, v) in zip(m_cols, active_metrics.items()):
            delta_str = None
            if baseline_dt is not None and run["model_name"] != "Decision Tree (Scratch)" and k in baseline_dt["metrics"] and k != "Time (s)":
                diff = v - baseline_dt["metrics"][k]
                delta_str = f"{diff:+.4f} vs DT"
            delta_color = "inverse" if k in ["MAE", "MSE", "RMSE"] else "normal"
            col.metric(
                k,
                f"{v:.4f}" if isinstance(v, float) and k != "Time (s)" else f"{v}s",
                delta=delta_str,
                delta_color=delta_color,
            )

        st.markdown("")
        d_left, d_right = st.columns(2)
        if run["task_type"] == "classification":
            with d_left:
                diag_choice = st.selectbox(
                    "Primary Classification Chart",
                    ["Confusion Matrix", "ROC & Precision-Recall Curves", "Prediction Outcome Donut"],
                )
                fig, ax = plt.subplots(figsize=(5.6, 3.9), dpi=110)
                style_ax(ax, fig)

                if diag_choice == "Confusion Matrix":
                    cm = confusion_matrix(run["y_test"], active_y_pred)
                    im = ax.imshow(cm, cmap="YlOrBr")
                    for i in range(cm.shape[0]):
                        for j in range(cm.shape[1]):
                            ax.text(
                                j,
                                i,
                                str(cm[i, j]),
                                ha="center",
                                va="center",
                                color="#0D1016" if cm[i, j] > cm.max() * 0.5 else "#F8FAFC",
                                fontsize=13,
                                fontweight="bold",
                            )
                    ax.set_xlabel("Predicted Class")
                    ax.set_ylabel("Actual Class")
                    ax.set_title(f"Confusion Matrix (Threshold = {active_threshold:.2f})")
                    fig.colorbar(im, ax=ax, fraction=0.046)

                elif diag_choice == "ROC & Precision-Recall Curves":
                    if run["y_proba"].shape[1] == 2:
                        fpr, tpr, _ = roc_curve(run["y_test"], run["y_proba"][:, 1])
                        prec, rec, _ = precision_recall_curve(run["y_test"], run["y_proba"][:, 1])
                        ax.plot(fpr, tpr, color="#E07A5F", linewidth=2.3, label=f"ROC Curve (AUC = {auc(fpr, tpr):.3f})")
                        ax.plot(rec, prec, color="#52B788", linewidth=2.3, label="Precision-Recall Curve")
                        ax.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1)
                        ax.set_xlabel("False Positive Rate / Recall")
                        ax.set_ylabel("True Positive Rate / Precision")
                        ax.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
                        ax.set_title("ROC & PR Tradeoff Curves")
                    else:
                        ax.text(0.5, 0.5, "ROC Curve available for binary tasks", ha="center", color="#F1F5F9")

                else:
                    correct = int(np.sum(run["y_test"] == active_y_pred))
                    wrong = int(len(run["y_test"]) - correct)
                    ax.pie(
                        [correct, wrong],
                        labels=["Correct Predictions", "Misclassified"],
                        autopct="%1.1f%%",
                        colors=["#52B788", "#E07A5F"],
                        wedgeprops=dict(width=0.45, edgecolor="#11141B", linewidth=2),
                        textprops=dict(color="#F1F5F9", fontweight="bold"),
                    )
                    ax.set_title("Test Set Accuracy Breakdown")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with d_right:
                right_clf_view = st.selectbox(
                    "Secondary Diagnostic View",
                    ["Probability Separation vs. Threshold", "Top-10 Feature Importance"],
                )
                fig_p, ax_p = plt.subplots(figsize=(5.6, 3.9), dpi=110)
                style_ax(ax_p, fig_p)
                if right_clf_view == "Probability Separation vs. Threshold" and run["y_proba"].shape[1] == 2:
                    p1 = run["y_proba"][:, 1]
                    ax_p.hist(p1[run["y_test"] == 0], bins=18, alpha=0.78, color="#E07A5F", label="Actual Class 0")
                    ax_p.hist(p1[run["y_test"] == 1], bins=18, alpha=0.78, color="#52B788", label="Actual Class 1")
                    ax_p.axvline(active_threshold, color="#F2CC8F", linestyle="--", linewidth=2.2, label=f"Threshold ({active_threshold:.2f})")
                    ax_p.set_xlabel("Predicted Probability (Class 1)")
                    ax_p.set_ylabel("Sample Count")
                    ax_p.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
                    ax_p.set_title("Confidence Distribution vs. Threshold")
                elif run.get("feature_importance") is not None:
                    imp = run["feature_importance"]
                    top_n = min(10, len(imp))
                    idx_sorted = np.argsort(imp)[-top_n:]
                    ax_p.barh([data_bundle["feature_names"][i][:18] for i in idx_sorted], imp[idx_sorted], color="#5C9EAD")
                    ax_p.set_xlabel("Relative Importance")
                    ax_p.set_title(f"Top-{top_n} Predictive Features")
                plt.tight_layout()
                st.pyplot(fig_p)
                plt.close(fig_p)

        else:
            with d_left:
                reg_viz = st.selectbox(
                    "Primary Regression Chart",
                    ["Predicted vs. Actual Scatter", "Residuals Error Histogram", "Residuals vs. Fitted Values"],
                )
                fig, ax = plt.subplots(figsize=(5.6, 3.9), dpi=110)
                style_ax(ax, fig)
                yt = run["y_test"]
                yp = active_y_pred

                if reg_viz == "Predicted vs. Actual Scatter":
                    ax.scatter(yt, yp, color="#E07A5F", alpha=0.78, edgecolors="#11141B", s=48)
                    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
                    ax.plot([mn, mx], [mn, mx], "--", color="#52B788", linewidth=2.2, label="Ideal Fit (y = x)")
                    ax.set_xlabel("Actual Values")
                    ax.set_ylabel("Predicted Values")
                    ax.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
                    ax.set_title("Predicted vs. Actual")
                elif reg_viz == "Residuals Error Histogram":
                    residuals = yt - yp
                    ax.hist(residuals, bins=20, color="#F2CC8F", edgecolor="#11141B")
                    ax.axvline(0.0, color="#E07A5F", linestyle="--", linewidth=2.0)
                    ax.set_xlabel("Residual (Actual - Predicted)")
                    ax.set_ylabel("Frequency")
                    ax.set_title("Residuals Error Distribution")
                else:
                    residuals = yt - yp
                    ax.scatter(yp, residuals, color="#5C9EAD", alpha=0.78, s=48)
                    ax.axhline(0.0, color="#E07A5F", linestyle="--", linewidth=2.0)
                    ax.set_xlabel("Predicted Values")
                    ax.set_ylabel("Residuals")
                    ax.set_title("Residuals vs. Fitted")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with d_right:
                right_reg_view = st.selectbox(
                    "Secondary Regression View",
                    ["Test Sample Trajectory (First 35 Points)", "Top-10 Feature Importance"],
                )
                fig_t, ax_t = plt.subplots(figsize=(5.6, 3.9), dpi=110)
                style_ax(ax_t, fig_t)
                if right_reg_view == "Test Sample Trajectory (First 35 Points)":
                    k_pts = min(35, len(run["y_test"]))
                    ax_t.plot(range(k_pts), run["y_test"][:k_pts], marker="o", markersize=4.5, color="#52B788", label="Actual")
                    ax_t.plot(range(k_pts), active_y_pred[:k_pts], marker="s", markersize=4.5, color="#E07A5F", label="Predicted")
                    ax_t.set_xlabel("Test Sample Index")
                    ax_t.set_ylabel("Target Value")
                    ax_t.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
                    ax_t.set_title("Actual vs. Predicted Sequence")
                elif run.get("feature_importance") is not None:
                    imp = run["feature_importance"]
                    top_n = min(10, len(imp))
                    idx_sorted = np.argsort(imp)[-top_n:]
                    ax_t.barh([data_bundle["feature_names"][i][:18] for i in idx_sorted], imp[idx_sorted], color="#5C9EAD")
                    ax_t.set_xlabel("Relative Importance")
                    ax_t.set_title(f"Top-{top_n} Predictive Features")
                plt.tight_layout()
                st.pyplot(fig_t)
                plt.close(fig_t)

        if run["tree_struct"] is not None:
            st.divider()
            st.markdown("### Internal Decision Tree X-Ray (`Plot Tree`)")
            plot_depth = st.slider("Inspect Tree Depth", 1, 4, 3)
            fig_tree = plot_custom_tree(run["tree_struct"], data_bundle["feature_names"], run["task_type"], max_plot_depth=plot_depth)
            st.pyplot(fig_tree)
            plt.close(fig_tree)

    render_diagnostics_tab()

with tab_ga:
    @st.fragment
    def render_ga_tab():
        ga_runs = [r for r in st.session_state["history"] if r["ga_info"] is not None]
        if not ga_runs:
            st.info("Train 'GA-Neural Network (Scratch)' from the sidebar to watch live fitness evolution and inspect evolved weights.")
            return

        ga_run = ga_runs[-1]
        ga = ga_run["ga_info"]
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Peak Fitness", f"{max(ga['best_history']):.4f}")
        g2.metric("Final Avg Fitness", f"{ga['avg_history'][-1]:.4f}")
        g3.metric("Selection Operator", ga_run["params"]["selection_method"])
        g4.metric("Chromosome Weights", ga.get("n_weights", len(ga["chromosome"])))

        st.markdown("")
        ga_chart_style = st.selectbox(
            "Evolutionary Visualization Style",
            ["Best vs. Average Fitness + Weight Heatmap", "Generation Bars + Elite Trajectory", "Final Population Fitness Distribution"],
        )
        fig_ga, ax_ga = plt.subplots(figsize=(9.6, 4.0), dpi=110)
        gens = np.arange(1, len(ga["best_history"]) + 1)

        if ga_chart_style == "Best vs. Average Fitness + Weight Heatmap":
            fig_ga.clf()
            ax1, ax2 = fig_ga.subplots(1, 2, gridspec_kw={"width_ratios": [1.55, 1.0]})
            style_ax(ax1, fig_ga)
            ax1.plot(gens, ga["best_history"], color="#E07A5F", linewidth=2.5, label="Best Individual Fitness")
            ax1.plot(gens, ga["avg_history"], color="#52B788", linewidth=2.0, linestyle="--", label="Population Avg Fitness")
            ax1.fill_between(gens, ga["avg_history"], ga["best_history"], color="#E07A5F", alpha=0.14)
            ax1.set_xlabel("Generation")
            ax1.set_ylabel("Fitness  1 / (1 + Loss)")
            ax1.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
            ax1.set_title("GA Fitness Convergence Curve")

            style_ax(ax2, fig_ga)
            w1_mat = ga.get("w1_matrix")
            if w1_mat is not None:
                im = ax2.imshow(w1_mat[: min(20, w1_mat.shape[0]), :], aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
                fig_ga.colorbar(im, ax=ax2, fraction=0.046)
                ax2.set_xlabel("Hidden Layer Neurons")
                ax2.set_ylabel("Input Features")
                ax2.set_title("Evolved Input Weights (W1)")
        elif ga_chart_style == "Generation Bars + Elite Trajectory":
            style_ax(ax_ga, fig_ga)
            ax_ga.bar(gens, ga["avg_history"], color="#5C9EAD", alpha=0.45, label="Population Avg")
            ax_ga.plot(gens, ga["best_history"], color="#F2CC8F", linewidth=2.4, label="Best Individual")
            ax_ga.set_xlabel("Generation")
            ax_ga.set_ylabel("Fitness")
            ax_ga.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
            ax_ga.set_title("Generation Fitness Bars vs. Elite Convergence")
        else:
            style_ax(ax_ga, fig_ga)
            ax_ga.hist(ga["final_fitness_pop"], bins=15, color="#52B788", edgecolor="#11141B")
            ax_ga.set_xlabel("Chromosome Fitness")
            ax_ga.set_ylabel("Individuals Count")
            ax_ga.set_title("Final Generation Population Diversity")

        plt.tight_layout()
        st.pyplot(fig_ga)
        plt.close(fig_ga)

    render_ga_tab()

with tab_comp:
    @st.fragment
    def render_arena_tab():
        history = st.session_state["history"]
        if not history:
            st.info("Click 'Benchmark All 7 Models' in the sidebar to compare GA-NN against all ensemble algorithms.")
            return

        rows = []
        for item in history:
            row = {"Model": item["model_name"]}
            row.update(item["metrics"])
            rows.append(row)
        comp_df = pd.DataFrame(rows)

        primary_key = "F1" if task_type == "classification" else "R2"
        best_row = comp_df.loc[comp_df[primary_key].idxmax()]
        ga_match = comp_df[comp_df["Model"] == "GA-Neural Network (Scratch)"]
        ga_note = ""
        if not ga_match.empty:
            ga_score = float(ga_match.iloc[0][primary_key])
            ga_note = f"  |  GA-NN {primary_key}: {ga_score:.4f}"

        st.markdown(
            f"""
            <div class="champion-strip">
                <div><strong>Top Performing Model:</strong> {best_row['Model']} ({primary_key} = {best_row[primary_key]:.4f}{ga_note})</div>
                <span class="studio-badge sage">FASTEST: {comp_df.loc[comp_df['Time (s)'].idxmin()]['Model']} ({comp_df['Time (s)'].min()}s)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        arena_mode = st.radio(
            "Arena View Mode",
            ["All Models Benchmark", "Head-to-Head Duel (2 Models)"],
            horizontal=True,
        )

        if arena_mode == "All Models Benchmark":
            c_left, c_right = st.columns([1.3, 1.0])
            with c_left:
                comp_style = st.selectbox(
                    "Comparison Chart Type",
                    ["Grouped Bar Chart", "Lollipop Leaderboard", "Radar / Spider Profile", "Metric Share Donut"],
                )
                metric_cols = [c for c in comp_df.columns if c not in ["Model", "Time (s)"]]
                fig_c, ax_c = plt.subplots(figsize=(6.6, 4.2), dpi=110)

                if comp_style == "Radar / Spider Profile" and len(metric_cols) >= 3:
                    fig_c.clf()
                    ax_r = fig_c.add_subplot(111, polar=True)
                    fig_c.patch.set_facecolor("#11141B")
                    ax_r.set_facecolor("#161B26")
                    angles = np.linspace(0, 2 * np.pi, len(metric_cols), endpoint=False).tolist()
                    angles += angles[:1]
                    norm_df = comp_df[metric_cols].copy()
                    for col in metric_cols:
                        mx = norm_df[col].max()
                        norm_df[col] = norm_df[col] / mx if mx > 0 else 0
                    for idx_r, r_row in norm_df.iterrows():
                        vals = r_row.tolist() + [r_row.tolist()[0]]
                        color = PALETTE[idx_r % len(PALETTE)]
                        ax_r.plot(angles, vals, linewidth=2.1, color=color, label=comp_df.loc[idx_r, "Model"])
                        ax_r.fill(angles, vals, color=color, alpha=0.12)
                    ax_r.set_xticks(angles[:-1])
                    ax_r.set_xticklabels(metric_cols, color="#F1F5F9", fontsize=9, fontweight="bold")
                    ax_r.tick_params(colors="#94A3B8", labelsize=7)
                    ax_r.legend(
                        loc="upper right",
                        bbox_to_anchor=(1.35, 1.12),
                        facecolor="#161B26",
                        edgecolor="#252D3D",
                        labelcolor="#F1F5F9",
                        fontsize=8,
                    )
                    ax_r.set_title("Normalized Multi-Metric Profile", color="#F8FAFC", pad=18, fontweight="bold")

                elif comp_style == "Grouped Bar Chart":
                    style_ax(ax_c, fig_c)
                    x = np.arange(len(comp_df))
                    width = 0.76 / len(metric_cols)
                    for idx_m, m_name in enumerate(metric_cols):
                        ax_c.bar(x + idx_m * width, comp_df[m_name], width=width, label=m_name, color=PALETTE[idx_m % len(PALETTE)])
                    ax_c.set_xticks(x + width * (len(metric_cols) - 1) / 2)
                    ax_c.set_xticklabels(comp_df["Model"], rotation=24, ha="right")
                    ax_c.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
                    ax_c.set_title("GA-Neural Network vs. Ensemble Learners")

                elif comp_style == "Lollipop Leaderboard":
                    style_ax(ax_c, fig_c)
                    primary_metric = st.selectbox("Sort Metric", metric_cols)
                    sorted_df = comp_df.sort_values(primary_metric, ascending=True)
                    ax_c.hlines(y=sorted_df["Model"], xmin=0, xmax=sorted_df[primary_metric], color="#52B788", linewidth=2.6)
                    ax_c.scatter(sorted_df[primary_metric], sorted_df["Model"], color="#E07A5F", s=95, zorder=3)
                    ax_c.set_xlabel(primary_metric)
                    ax_c.set_title(f"Model Ranking by {primary_metric}")

                else:
                    style_ax(ax_c, fig_c)
                    primary_metric = st.selectbox("Share Metric", metric_cols)
                    vals = np.maximum(comp_df[primary_metric].values, 1e-6)
                    ax_c.pie(
                        vals,
                        labels=comp_df["Model"],
                        autopct="%1.1f%%",
                        colors=PALETTE[: len(vals)],
                        wedgeprops=dict(width=0.45, edgecolor="#11141B", linewidth=2),
                        textprops=dict(color="#F1F5F9", fontsize=8),
                    )
                    ax_c.set_title(f"Relative {primary_metric} Share")

                plt.tight_layout()
                st.pyplot(fig_c)
                plt.close(fig_c)

            with c_right:
                st.markdown("### Benchmark Leaderboard")
                st.dataframe(comp_df, use_container_width=True, hide_index=True)
                cache_sig = f"{state_sig}_{len(history)}_{round(float(comp_df[primary_key].sum()), 5)}"
                bundle_bytes = build_report_bundle_zip(cache_sig, comp_df, task_type, data_bundle["feature_names"])
                st.download_button(
                    "Download Full PDF Report Assets (ZIP: Charts + CSV)",
                    data=bundle_bytes,
                    file_name=f"report_assets_{task_type}.zip",
                    mime="application/zip",
                    type="primary",
                    use_container_width=True,
                )

        else:
            model_names = [r["model_name"] for r in history]
            default_b = model_names.index("GA-Neural Network (Scratch)") if "GA-Neural Network (Scratch)" in model_names else min(1, len(model_names) - 1)
            duel_c1, duel_c2 = st.columns(2)
            with duel_c1:
                m_a_name = st.selectbox("Contender A", model_names, index=0)
            with duel_c2:
                m_b_name = st.selectbox("Contender B", model_names, index=default_b)

            run_a = next(r for r in history if r["model_name"] == m_a_name)
            run_b = next(r for r in history if r["model_name"] == m_b_name)

            metric_keys = [k for k in run_a["metrics"].keys() if k != "Time (s)"]
            d_cols = st.columns(len(metric_keys))
            for col, mk in zip(d_cols, metric_keys):
                va = run_a["metrics"][mk]
                vb = run_b["metrics"][mk]
                diff = vb - va
                inv = "inverse" if mk in ["MAE", "MSE", "RMSE"] else "normal"
                col.metric(f"{mk} ({m_b_name[:12]})", f"{vb:.4f}", delta=f"{diff:+.4f} vs A", delta_color=inv)

            fig_duel, ax_duel = plt.subplots(figsize=(9.5, 3.8), dpi=110)
            style_ax(ax_duel, fig_duel)
            x_d = np.arange(len(metric_keys))
            ax_duel.bar(x_d - 0.18, [run_a["metrics"][k] for k in metric_keys], width=0.36, color="#5C9EAD", label=m_a_name)
            ax_duel.bar(x_d + 0.18, [run_b["metrics"][k] for k in metric_keys], width=0.36, color="#E07A5F", label=m_b_name)
            ax_duel.set_xticks(x_d)
            ax_duel.set_xticklabels(metric_keys)
            ax_duel.legend(facecolor="#161B26", edgecolor="#252D3D", labelcolor="#F1F5F9")
            ax_duel.set_title(f"Head-to-Head Duel: {m_a_name} vs. {m_b_name}")
            plt.tight_layout()
            st.pyplot(fig_duel)
            plt.close(fig_duel)

    render_arena_tab()

with tab_infer:
    @st.fragment
    def render_infer_tab():
        run = st.session_state["last_run"]
        if run is None or "model_obj" not in run:
            st.info("Train a model first to test single-sample real-time inference.")
            return

        st.markdown(f"### Live Single-Sample Inference — `{run['model_name']}`")
        f_names = data_bundle["feature_names"]
        f_stats = data_bundle["feature_stats"]

        sample_idx = st.number_input("Load Preset Values from Test Sample Index", min_value=0, max_value=len(data_bundle["X_test"]) - 1, value=0)
        raw_preset = data_bundle["scaler"].inverse_transform(data_bundle["X_test"][sample_idx].reshape(1, -1))[0]

        input_vals = []
        cols_grid = st.columns(3)
        for idx, fname in enumerate(f_names):
            st_info = f_stats[fname]
            step_val = max((st_info["max"] - st_info["min"]) / 100.0, 1e-4)
            with cols_grid[idx % 3]:
                val = st.number_input(
                    fname,
                    value=float(raw_preset[idx]),
                    step=float(step_val),
                    format="%.4f",
                    key=f"inf_{dataset_key}_{sample_idx}_{idx}",
                )
                input_vals.append(val)

        x_custom_scaled = data_bundle["scaler"].transform(np.array(input_vals, dtype=np.float64).reshape(1, -1))
        pred_out, proba_out = predict_with_artifact(run, x_custom_scaled)

        st.divider()
        r_col1, r_col2 = st.columns(2)
        if run["task_type"] == "classification":
            pred_cls = int(pred_out[0])
            cls_label = data_bundle["class_names"][pred_cls] if pred_cls < len(data_bundle["class_names"]) else str(pred_cls)
            actual_cls = int(data_bundle["y_test"][sample_idx])
            actual_label = data_bundle["class_names"][actual_cls] if actual_cls < len(data_bundle["class_names"]) else str(actual_cls)
            r_col1.metric("Predicted Class", f"{cls_label} (Class {pred_cls})")
            r_col2.metric("Ground Truth (Test Sample)", f"{actual_label} (Class {actual_cls})")
            if proba_out is not None:
                prob_df = pd.DataFrame(
                    {"Class": [data_bundle["class_names"][i] if i < len(data_bundle["class_names"]) else str(i) for i in range(proba_out.shape[1])], "Probability": proba_out[0]}
                )
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
        else:
            r_col1.metric("Predicted Target Value", f"{float(pred_out[0]):.4f}")
            r_col2.metric("Actual Test Sample Value", f"{float(data_bundle['y_test'][sample_idx]):.4f}")

    render_infer_tab()
