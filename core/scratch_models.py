import numpy as np
import matplotlib.pyplot as plt


def fit_decision_tree(X, y, task_type, max_depth=4, min_samples_split=4, min_samples_leaf=2, n_classes=2):
    def build_node(X_sub, y_sub, depth):
        n_samples = len(y_sub)
        if task_type == "classification":
            probs = np.bincount(y_sub, minlength=n_classes) / n_samples
            impurity = float(1.0 - np.sum(probs ** 2))
            leaf_val = probs
        else:
            impurity = float(np.var(y_sub))
            leaf_val = float(np.mean(y_sub))

        if depth >= max_depth or n_samples < min_samples_split or impurity < 1e-7 or n_samples < 2 * min_samples_leaf:
            return {"leaf": True, "value": leaf_val, "samples": n_samples, "impurity": impurity}

        best_score = np.inf
        best_feat = None
        best_thresh = None

        for feat in range(X_sub.shape[1]):
            values = np.unique(X_sub[:, feat])
            if len(values) < 2:
                continue
            thresholds = 0.5 * (values[:-1] + values[1:])
            if len(thresholds) > 40:
                thresholds = np.quantile(X_sub[:, feat], np.linspace(0.05, 0.95, 40))

            for thresh in thresholds:
                left_mask = X_sub[:, feat] <= thresh
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left < min_samples_leaf or n_right < min_samples_leaf:
                    continue

                y_left = y_sub[left_mask]
                y_right = y_sub[~left_mask]

                if task_type == "classification":
                    p_l = np.bincount(y_left, minlength=n_classes) / n_left
                    p_r = np.bincount(y_right, minlength=n_classes) / n_right
                    gini_l = 1.0 - np.sum(p_l ** 2)
                    gini_r = 1.0 - np.sum(p_r ** 2)
                    score = (n_left * gini_l + n_right * gini_r) / n_samples
                else:
                    score = (n_left * np.var(y_left) + n_right * np.var(y_right)) / n_samples

                if score < best_score:
                    best_score = score
                    best_feat = feat
                    best_thresh = float(thresh)

        if best_feat is None:
            return {"leaf": True, "value": leaf_val, "samples": n_samples, "impurity": impurity}

        left_mask = X_sub[:, best_feat] <= best_thresh
        return {
            "leaf": False,
            "feature": int(best_feat),
            "threshold": best_thresh,
            "samples": n_samples,
            "impurity": impurity,
            "value": leaf_val,
            "left": build_node(X_sub[left_mask], y_sub[left_mask], depth + 1),
            "right": build_node(X_sub[~left_mask], y_sub[~left_mask], depth + 1),
        }

    return build_node(X, y, 0)


def predict_decision_tree(tree, X):
    predictions = []
    for row in X:
        node = tree
        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        predictions.append(node["value"])
    return np.array(predictions)


def compute_tree_feature_importance(tree, n_features):
    scores = np.zeros(n_features, dtype=np.float64)

    def traverse(node):
        if node is None or node["leaf"]:
            return
        scores[node["feature"]] += float(node["samples"]) * max(float(node["impurity"]), 1e-4)
        traverse(node["left"])
        traverse(node["right"])

    traverse(tree)
    total = float(np.sum(scores))
    return scores / total if total > 0 else scores


def plot_custom_tree(tree, feature_names, task_type, max_plot_depth=3):
    positions = {}
    leaf_counter = [0]

    def assign_coords(node, depth):
        if node["leaf"] or depth >= max_plot_depth:
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
            positions[id(node)] = (x, -float(depth))
            return x
        lx = assign_coords(node["left"], depth + 1)
        rx = assign_coords(node["right"], depth + 1)
        cx = 0.5 * (lx + rx)
        positions[id(node)] = (cx, -float(depth))
        return cx

    assign_coords(tree, 0)
    total_leaves = max(1, leaf_counter[0])
    fig, ax = plt.subplots(figsize=(max(9.0, total_leaves * 2.2), max(4.4, (max_plot_depth + 1) * 1.65)), dpi=115)
    fig.patch.set_facecolor("#11141B")
    ax.set_facecolor("#11141B")

    def draw_node(node, depth):
        x, y = positions[id(node)]
        is_leaf_view = node["leaf"] or depth >= max_plot_depth

        if not is_leaf_view:
            for child, label in [(node["left"], "Yes"), (node["right"], "No")]:
                cx, cy = positions[id(child)]
                ax.plot([x, cx], [y, cy], color="#3B4254", linewidth=1.7, zorder=1)
                mx, my = 0.5 * (x + cx), 0.5 * (y + cy)
                ax.text(mx, my + 0.08, label, color="#94A3B8", fontsize=8, fontweight="bold", ha="center")
                draw_node(child, depth + 1)

        if task_type == "classification":
            probs = node["value"]
            pred_cls = int(np.argmax(probs))
            conf = float(np.max(probs))
            val_text = f"Class {pred_cls} ({conf:.0%})"
        else:
            val_text = f"Pred: {node['value']:.2f}"

        if is_leaf_view:
            positive = task_type == "regression" or np.argmax(node["value"]) == 1
            box_color = "#162A24" if positive else "#2E1B1A"
            edge_color = "#52B788" if positive else "#E07A5F"
            title = "LEAF NODE" if node["leaf"] else "SUBTREE"
            body = f"{title}\nn = {node['samples']}\n{val_text}"
        else:
            box_color = "#1B202C"
            edge_color = "#64748B"
            fname = feature_names[node["feature"]]
            short_name = fname[:18] + ".." if len(fname) > 20 else fname
            body = f"{short_name} <= {node['threshold']:.2f}\nn = {node['samples']}  |  imp = {node['impurity']:.2f}\n{val_text}"

        ax.text(
            x,
            y,
            body,
            ha="center",
            va="center",
            color="#F1F5F9",
            fontsize=8.2,
            zorder=3,
            bbox=dict(boxstyle="round,pad=0.48", facecolor=box_color, edgecolor=edge_color, linewidth=1.4),
        )

    draw_node(tree, 0)
    ax.set_xlim(-0.7, total_leaves - 0.3)
    ax.set_ylim(-max_plot_depth - 0.6, 0.6)
    ax.axis("off")
    plt.tight_layout()
    return fig


def fit_adaboost_scratch(X, y, task_type, n_estimators=30, learning_rate=0.5, max_depth=1, seed=42):
    rng = np.random.default_rng(seed)
    n_samples = len(y)
    weights = np.full(n_samples, 1.0 / n_samples)
    learners = []
    alphas = []

    if task_type == "classification":
        n_classes = len(np.unique(y))
        for _ in range(n_estimators):
            idx = rng.choice(n_samples, size=n_samples, replace=True, p=weights)
            tree = fit_decision_tree(X[idx], y[idx], "classification", max_depth=max_depth, n_classes=n_classes)
            preds = np.argmax(predict_decision_tree(tree, X), axis=1)
            incorrect = (preds != y).astype(np.float64)
            err = np.clip(float(np.dot(weights, incorrect)), 1e-10, 1.0 - 1e-10)
            if err >= 1.0 - (1.0 / n_classes):
                break
            alpha = learning_rate * (np.log((1.0 - err) / err) + np.log(n_classes - 1.0))
            weights *= np.exp(alpha * incorrect)
            weights /= np.sum(weights)
            learners.append(tree)
            alphas.append(alpha)
        return {"learners": learners, "alphas": np.array(alphas), "task_type": "classification", "n_classes": n_classes}

    for _ in range(n_estimators):
        idx = rng.choice(n_samples, size=n_samples, replace=True, p=weights)
        tree = fit_decision_tree(X[idx], y[idx], "regression", max_depth=max_depth)
        preds = predict_decision_tree(tree, X)
        abs_err = np.abs(y - preds)
        loss = abs_err / (float(np.max(abs_err)) + 1e-10)
        avg_loss = float(np.dot(weights, loss))
        if avg_loss >= 0.5:
            break
        beta = avg_loss / (1.0 - avg_loss + 1e-10)
        alpha = learning_rate * np.log(1.0 / (beta + 1e-10))
        weights *= np.power(beta, 1.0 - loss)
        weights /= np.sum(weights)
        learners.append(tree)
        alphas.append(alpha)

    return {"learners": learners, "alphas": np.array(alphas), "task_type": "regression"}


def predict_adaboost_scratch(model, X):
    learners = model["learners"]
    alphas = model["alphas"]
    if len(learners) == 0:
        if model["task_type"] == "classification":
            return np.full((len(X), model["n_classes"]), 1.0 / model["n_classes"])
        return np.zeros(len(X))

    if model["task_type"] == "classification":
        n_classes = model["n_classes"]
        scores = np.zeros((len(X), n_classes))
        for tree, alpha in zip(learners, alphas):
            preds = np.argmax(predict_decision_tree(tree, X), axis=1)
            for c in range(n_classes):
                scores[:, c] += alpha * (preds == c)
        exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    all_preds = np.array([predict_decision_tree(tree, X) for tree in learners])
    weights = alphas / np.sum(alphas)
    return np.dot(weights, all_preds)


def unpack_weights(chromosome, n_in, h1, h2, n_out):
    i1 = n_in * h1
    i2 = i1 + h1
    i3 = i2 + h1 * h2
    i4 = i3 + h2
    i5 = i4 + h2 * n_out

    W1 = chromosome[:i1].reshape(n_in, h1)
    b1 = chromosome[i1:i2]
    W2 = chromosome[i2:i3].reshape(h1, h2)
    b2 = chromosome[i3:i4]
    W3 = chromosome[i4:i5].reshape(h2, n_out)
    b3 = chromosome[i5:]
    return W1, b1, W2, b2, W3, b3


def nn_forward(X, chromosome, n_in, h1, h2, n_out, task_type):
    W1, b1, W2, b2, W3, b3 = unpack_weights(chromosome, n_in, h1, h2, n_out)
    a1 = np.tanh(X @ W1 + b1)
    a2 = np.tanh(a1 @ W2 + b2)
    z = a2 @ W3 + b3

    if task_type == "classification":
        if n_out == 1:
            return 1.0 / (1.0 + np.exp(-np.clip(z[:, 0], -40.0, 40.0)))
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    return z[:, 0]


def evaluate_population_fitness(X, y_target, y_raw, population, n_in, h1, h2, n_out, n_classes, task_type):
    i1 = n_in * h1
    i2 = i1 + h1
    i3 = i2 + h1 * h2
    i4 = i3 + h2
    i5 = i4 + h2 * n_out

    W1 = population[:, :i1].reshape(-1, n_in, h1)
    b1 = population[:, i1:i2].reshape(-1, 1, h1)
    W2 = population[:, i2:i3].reshape(-1, h1, h2)
    b2 = population[:, i3:i4].reshape(-1, 1, h2)
    W3 = population[:, i4:i5].reshape(-1, h2, n_out)
    b3 = population[:, i5:].reshape(-1, 1, n_out)

    A1 = np.tanh(np.matmul(X[None, :, :], W1) + b1)
    A2 = np.tanh(np.matmul(A1, W2) + b2)
    Z = np.matmul(A2, W3) + b3

    if task_type == "classification":
        if n_out == 1:
            preds = 1.0 / (1.0 + np.exp(-np.clip(Z[:, :, 0], -40.0, 40.0)))
            p = np.clip(preds, 1e-7, 1.0 - 1e-7)
            loss = -np.mean(y_target[None, :] * np.log(p) + (1.0 - y_target[None, :]) * np.log(1.0 - p), axis=1)
        else:
            exp_z = np.exp(Z - np.max(Z, axis=2, keepdims=True))
            preds = exp_z / np.sum(exp_z, axis=2, keepdims=True)
            y_oh = np.eye(n_classes)[y_raw]
            p = np.clip(preds, 1e-7, 1.0 - 1e-7)
            loss = -np.mean(np.sum(y_oh[None, :, :] * np.log(p), axis=2), axis=1)
    else:
        preds = Z[:, :, 0]
        loss = np.mean((preds - y_target[None, :]) ** 2, axis=1)

    return 1.0 / (1.0 + loss)


def optimize_nn_with_ga(
    X_train,
    y_train,
    task_type,
    pop_size=50,
    generations=80,
    crossover_rate=0.6,
    mutation_rate=0.1,
    selection_method="Roulette Wheel",
    hidden_units=16,
    y_scaler=None,
    seed=42,
    progress_callback=None,
):
    rng = np.random.default_rng(seed)
    n_in = X_train.shape[1]
    h1 = hidden_units
    h2 = max(4, hidden_units // 2)

    if task_type == "classification":
        n_classes = len(np.unique(y_train))
        n_out = 1 if n_classes == 2 else n_classes
        y_target = y_train.astype(np.float64)
    else:
        n_classes = 1
        n_out = 1
        y_target = y_scaler.transform(y_train.reshape(-1, 1)).ravel() if y_scaler is not None else y_train

    n_weights = (n_in * h1 + h1) + (h1 * h2 + h2) + (h2 * n_out + n_out)
    population = rng.normal(0.0, 0.5, size=(pop_size, n_weights))

    best_history = []
    avg_history = []
    best_chromosome = None
    best_fitness = -np.inf
    step_interval = max(1, generations // 8)

    for gen in range(generations):
        fitness = evaluate_population_fitness(X_train, y_target, y_train, population, n_in, h1, h2, n_out, n_classes, task_type)

        gen_best_idx = int(np.argmax(fitness))
        if fitness[gen_best_idx] > best_fitness:
            best_fitness = float(fitness[gen_best_idx])
            best_chromosome = population[gen_best_idx].copy()

        best_history.append(best_fitness)
        avg_history.append(float(np.mean(fitness)))

        if progress_callback is not None and ((gen + 1) % step_interval == 0 or gen == generations - 1):
            w1_snap = best_chromosome[: n_in * h1].reshape(n_in, h1)
            progress_callback(gen + 1, generations, best_history, avg_history, w1_snap)

        elites = population[np.argsort(fitness)[-2:]].copy()

        if selection_method == "Roulette Wheel":
            shifted = fitness - np.min(fitness) + 1e-8
            probs = shifted / np.sum(shifted)
            selected_idx = rng.choice(pop_size, size=pop_size, replace=True, p=probs)
        else:
            selected_idx = []
            for _ in range(pop_size):
                candidates = rng.choice(pop_size, size=3, replace=False)
                winner = candidates[int(np.argmax(fitness[candidates]))]
                selected_idx.append(winner)
            selected_idx = np.array(selected_idx)

        parents = population[selected_idx]
        next_population = parents.copy()

        for i in range(0, pop_size - 1, 2):
            if rng.random() < crossover_rate:
                cut_point = int(rng.integers(1, n_weights))
                next_population[i] = np.concatenate([parents[i, :cut_point], parents[i + 1, cut_point:]])
                next_population[i + 1] = np.concatenate([parents[i + 1, :cut_point], parents[i, cut_point:]])

        mutation_mask = rng.random(size=(pop_size, n_weights)) < mutation_rate
        next_population += mutation_mask * rng.normal(0.0, 0.25, size=(pop_size, n_weights))
        next_population[:2] = elites
        population = next_population

    w1_final = best_chromosome[: n_in * h1].reshape(n_in, h1)
    feat_imp = np.mean(np.abs(w1_final), axis=1)
    feat_imp = feat_imp / (np.sum(feat_imp) + 1e-10)

    return {
        "chromosome": best_chromosome,
        "n_in": n_in,
        "h1": h1,
        "h2": h2,
        "n_out": n_out,
        "n_classes": n_classes,
        "n_weights": n_weights,
        "task_type": task_type,
        "y_scaler": y_scaler,
        "best_history": best_history,
        "avg_history": avg_history,
        "final_fitness_pop": fitness,
        "w1_matrix": w1_final,
        "feature_importance": feat_imp,
    }


def predict_ga_neural_net(model, X):
    raw = nn_forward(X, model["chromosome"], model["n_in"], model["h1"], model["h2"], model["n_out"], model["task_type"])
    if model["task_type"] == "classification":
        if model["n_out"] == 1:
            return np.column_stack([1.0 - raw, raw])
        return raw
    if model["y_scaler"] is not None:
        return model["y_scaler"].inverse_transform(raw.reshape(-1, 1)).ravel()
    return raw
