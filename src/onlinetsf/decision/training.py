"""Historical-only temperature selection for soft action classification."""

import numpy as np

from .selector import ActionSelector, soft_targets


def purged_time_splits(origins: np.ndarray, label_ends: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Both clocks use window origins; label_ends are exclusive target bounds."""
    from sklearn.model_selection import TimeSeriesSplit

    origins, label_ends = np.asarray(origins), np.asarray(label_ends)
    if (origins.ndim != 1 or label_ends.shape != origins.shape or not np.isfinite(origins).all()
            or not np.isfinite(label_ends).all() or np.any(np.diff(origins) <= 0)
            or np.any(label_ends <= origins)):
        raise ValueError("time splits require increasing origins and later finite label ends")
    folds = []
    for train, validation in TimeSeriesSplit(n_splits=n_splits).split(origins):
        train = train[label_ends[train] <= origins[validation[0]]]
        if len(train) < 2:
            raise ValueError("too few historical states after label purging; collect more widely spaced states or reduce cv_splits")
        folds.append((train, validation))
    return folds


def select_temperature(selector: ActionSelector, states: np.ndarray, maes: np.ndarray,
                       origins: np.ndarray, label_ends: np.ndarray, *,
                       temperatures=(.01, .02, .05, .1, .2), cv_splits: int = 3) -> dict:
    """Choose by held-out action MAE, then refit on all historical states.

    Cross-entropies at different temperatures are not comparable selection scores.
    Every fold independently fits preprocessing and purges labels not yet arrived.
    """
    if selector.formulation != "classification":
        raise ValueError("temperature selection requires a classification selector")
    if not temperatures or len(set(temperatures)) != len(temperatures):
        raise ValueError("temperature candidates must be nonempty and unique")
    for temperature in temperatures:
        soft_targets(np.zeros((1, 1)), temperature)
    folds = purged_time_splits(origins, label_ends, cv_splits)
    report = {"method": "purged_forward_mae", "selection_metric": "mean_selected_mae",
              "tie_break": "larger_temperature", "folds": [], "candidates": []}
    for train, validation in folds:
        report["folds"].append({"train_origins": origins[train].tolist(),
                                "validation_origins": origins[validation].tolist(),
                                "train_label_end_max": int(label_ends[train].max())})
    for temperature in sorted(temperatures):
        total_mae = total_regret = 0.
        total_states = 0
        fold_scores = []
        for train, validation in folds:
            candidate = ActionSelector(selector.catalog, selector.features, "classification", selector.estimator,
                                       parameters=selector.parameters, seed=selector.seed,
                                       temperature=temperature)
            candidate.fit(states[train], maes[train])
            selected, _ = candidate.select(states[validation])
            actual = maes[validation, selected]
            regret = actual - maes[validation].min(axis=1)
            total_mae += actual.sum()
            total_regret += regret.sum()
            total_states += len(validation)
            fold_scores.append({"states": len(validation), "mean_selected_mae": float(actual.mean()),
                                "mean_regret": float(regret.mean())})
        report["candidates"].append({"temperature": temperature,
                                     "mean_selected_mae": float(total_mae / total_states),
                                     "mean_regret": float(total_regret / total_states), "fold_scores": fold_scores})
    best = min(report["candidates"], key=lambda row: (row["mean_selected_mae"], -row["temperature"]))
    report["temperature"] = best["temperature"]
    return report
