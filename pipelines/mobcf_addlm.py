"""
MOBCF-ADDLM base-paper pipeline: min-max (caller supplies scaled matrices),
Aquila binary feature selection, RPO hyperparameters, DBN with RBM pre-training.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from optimizers.ao import BinaryAquilaOptimizer
from optimizers.rpo import RedPandaOptimizer
from models.dbn import DBN


def aquila_feature_selection(X_train_scaled, y_train, n_features, ao_agents=5, ao_iter=3):
    def ao_fitness(mask):
        if np.sum(mask) == 0:
            return 1.0
        X_tmp = X_train_scaled[:, mask == 1]
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_tmp, y_train, test_size=0.3, random_state=42
        )
        tr_len = min(5000, len(X_tr))
        val_len = min(2000, len(X_val))
        clf = RandomForestClassifier(n_estimators=5, max_depth=5, random_state=42)
        clf.fit(X_tr[:tr_len], y_tr[:tr_len])
        return 1 - clf.score(X_val[:val_len], y_val[:val_len])

    ao = BinaryAquilaOptimizer(
        n_agents=ao_agents, max_iter=ao_iter, dim=n_features, fitness_func=ao_fitness
    )
    ao.optimize()
    return ao.get_binary_best()


def rpo_tune_dbn(X_train_reduced, y_train, num_classes, n_agents=3, max_iter=2):
    lb_rpo = [20, 0.01]
    ub_rpo = [100, 0.1]

    def rpo_fitness(p):
        h, lr = int(p[0]), p[1]
        dbn = DBN(layers=[X_train_reduced.shape[1], h, num_classes], learning_rate=lr)
        ohe = OneHotEncoder(sparse_output=False, categories=[range(num_classes)])
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train_reduced, y_train, test_size=0.3, random_state=42
        )
        tr_len = min(2000, len(X_tr))
        val_len = min(1000, len(X_val))
        y_ohe_tr = ohe.fit_transform(y_tr[:tr_len].reshape(-1, 1))
        dbn.pre_train(X_tr[:tr_len], epochs=3, batch_size=64)
        dbn.fine_tune(X_tr[:tr_len], y_ohe_tr, epochs=3, batch_size=64)
        preds = dbn.predict(X_val[:val_len])
        return np.mean(preds != y_val[:val_len])

    rpo = RedPandaOptimizer(
        n_agents=n_agents,
        max_iter=max_iter,
        lb=lb_rpo,
        ub=ub_rpo,
        dim=2,
        fitness_func=rpo_fitness,
    )
    best_params, _ = rpo.optimize()
    return int(best_params[0]), float(best_params[1])


def train_final_dbn(
    X_train_reduced,
    y_train,
    num_classes,
    best_h,
    best_lr,
    tr_cap=15000,
    pre_train_epochs=10,
    fine_tune_epochs=25,
    batch_size=64,
    X_val=None,
    y_val_ohe=None,
):
    """Pre-train RBMs then fine-tune. Optional validation from training holdout only (not test)."""
    final_dbn = DBN(
        layers=[X_train_reduced.shape[1], best_h, num_classes], learning_rate=best_lr
    )
    ohe = OneHotEncoder(sparse_output=False, categories=[range(num_classes)])
    tr_len = min(tr_cap, len(X_train_reduced))
    y_ohe_train = ohe.fit_transform(y_train[:tr_len].reshape(-1, 1))

    final_dbn.pre_train(X_train_reduced[:tr_len], epochs=pre_train_epochs, batch_size=batch_size)
    history = final_dbn.fine_tune(
        X_train_reduced[:tr_len],
        y_ohe_train,
        epochs=fine_tune_epochs,
        batch_size=batch_size,
        X_val=X_val,
        y_val=y_val_ohe,
    )
    return final_dbn, history


def fit_predict_mobcf(
    X_train_scaled,
    X_test_scaled,
    y_train,
    y_test,
    ao_agents=5,
    ao_iter=3,
    rpo_agents=3,
    rpo_iter=2,
    tr_cap=15000,
):
    """
    Full MOBCF-ADDLM fit on scaled train, predict on scaled test.
    Returns (y_pred, y_prob, best_mask, best_h, best_lr, history, final_dbn).
    """
    n_feat = X_train_scaled.shape[1]
    num_classes = len(np.unique(y_train))

    best_mask = aquila_feature_selection(
        X_train_scaled, y_train, n_feat, ao_agents=ao_agents, ao_iter=ao_iter
    )
    X_train_reduced = X_train_scaled[:, best_mask == 1]
    X_test_reduced = X_test_scaled[:, best_mask == 1]

    best_h, best_lr = rpo_tune_dbn(
        X_train_reduced, y_train, num_classes, n_agents=rpo_agents, max_iter=rpo_iter
    )

    ohe = OneHotEncoder(sparse_output=False, categories=[range(num_classes)])

    # Phase 1: train on 85% of train for TRAN/VAL curves (validation never uses test set).
    X_fit, X_val_hist, y_fit, y_val_hist = train_test_split(
        X_train_reduced,
        y_train,
        test_size=0.15,
        random_state=42,
        stratify=y_train,
    )
    tr_fit = min(tr_cap, len(X_fit))
    y_ohe_val = ohe.fit_transform(y_val_hist.reshape(-1, 1))
    _, history = train_final_dbn(
        X_fit,
        y_fit,
        num_classes,
        best_h,
        best_lr,
        tr_cap=tr_fit,
        X_val=X_val_hist,
        y_val_ohe=y_ohe_val,
    )

    # Phase 2: retrain on full training data for final test evaluation (paper-style deployment).
    tr_full = min(tr_cap, len(X_train_reduced))
    final_dbn, _ = train_final_dbn(
        X_train_reduced,
        y_train,
        num_classes,
        best_h,
        best_lr,
        tr_cap=tr_full,
        X_val=None,
        y_val_ohe=None,
    )

    y_pred = final_dbn.predict(X_test_reduced)
    y_prob = final_dbn.predict_proba(X_test_reduced)
    return y_pred, y_prob, best_mask, best_h, best_lr, history, final_dbn, X_test_reduced
