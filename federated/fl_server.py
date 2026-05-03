import copy

import numpy as np
import torch
from sklearn.metrics import accuracy_score


class FederatedLearningServer:
    def __init__(
        self, model_class, num_clients=3, input_dim=None, num_classes=None, **model_kwargs
    ):
        self.num_clients = num_clients
        self.model_class = model_class
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model_kwargs = model_kwargs

        self.global_model = self.model_class(
            input_dim=self.input_dim,
            num_classes=self.num_classes,
            **self.model_kwargs,
        )
        self.last_training_history: dict = {}

    def _split_data(self, X, y):
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        splits = np.array_split(indices, self.num_clients)
        return [(X[split], y[split]) for split in splits]

    def federated_train(
        self,
        X_train,
        y_train,
        rounds=5,
        local_epochs=3,
        X_val=None,
        y_val=None,
        rng=None,
        train_eval_samples=4096,
    ):
        rng = rng or np.random.default_rng(42)
        client_data = self._split_data(X_train, y_train)

        global_weights = self.global_model.get_weights()
        hist = {"round_train_acc": [], "round_val_acc": []}

        n_eval = min(train_eval_samples, len(X_train))
        train_eval_idx = rng.choice(len(X_train), size=n_eval, replace=False)

        for r in range(rounds):
            print(f"--- Federated Round {r + 1}/{rounds} ---")
            local_weights = []

            for client_idx in range(self.num_clients):
                client_model = self.model_class(
                    input_dim=self.input_dim,
                    num_classes=self.num_classes,
                    **self.model_kwargs,
                )
                client_model.set_weights(global_weights)

                X_local, y_local = client_data[client_idx]
                client_model.epochs = local_epochs
                client_model.fit(X_local, y_local)

                local_weights.append(client_model.get_weights())

            global_weights = self._aggregate_weights(local_weights)
            self.global_model.set_weights(global_weights)

            yt = np.asarray(y_train[train_eval_idx]).ravel()
            pa = np.asarray(self.global_model.predict(X_train[train_eval_idx])).ravel()
            hist["round_train_acc"].append(float(accuracy_score(yt, pa)))

            if X_val is not None and y_val is not None:
                yv = np.asarray(y_val).ravel()
                pv = np.asarray(self.global_model.predict(X_val)).ravel()
                hist["round_val_acc"].append(float(accuracy_score(yv, pv)))
            else:
                hist["round_val_acc"].append(hist["round_train_acc"][-1])

        self.last_training_history = hist
        return self.global_model

    def _aggregate_weights(self, local_weights_list):
        avg_weights = copy.deepcopy(local_weights_list[0])
        for key in avg_weights.keys():
            for i in range(1, len(local_weights_list)):
                avg_weights[key] += local_weights_list[i][key]
            avg_weights[key] = torch.div(avg_weights[key], len(local_weights_list))
        return avg_weights
