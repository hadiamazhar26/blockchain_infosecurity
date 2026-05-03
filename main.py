import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from utils.scaler import min_max_scaling, transform_min_max
from optimizers.ao import BinaryAquilaOptimizer
from optimizers.rpo import RedPandaOptimizer
from models.dbn import DBN
from blockchain.ledger import Blockchain
import time

def generate_synthetic_iot_data(n_samples=200, n_features=20):
    """
    Generates synthetic IoT traffic data for demonstration.
    Classes: 0 (Normal), 1 (DDoS)
    """
    X = np.random.rand(n_samples, n_features)
    # Make some features predictive
    y = ((X[:, 0] + X[:, 1] + X[:, 2]) > 1.5).astype(int)
    # Add noise
    y = np.where(np.random.rand(n_samples) < 0.1, 1 - y, y)
    return X, y

def main():
    print("=== Starting MOBCF-ADDLM Pipeline (Real Data) ===")
    
    # 1. Data Collection & Preprocessing
    print("\n[1/5] Loading Real BoT-IoT Data...")
    subset_file = r"c:\Users\HP\Desktop\infosec\data\archive\bot_iot_subset.csv"
    df = pd.read_csv(subset_file)
    
    # Define features and label
    features = [
        'pkts', 'bytes', 'state_number', 'dur', 'mean', 'stddev', 'sum', 'min', 'max', 
        'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'srate', 'drate', 
        'TnBPSrcIP', 'TnBPDstIP', 'TnP_PSrcIP', 'TnP_PDstIP', 'TnP_PerProto', 
        'TnP_Per_Dport', 'AR_P_Proto_P_SrcIP', 'AR_P_Proto_P_DstIP', 'N_IN_Conn_P_DstIP'
    ]
    target = 'category'
    
    X_raw = df[features].values
    # Encode target
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(df[target])
    num_classes = len(le.classes_)
    
    # GLOBAL SPLIT TO PREVENT DATA LEAKAGE
    print("\n[0/5] Performing Global Train/Test Split...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale only on training data
    X_train_scaled, c_min, c_max = min_max_scaling(X_train_raw)
    X_test_scaled = transform_min_max(X_test_raw, c_min, c_max)
    print(f"Dataset loaded: Train {X_train_scaled.shape[0]} samples, Test {X_test_scaled.shape[0]} samples, {X_raw.shape[1]} features, {num_classes} classes")
    print(f"Classes: {le.classes_}")
    
    # 2. Feature Selection using Aquila Optimizer (AO) (using ONLY train data)
    print("\n[2/5] Feature Selection (Aquila Optimizer)...")
    def ao_fitness(selected_mask):
        num_features = np.sum(selected_mask)
        if num_features == 0: return 1.0
        
        X_tmp = X_train_scaled[:, selected_mask == 1]
        
        # Internal split for fitness evaluation
        X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_train, test_size=0.3, random_state=None)
        tr_len = min(5000, len(X_tr))
        val_len = min(2000, len(X_val))
        
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=10, max_depth=5)
        clf.fit(X_tr[:tr_len], y_tr[:tr_len])
        error_rate = 1 - clf.score(X_val[:val_len], y_val[:val_len])
        
        alpha = 0.9 # Weight for error rate
        fitness = alpha * error_rate + (1 - alpha) * (num_features / X_train_scaled.shape[1])
        return fitness

    ao = BinaryAquilaOptimizer(n_agents=5, max_iter=3, dim=X_train_scaled.shape[1], fitness_func=ao_fitness)
    ao.optimize()
    best_mask = ao.get_binary_best()
    selected_features = [features[i] for i in range(len(features)) if best_mask[i] == 1]
    print(f"Features selected: {len(selected_features)}/{X_train_scaled.shape[1]}")
    print(f"Selected: {selected_features}")
    
    X_train_reduced = X_train_scaled[:, best_mask == 1]
    X_test_reduced = X_test_scaled[:, best_mask == 1]

    # 3. Hyper-parameter Tuning using Red Panda Optimizer (RPO) (using ONLY train data)
    print("\n[3/5] Hyper-parameter Tuning (Red Panda Optimizer)...")
    lb_rpo = [10, 0.001]
    ub_rpo = [100, 0.1]
    
    def rpo_fitness(params):
        h_units = int(params[0])
        lr = params[1]
        
        X_tr, X_val, y_tr, y_val = train_test_split(X_train_reduced, y_train, test_size=0.3, random_state=None)
        tr_len = min(2000, len(X_tr))
        val_len = min(1000, len(X_val))
        
        # Multiclass output layers
        dbn = DBN(layers=[X_train_reduced.shape[1], h_units, num_classes], learning_rate=lr)
        # One-hot encode targets for DBN
        from sklearn.preprocessing import OneHotEncoder
        ohe = OneHotEncoder(sparse_output=False, categories=[range(num_classes)])
        y_ohe_tr = ohe.fit_transform(y_tr[:tr_len].reshape(-1, 1))
        
        dbn.pre_train(X_tr[:tr_len], epochs=3, batch_size=64)
        dbn.fine_tune(X_tr[:tr_len], y_ohe_tr, epochs=5, batch_size=64)
        
        preds = dbn.predict(X_val[:val_len])
        error_rate = np.mean(preds != y_val[:val_len])
        return error_rate

    rpo = RedPandaOptimizer(n_agents=3, max_iter=2, lb=lb_rpo, ub=ub_rpo, dim=2, fitness_func=rpo_fitness)
    best_params, _ = rpo.optimize()
    best_h = int(best_params[0])
    best_lr = best_params[1]
    print(f"Optimal Hyper-parameters: Hidden Units={best_h}, LR={best_lr:.4f}")

    # 4. Final Classification (DBN) (Train on full train set, Test on absolute test set)
    print("\n[4/5] Training Final Deep Belief Network Model...")
    final_dbn = DBN(layers=[X_train_reduced.shape[1], best_h, num_classes], learning_rate=best_lr)
    
    from sklearn.preprocessing import OneHotEncoder
    ohe = OneHotEncoder(sparse_output=False, categories=[range(num_classes)])
    
    tr_len = min(8000, len(X_train_reduced))
    y_ohe_train = ohe.fit_transform(y_train[:tr_len].reshape(-1, 1))
    
    start_time = time.time()
    print("Pre-training...")
    final_dbn.pre_train(X_train_reduced[:tr_len], epochs=10, batch_size=128)
    print("Fine-tuning...")
    final_dbn.fine_tune(X_train_reduced[:tr_len], y_ohe_train, epochs=20, batch_size=128)
    end_time = time.time()
    
    preds = final_dbn.predict(X_test_reduced)
    accuracy = np.mean(preds == y_test)
    print(f"Final Multiclass Accuracy: {accuracy * 100:.2f}%")
    print(f"Training Time: {end_time - start_time:.2f}s")
    
    # 5. Blockchain Logging
    print("\n[5/5] Logging Detection Events to Blockchain...")
    ledger = Blockchain()
    
    num_to_log = min(10, len(X_test_reduced))
    for i in range(num_to_log):
        event = {
            "sample_id": i,
            "prediction": le.inverse_transform([preds[i]])[0],
            "actual": le.inverse_transform([y_test[i]])[0],
            "timestamp": time.time()
        }
        ledger.add_block(event)
    
    print(f"Logged {num_to_log} detection events. Chain validity: {ledger.is_chain_valid()}")
    
    print("\n=== Pipeline Completed Successfully ===")
    
    with open("detection_ledger.json", "w") as f:
        import json
        json.dump(ledger.get_chain_data(), f, indent=4)
        print("Blockchain data saved to detection_ledger.json")

if __name__ == "__main__":
    main()
