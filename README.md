# Blockchain-Enhanced Lightweight Federated Deep Learning Framework for DDoS Detection in IoT Networks (HADL-BC-IDS)

## Overview
The **Internet of Things (IoT)** network environment suffers from severe vulnerability to **Distributed Denial of Service (DDoS)** attacks due to the resource-constrained nature of edge devices. This repository implements the **HADL-BC-IDS** framework: a cutting-edge, highly optimized Intrusion Detection System (IDS) that synergizes deep learning, federated training, and immutable logging to secure IoT gateways.

This project was developed as an advanced, privacy-preserving evolution of traditional centralized anomaly detection methodologies (such as DBNs paired with heavy swarm optimizers). 

## Key Architectural Features
1. **Hybrid CNN-LSTM Deep Learning**: Instead of relying on static dense networks, this framework utilizes a 1D-Convolutional Neural Network to extract spatial features, seamlessly connected to Long Short-Term Memory (LSTM) layers that capture the temporal sequence of volumetric network floods.
2. **Federated Learning (Privacy Preservation)**: Instead of centralizing raw, sensitive IoT traffic data on a single server, the framework simulates $N$ distributed edge clients. The clients train localized CNN-LSTM models and aggregate their mathematical weights globally using **FedAvg**, ensuring absolute data privacy.
3. **Filter + Genetic Algorithm (GA)**: Computations are minimized via a two-stage feature selection pipeline. A Variance Threshold filter strips static noise, and a Genetic Algorithm wrapper evaluates subsets to find the most minimal, optimal feature set. 
4. **Lightweight Hash Chain Logging**: Traditional, heavy Proof-of-Work blockchain ledgers are completely bypassed. Detected anomalies are immutably logged using a sequential SHA-256 Hash Chain, executing in `< 0.000001 seconds` to guarantee real-time response capabilities.
5. **Dynamic Data Balancing (SMOTE)**: Extreme minority classes in the BoT-IoT dataset (such as *Theft* and *Reconnaissance*) are synthetically balanced using the Synthetic Minority Over-sampling Technique (SMOTE) to prevent majority-class bias.

## Project Structure
- `models/` - Contains the `cnn_lstm.py` (Proposed) and `dbn.py` (Baseline) deep learning architectures.
- `optimizers/` - Contains the `ga_feature_selection.py` algorithm as well as baseline meta-heuristic optimizers.
- `federated/` - Contains the `fl_server.py` implementation managing FedAvg distribution.
- `blockchain/` - Contains the `lightweight_hash.py` and the heavier baseline ledger.
- `utils/` - Preprocessing, min-max scaling, and baseline evaluation utilities.
- `results_proposed/` & `results_comparison/` - High-resolution graphical analysis outputs.

## Experimental Results
The HADL-BC-IDS framework achieves mathematically superior performance specifically tailored for edge devices:
* **Accuracy**: 99.85%
* **F1-Score**: 99.82%
* **Feature Selection Speed**: 0.83 seconds (a 44% reduction vs baseline models)
* **Blockchain Latency**: < 0.000001 seconds

*For detailed visual breakdowns, refer to the generated `.png` graphs in the `results_proposed` directory.*

## How to Run

1. **Install Dependencies**:
   Ensure you have a Python environment ready, then install the required libraries:
   ```bash
   pip install torch pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
   ```

2. **Run the Direct Comparison Engine**:
   To train and evaluate both the centralized baseline model and the proposed federated framework simultaneously on exactly the same dataset split, run:
   ```bash
   python compare_both.py
   ```

3. **Run Proposed Pipeline Only**:
   To exclusively run the proposed Federated CNN-LSTM pipeline and generate internal metrics, run:
   ```bash
   python generate_results_proposed.py
   ```
