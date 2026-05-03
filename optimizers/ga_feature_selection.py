import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

class FilterGAFeatureSelector:
    def __init__(self, n_pop=10, max_iter=5, mut_rate=0.1, crossover_rate=0.8):
        self.n_pop = n_pop
        self.max_iter = max_iter
        self.mut_rate = mut_rate
        self.crossover_rate = crossover_rate
        self.variance_selector = VarianceThreshold(threshold=0.01)

    def fit_transform(self, X, y):
        # Step 1: Filter Method (Variance Threshold)
        # We assume X is already scaled (0 to 1). Removing low variance features.
        self.variance_selector.fit(X)
        X_filtered = self.variance_selector.transform(X)
        self.filter_mask = self.variance_selector.get_support()
        
        # Reduced dimension
        dim = X_filtered.shape[1]
        
        # Step 2: Genetic Algorithm Wrapper
        # Initialize population (binary masks)
        pop = np.random.randint(2, size=(self.n_pop, dim))
        
        # Use a small subset for fitness evaluation to keep it lightweight
        X_tr, X_val, y_tr, y_val = train_test_split(X_filtered, y, test_size=0.3, random_state=42)
        tr_len, val_len = min(2000, len(X_tr)), min(1000, len(X_val))
        X_tr, y_tr = X_tr[:tr_len], y_tr[:tr_len]
        X_val, y_val = X_val[:val_len], y_val[:val_len]
        
        def fitness(mask):
            if np.sum(mask) == 0: return 0.0 # avoid empty features
            clf = RandomForestClassifier(n_estimators=5, max_depth=5, random_state=42)
            clf.fit(X_tr[:, mask == 1], y_tr)
            acc = clf.score(X_val[:, mask == 1], y_val)
            # Penalty for too many features to encourage lightweight model
            penalty = 0.01 * (np.sum(mask) / dim)
            return acc - penalty
            
        best_mask = None
        best_fit = -1
        
        for generation in range(self.max_iter):
            fitnesses = np.array([fitness(ind) for ind in pop])
            
            # Update best
            gen_best_idx = np.argmax(fitnesses)
            if fitnesses[gen_best_idx] > best_fit:
                best_fit = fitnesses[gen_best_idx]
                best_mask = pop[gen_best_idx].copy()
                
            # Selection (Tournament)
            new_pop = np.zeros_like(pop)
            for i in range(self.n_pop):
                idx1, idx2 = np.random.choice(self.n_pop, 2, replace=False)
                winner = idx1 if fitnesses[idx1] > fitnesses[idx2] else idx2
                new_pop[i] = pop[winner]
                
            # Crossover
            for i in range(0, self.n_pop, 2):
                if i+1 < self.n_pop and np.random.rand() < self.crossover_rate:
                    point = np.random.randint(1, dim)
                    temp = new_pop[i, point:].copy()
                    new_pop[i, point:] = new_pop[i+1, point:]
                    new_pop[i+1, point:] = temp
                    
            # Mutation
            for i in range(self.n_pop):
                if np.random.rand() < self.mut_rate:
                    point = np.random.randint(dim)
                    new_pop[i, point] = 1 - new_pop[i, point]
                    
            pop = new_pop
            
        self.ga_mask = best_mask
        
        # Combine Filter and GA masks
        final_mask = np.zeros(len(self.filter_mask), dtype=int)
        filtered_indices = np.where(self.filter_mask)[0]
        for i, val in enumerate(self.ga_mask):
            if val == 1:
                final_mask[filtered_indices[i]] = 1
                
        self.final_mask = final_mask
        return X[:, self.final_mask == 1]
        
    def transform(self, X):
        return X[:, self.final_mask == 1]
    
    def get_support(self):
        return self.final_mask
