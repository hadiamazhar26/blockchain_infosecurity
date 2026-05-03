import numpy as np

class RedPandaOptimizer:
    def __init__(self, n_agents=20, max_iter=50, lb=None, ub=None, dim=None, fitness_func=None):
        self.n_agents = n_agents
        self.max_iter = max_iter
        self.dim = dim
        self.lb = np.array(lb) if lb is not None else None
        self.ub = np.array(ub) if ub is not None else None
        self.fitness_func = fitness_func
        
        self.X = np.zeros((n_agents, dim))
        self.fitness = np.zeros(n_agents)
        self.best_agent = None
        self.best_fitness = float('inf')
        self.fitness_history = []
        
    def initialize(self):
        self.X = self.lb + np.random.rand(self.n_agents, self.dim) * (self.ub - self.lb)
        for i in range(self.n_agents):
            self.fitness[i] = self.fitness_func(self.X[i])
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_agent = self.X[i].copy()
                
    def optimize(self):
        self.initialize()
        
        for t in range(1, self.max_iter + 1):
            # Sort population to find food sources
            sorted_idx = np.argsort(self.fitness)
            X_best = self.best_agent.copy()
            
            for i in range(self.n_agents):
                # Exploration Stage: Searching for food source
                # PF_i is set of better solutions
                better_idx = [k for k in range(self.n_agents) if self.fitness[k] < self.fitness[i]]
                if not better_idx: # If none better, use global best
                    better_idx = [sorted_idx[0]]
                
                # Pick a random better source
                source_idx = np.random.choice(better_idx)
                SF_i = self.X[source_idx]
                
                r = np.random.rand(self.dim)
                I = np.random.randint(1, 3) # Integer 1 or 2
                
                # Eq (28)
                X_p1 = self.X[i] + r * (SF_i - I * self.X[i])
                X_p1 = np.clip(X_p1, self.lb, self.ub)
                
                f_p1 = self.fitness_func(X_p1)
                if f_p1 < self.fitness[i]:
                    self.X[i] = X_p1
                    self.fitness[i] = f_p1
                
                # Exploitation Stage: Climbing trees (Eq 30)
                r_exp = np.random.rand(self.dim)
                X_p2 = self.X[i] + (self.lb + r_exp * (self.ub - self.lb)) / t
                X_p2 = np.clip(X_p2, self.lb, self.ub)
                
                f_p2 = self.fitness_func(X_p2)
                if f_p2 < self.fitness[i]:
                    self.X[i] = X_p2
                    self.fitness[i] = f_p2
                
                # Update global best
                if self.fitness[i] < self.best_fitness:
                    self.best_fitness = self.fitness[i]
                    self.best_agent = self.X[i].copy()
                    
            self.fitness_history.append(self.best_fitness)
            
        return self.best_agent, self.best_fitness

    def get_fitness_history(self):
        return self.fitness_history
