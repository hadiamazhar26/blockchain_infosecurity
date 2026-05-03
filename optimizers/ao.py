import numpy as np
from scipy.special import gamma

class AquilaOptimizer:
    def __init__(self, n_agents=30, max_iter=100, lb=0, ub=1, dim=10, fitness_func=None):
        self.n_agents = n_agents
        self.max_iter = max_iter
        self.dim = dim
        self.lb = np.array([lb] * dim) if isinstance(lb, (int, float)) else lb
        self.ub = np.array([ub] * dim) if isinstance(ub, (int, float)) else ub
        self.fitness_func = fitness_func
        
        # Population and Fitness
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
                
    def levy_flight(self):
        beta = 3/2
        sigma = (gamma(1 + beta) * np.sin(np.pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)
        u = np.random.normal(0, sigma, self.dim)
        v = np.random.normal(0, 1, self.dim)
        step = u / np.abs(v)**(1 / beta)
        return step

    def optimize(self):
        self.initialize()
        
        for t in range(self.max_iter):
            alpha = 0.1
            delta = 0.1
            
            x_m = np.mean(self.X, axis=0)
            
            for i in range(self.n_agents):
                if t < (2/3) * self.max_iter:
                    if np.random.rand() < 0.5:
                        # Tactic 1: High soar with vertical stoop
                        x_new = self.best_agent * (1 - (t / self.max_iter)) + (x_m - self.best_agent) * np.random.rand()
                    else:
                        # Tactic 2: Contour flight with short-hair glide
                        L = self.levy_flight()
                        x_j = self.X[np.random.randint(0, self.n_agents)]
                        # Simplified parameters y, x for demonstration
                        y = 1 + np.random.rand()
                        x = 1 - np.random.rand()
                        x_new = self.best_agent * L + x_j + np.random.rand() * (y - x)
                else:
                    if np.random.rand() < 0.5:
                        # Tactic 3: Low flight with slow descent
                        x_new = alpha * (self.best_agent - x_m) - np.random.rand() * ((self.ub - self.lb) * np.random.rand() + self.lb) * delta
                    else:
                        # Tactic 4: Walking and grabbing prey
                        QF = t**(2 * np.random.rand() - 1) / (self.max_iter - 1)**2
                        g1 = 2 * np.random.rand() - 1
                        g2 = 2 * (1 - (t / self.max_iter))
                        x_j = self.X[np.random.randint(0, self.n_agents)]
                        L = self.levy_flight()
                        x_new = QF * self.best_agent - (g1 * self.X[i] * np.random.rand()) - g2 * L + np.random.rand() * g1

                # Boundary checking
                x_new = np.clip(x_new, self.lb, self.ub)
                
                # Fitness evaluation
                new_fitness = self.fitness_func(x_new)
                if new_fitness < self.fitness[i]:
                    self.fitness[i] = new_fitness
                    self.X[i] = x_new
                    if new_fitness < self.best_fitness:
                        self.best_fitness = new_fitness
                        self.best_agent = x_new.copy()
                        
            self.fitness_history.append(self.best_fitness)
            
        return self.best_agent, self.best_fitness

    def get_fitness_history(self):
        return self.fitness_history

class BinaryAquilaOptimizer(AquilaOptimizer):
    """
    Subclass for Feature Selection (Binary Optimization).
    Uses a transfer function to convert continuous positions to binary.
    """
    def fitness_func_wrapper(self, x_continuous):
        # S-shaped transfer function
        s_val = 1 / (1 + np.exp(-x_continuous))
        x_binary = (s_val > np.random.rand(len(x_continuous))).astype(int)
        return self.original_fitness_func(x_binary)

    def __init__(self, n_agents=30, max_iter=100, dim=10, fitness_func=None):
        self.original_fitness_func = fitness_func
        super().__init__(n_agents, max_iter, lb=-10, ub=10, dim=dim, fitness_func=self.fitness_func_wrapper)
        
    def get_binary_best(self):
        s_val = 1 / (1 + np.exp(-self.best_agent))
        return (s_val > 0.5).astype(int)
