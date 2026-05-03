import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

class RBM:
    def __init__(self, n_visible, n_hidden, learning_rate=0.1):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.lr = learning_rate
        
        # Initialize weights and biases
        self.W = np.random.normal(0, 0.01, (n_visible, n_hidden))
        self.h_bias = np.zeros(n_hidden)
        self.v_bias = np.zeros(n_visible)
        
    def sample_h_given_v(self, v):
        prob = sigmoid(np.dot(v, self.W) + self.h_bias)
        sample = (prob > np.random.rand(*prob.shape)).astype(float)
        return prob, sample
        
    def sample_v_given_h(self, h):
        prob = sigmoid(np.dot(h, self.W.T) + self.v_bias)
        sample = (prob > np.random.rand(*prob.shape)).astype(float)
        return prob, sample
        
    def contrastive_divergence(self, input_data, k=1):
        # Positive phase
        v0 = input_data
        ph0, h0 = self.sample_h_given_v(v0)
        
        vk = h0
        for _ in range(k):
            pv_k, vk = self.sample_v_given_h(vk)
            ph_k, hk = self.sample_h_given_v(vk)
            
        # Update weights and biases
        # Using positive phase (v0, ph0) and negative phase (vk, ph_k)
        batch_size = v0.shape[0]
        self.W += self.lr * (np.dot(v0.T, ph0) - np.dot(vk.T, ph_k)) / batch_size
        self.v_bias += self.lr * np.mean(v0 - vk, axis=0)
        self.h_bias += self.lr * np.mean(ph0 - ph_k, axis=0)
        
        # Return reconstruction error
        error = np.mean(np.square(v0 - vk))
        return error

class DBN:
    def __init__(self, layers, learning_rate=0.1):
        """
        layers: List of units in each layer [n_in, n_h1, n_h2, ..., n_out]
        """
        self.layers = layers
        self.lr = learning_rate
        self.rbms = []
        
        # Create RBMs for pre-training
        for i in range(len(layers) - 2):
            self.rbms.append(RBM(layers[i], layers[i+1], learning_rate=learning_rate))
            
        # Final classification layer weights
        self.W_out = np.random.normal(0, 0.01, (layers[-2], layers[-1]))
        self.b_out = np.zeros(layers[-1])
        
    def pre_train(self, X, epochs=10, batch_size=32):
        input_data = X
        for i, rbm in enumerate(self.rbms):
            # print(f"Pre-training Layer {i+1}...")
            for epoch in range(epochs):
                idx = np.random.permutation(len(input_data))
                for j in range(0, len(input_data), batch_size):
                    batch = input_data[idx[j : j + batch_size]]
                    rbm.contrastive_divergence(batch)
            
            # Get hidden representations as input for next layer
            _, input_data = rbm.sample_h_given_v(input_data)
            
    def fine_tune(self, X, y, epochs=50, batch_size=32, X_val=None, y_val=None):
        """
        Simple gradient descent for supervised fine-tuning.
        Returns history dict with loss and accuracy.
        """
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        for epoch in range(epochs):
            idx = np.random.permutation(len(X))
            epoch_losses = []
            for j in range(0, len(X), batch_size):
                batch_X = X[idx[j : j + batch_size]]
                batch_y = y[idx[j : j + batch_size]]
                
                # Forward pass
                activations = [batch_X]
                for rbm in self.rbms:
                    activations.append(sigmoid(np.dot(activations[-1], rbm.W) + rbm.h_bias))
                
                # Final output
                output = sigmoid(np.dot(activations[-1], self.W_out) + self.b_out)
                
                # Backward pass
                error = output - batch_y
                epoch_losses.append(np.mean(np.square(error)))
                
                d_W_out = np.dot(activations[-1].T, error) / batch_size
                d_b_out = np.mean(error, axis=0)
                
                self.W_out -= self.lr * d_W_out
                self.b_out -= self.lr * d_b_out
                
                # Propagate back
                delta = np.dot(error, self.W_out.T) * activations[-1] * (1 - activations[-1])
                for i in range(len(self.rbms) - 1, -1, -1):
                    rbm = self.rbms[i]
                    d_W = np.dot(activations[i].T, delta) / batch_size
                    d_b = np.mean(delta, axis=0)
                    rbm.W -= self.lr * d_W
                    rbm.h_bias -= self.lr * d_b
                    if i > 0:
                        delta = np.dot(delta, rbm.W.T) * activations[i] * (1 - activations[i])
            
            # Record epoch metrics
            train_preds = self.predict(X)
            y_argmax = np.argmax(y, axis=1) if y.shape[1] > 1 else y.flatten()
            history['train_acc'].append(np.mean(train_preds == y_argmax))
            history['train_loss'].append(np.mean(epoch_losses))
            
            if X_val is not None:
                val_preds = self.predict(X_val)
                y_val_argmax = np.argmax(y_val, axis=1) if y_val.shape[1] > 1 else y_val.flatten()
                history['val_acc'].append(np.mean(val_preds == y_val_argmax))
                val_output = self.predict_proba(X_val)
                history['val_loss'].append(np.mean(np.square(val_output - y_val)))
                
        return history

    def predict_proba(self, X):
        a = X
        for rbm in self.rbms:
            a = sigmoid(np.dot(a, rbm.W) + rbm.h_bias)
        output = sigmoid(np.dot(a, self.W_out) + self.b_out)
        return output

    def predict(self, X):
        probs = self.predict_proba(X)
        if probs.shape[1] == 1:
            return (probs > 0.5).astype(int)
        else:
            return np.argmax(probs, axis=1)
