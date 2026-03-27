import numpy as np

class MonkMLP:
    def __init__(self, n_inputs=17, n_hidden=3, n_output=1, activation='sigmoid', init_type='small_random', seed=42):
        # Reverted to legacy global seed to match original notebook behavior
        np.random.seed(seed)
        
        self.activation_name = activation
        self.init_type = init_type
        
        self.W1 = self._init_weights(n_inputs, n_hidden, init_type)
        self.b1 = np.zeros(n_hidden)
        self.W2 = self._init_weights(n_hidden, n_output, init_type)
        self.b2 = np.zeros(n_output)
        
    def _init_weights(self, n_in, n_out, type_):
        if type_ == 'small_random':
            # Matches notebook: uniform distribution [-0.5, 0.5]
            return np.random.uniform(-0.5, 0.5, (n_in, n_out))
        elif type_ == 'xavier':
            limit = np.sqrt(6.0 / (n_in + n_out))
            return np.random.uniform(-limit, limit, (n_in, n_out))
        elif type_ == 'he':
            std = np.sqrt(2.0 / n_in)
            return np.random.normal(0, std, (n_in, n_out))
        else:
            return np.random.uniform(-0.5, 0.5, (n_in, n_out))

    def _act(self, z):
        if self.activation_name == 'sigmoid':
            return 1 / (1 + np.exp(-z))
        elif self.activation_name == 'tanh':
            return np.tanh(z)
        return 1 / (1 + np.exp(-z))

    def _act_deriv(self, a):
        if self.activation_name == 'sigmoid':
            return a * (1 - a)
        elif self.activation_name == 'tanh':
            return 1 - a**2
        return a * (1 - a)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self._act(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        # Output is always Sigmoid for Monk (binary classification)
        self.y_hat = 1 / (1 + np.exp(-self.z2))
        return self.y_hat
    
    def train(self, X, y, epochs=400, lr=0.1, l2=0.0, X_test=None, y_test=None):
        history = {'mse_train': [], 'acc_train': [], 'mse_test': [], 'acc_test': []}
        
        for epoch in range(epochs):
            y_hat = self.forward(X)
            
            # Backprop: MSE Derivative * Sigmoid Derivative
            # dE/dy * dy/dz = (y_hat - y) * (y_hat * (1 - y_hat))
            error = y_hat - y
            d_output = error * (y_hat * (1 - y_hat))
            
            # L2 Regularization added to gradients
            dW2 = (self.a1.T @ d_output) + (l2 * self.W2)
            db2 = np.sum(d_output, axis=0)
            
            d_hidden = (d_output @ self.W2.T) * self._act_deriv(self.a1)
            dW1 = (X.T @ d_hidden) + (l2 * self.W1)
            db1 = np.sum(d_hidden, axis=0)
            
            # Update Weights
            self.W2 -= lr * dW2; self.b2 -= lr * db2
            self.W1 -= lr * dW1; self.b1 -= lr * db1
            
            # Metrics
            train_mse = np.mean((y - y_hat) ** 2)
            train_acc = np.mean((y_hat >= 0.5) == y)
            history['mse_train'].append(train_mse)
            history['acc_train'].append(train_acc)
            
            if X_test is not None:
                yt = self.forward(X_test)
                history['mse_test'].append(np.mean((y_test - yt) ** 2))
                history['acc_test'].append(np.mean((yt >= 0.5) == y_test))
                
            if epoch % 100 == 0:
                print(f"Epoch {epoch}: Train MSE={train_mse:.4f} | Acc={train_acc:.4f}")
                
        return history

    def save_npz(self, filepath):
        np.savez(filepath, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, 
                 config=np.array([self.activation_name, self.init_type]))
        print(f"Model saved to {filepath}")