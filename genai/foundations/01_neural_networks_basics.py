"""
Module 1.1: Neural Networks Basics
Build a simple neural network from scratch to understand fundamentals
"""

import numpy as np
import matplotlib.pyplot as plt


class SimpleNeuralNetwork:
    """
    A simple feedforward neural network with one hidden layer.
    Perfect for understanding the basics before diving into transformers.
    """

    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        """
        Initialize network with random weights.

        Args:
            input_size: Number of input features
            hidden_size: Number of neurons in hidden layer
            output_size: Number of output classes
            learning_rate: Learning rate for gradient descent
        """
        # Initialize weights with small random values
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

        self.learning_rate = learning_rate

        # Store activations for backprop
        self.cache = {}

    def sigmoid(self, z):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def sigmoid_derivative(self, z):
        """Derivative of sigmoid"""
        s = self.sigmoid(z)
        return s * (1 - s)

    def softmax(self, z):
        """Softmax for output layer"""
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        """
        Forward propagation.

        Args:
            X: Input data (batch_size, input_size)

        Returns:
            predictions: Output probabilities (batch_size, output_size)
        """
        # Hidden layer
        Z1 = np.dot(X, self.W1) + self.b1
        A1 = self.sigmoid(Z1)

        # Output layer
        Z2 = np.dot(A1, self.W2) + self.b2
        A2 = self.softmax(Z2)

        # Cache for backprop
        self.cache = {'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2, 'X': X}

        return A2

    def compute_loss(self, y_true, y_pred):
        """
        Compute cross-entropy loss.

        Args:
            y_true: True labels (batch_size, output_size) - one-hot encoded
            y_pred: Predicted probabilities (batch_size, output_size)

        Returns:
            loss: Average cross-entropy loss
        """
        m = y_true.shape[0]
        # Add small epsilon to avoid log(0)
        loss = -np.sum(y_true * np.log(y_pred + 1e-8)) / m
        return loss

    def backward(self, y_true):
        """
        Backward propagation to compute gradients.

        Args:
            y_true: True labels (batch_size, output_size) - one-hot encoded
        """
        m = y_true.shape[0]

        # Get cached values
        X = self.cache['X']
        A1 = self.cache['A1']
        A2 = self.cache['A2']

        # Output layer gradients
        dZ2 = A2 - y_true
        dW2 = np.dot(A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        # Hidden layer gradients
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.sigmoid_derivative(self.cache['Z1'])
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        # Store gradients
        self.gradients = {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}

    def update_parameters(self):
        """Update weights using gradient descent"""
        self.W1 -= self.learning_rate * self.gradients['dW1']
        self.b1 -= self.learning_rate * self.gradients['db1']
        self.W2 -= self.learning_rate * self.gradients['dW2']
        self.b2 -= self.learning_rate * self.gradients['db2']

    def train(self, X, y, epochs=1000, verbose=True):
        """
        Train the network.

        Args:
            X: Training data (n_samples, input_size)
            y: True labels (n_samples, output_size) - one-hot encoded
            epochs: Number of training epochs
            verbose: Whether to print progress

        Returns:
            losses: List of losses during training
        """
        losses = []

        for epoch in range(epochs):
            # Forward pass
            y_pred = self.forward(X)

            # Compute loss
            loss = self.compute_loss(y, y_pred)
            losses.append(loss)

            # Backward pass
            self.backward(y)

            # Update parameters
            self.update_parameters()

            # Print progress
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                accuracy = self.evaluate(X, y)
                print(f"Epoch {epoch}: Loss = {loss:.4f}, Accuracy = {accuracy:.4f}")

        return losses

    def predict(self, X):
        """
        Make predictions.

        Args:
            X: Input data (n_samples, input_size)

        Returns:
            predictions: Predicted class indices (n_samples,)
        """
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)

    def evaluate(self, X, y):
        """
        Evaluate accuracy.

        Args:
            X: Input data
            y: True labels (one-hot encoded)

        Returns:
            accuracy: Classification accuracy
        """
        predictions = self.predict(X)
        true_labels = np.argmax(y, axis=1)
        accuracy = np.mean(predictions == true_labels)
        return accuracy


# Example usage and exercises
if __name__ == "__main__":
    print("=" * 50)
    print("Neural Networks Basics - Practical Exercise")
    print("=" * 50)

    # Generate synthetic dataset (XOR problem)
    np.random.seed(42)
    n_samples = 200

    # Create XOR dataset
    X = np.random.randn(n_samples, 2)
    y = (X[:, 0] * X[:, 1] > 0).astype(int)

    # One-hot encode labels
    y_onehot = np.zeros((n_samples, 2))
    y_onehot[np.arange(n_samples), y] = 1

    print(f"\nDataset: {n_samples} samples, 2 features, 2 classes")
    print(f"Class distribution: {np.bincount(y)}")

    # Initialize and train network
    print("\n" + "=" * 50)
    print("Training Neural Network")
    print("=" * 50)

    nn = SimpleNeuralNetwork(
        input_size=2,
        hidden_size=8,
        output_size=2,
        learning_rate=0.5
    )

    losses = nn.train(X, y_onehot, epochs=1000, verbose=True)

    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Time')
    plt.grid(True)
    plt.savefig('training_loss.png')
    print("\nSaved training loss plot to 'training_loss.png'")

    # Final evaluation
    final_accuracy = nn.evaluate(X, y_onehot)
    print(f"\nFinal Training Accuracy: {final_accuracy:.4f}")

    # Visualize decision boundary
    print("\n" + "=" * 50)
    print("Exercises for You:")
    print("=" * 50)
    print("1. Modify the network architecture (try different hidden_size)")
    print("2. Experiment with different learning rates")
    print("3. Add a second hidden layer")
    print("4. Implement ReLU activation instead of sigmoid")
    print("5. Add dropout for regularization")
    print("6. Implement mini-batch gradient descent")
    print("7. Add momentum to the optimizer")
    print("8. Visualize the decision boundary")
    print("9. Try on a different dataset (e.g., spiral, circles)")
    print("10. Implement early stopping based on validation loss")
