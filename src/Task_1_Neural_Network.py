import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch

SEED = 42
rng = np.random.default_rng(SEED)
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([[0.], [1.], [1.], [0.]])

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    z = np.asarray(x, dtype=float) - np.max(x)
    e = np.exp(z)
    return e / e.sum()

def mse(y_true, y_pred):
    return np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)

def cross_entropy(y_true, y_pred):
    p = np.clip(y_pred, 1e-9, 1 - 1e-9)
    return -np.mean(y_true * np.log(p) + (1-y_true) * np.log(1-p))

def train_xor(lr=0.5, epochs=5000, seed=SEED):
    local_rng = np.random.default_rng(seed)
    # Xavier-style small initial weights; biases start at zero.
    W1 = local_rng.normal(0, 0.7, (2, 4)); b1 = np.zeros((1, 4))
    W2 = local_rng.normal(0, 0.7, (4, 1)); b2 = np.zeros((1, 1))
    losses = []
    for epoch in range(epochs):
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        pred = sigmoid(z2)
        loss = cross_entropy(y, pred)
        if not np.isfinite(loss):
            break
        losses.append(loss)

        # BCE + sigmoid derivative simplifies to (pred - y) / N.
        dz2 = (pred - y) / len(X)
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0, keepdims=True)
        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)

        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2

        # Stop pathological exploding runs without hiding them.
        if not all(np.all(np.isfinite(v)) for v in (W1, b1, W2, b2)):
            break
    z1 = X @ W1 + b1
    predictions = sigmoid(relu(z1) @ W2 + b2)
    return predictions.ravel(), losses

if __name__ == "__main__":
    print("softmax([2.0, 1.0, 0.1]) =", np.round(softmax([2.0, 1.0, 0.1]), 3))
    predictions, losses = train_xor(lr=0.5, epochs=5000)
    print("\nXOR predictions after training:", np.round(predictions, 3))
    # Hand derivative: L = (w*x + b - t)^2
    # dL/dw = 2*(wx+b-t)*x = -32; dL/db = 2*(wx+b-t) = -16.
    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    loss = (w * 2 + b - 10) ** 2
    loss.backward()
    print("\nAutograd: w.grad =", w.grad.item(), "b.grad =", b.grad.item())
    print("\nXOR classes:", (predictions >= 0.5).astype(int))
    if losses:
        plt.plot(losses)
        plt.xlabel("Epoch"); plt.ylabel("Binary cross-entropy loss")
        plt.title("XOR training loss")
        plt.tight_layout(); plt.savefig(REPORTS_DIR/"Task_1_xor_loss_curve.png", dpi=150);
        plt.show() 
        plt.close()

    # Learning-rate experiment: compare final loss and curve behaviour.
    plt.figure()
    for rate in (0.01, 0.5, 5.0):
        _, curve = train_xor(lr=rate, epochs=5000)
        if curve:
            plt.plot(curve, label=f"lr={rate}")
        print(f"lr={rate}: epochs completed={len(curve)}, final loss={curve[-1] if curve else 'non-finite'}")
    plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel("BCE loss (log scale)")
    plt.title("Learning-rate comparison"); plt.legend(); 
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "Task_1_learning_rate_comparison.png", dpi=150)
    plt.show()
    plt.close()

    


"""
Regularisation notes:
- Dropout: randomly disables a fraction of activations during training, reducing co-adaptation and overfitting.
- BatchNorm: normalises layer activations within a mini-batch and learns scale/shift parameters, often stabilising training.
- Early stopping: monitors validation performance and stops when it no longer improves, restoring the best checkpoint.
"""