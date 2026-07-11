import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from tensor import Tensor
from nn import Linear, ReLU, Sequential
from optim import SGD
from losses import softmax_cross_entropy


def load_data():
    digits = load_digits()
    X = digits.data.astype(np.float64)
    y = digits.target.astype(np.int64)

    X = X / 16.0

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def accuracy(probs, labels):
    preds = probs.argmax(axis=1)
    return (preds == labels).mean()


def train():
    X_train, X_test, y_train, y_test = load_data()
    n_train = X_train.shape[0]

    model = Sequential(
        Linear(64, 64),
        ReLU(),
        Linear(64, 32),
        ReLU(),
        Linear(32, 10),
    )

    optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9)

    epochs = 60
    batch_size = 32

    print(f"Training on {n_train} examples, {epochs} epochs, batch size {batch_size}\n")

    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(n_train)
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]

        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            end = start + batch_size
            xb = X_shuffled[start:end]
            yb = y_shuffled[start:end]

            x = Tensor(xb, requires_grad=False)
            logits = model(x)
            loss, probs = softmax_cross_entropy(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.data
            n_batches += 1

        if epoch % 10 == 0 or epoch == 1:
            x_test = Tensor(X_test, requires_grad=False)
            test_logits = model(x_test)
            _, test_probs = softmax_cross_entropy(test_logits, y_test)
            test_acc = accuracy(test_probs, y_test)
            print(f"Epoch {epoch:3d} | train loss {epoch_loss / n_batches:.4f} | test accuracy {test_acc*100:.2f}%")

    x_test = Tensor(X_test, requires_grad=False)
    test_logits = model(x_test)
    _, test_probs = softmax_cross_entropy(test_logits, y_test)
    final_acc = accuracy(test_probs, y_test)
    print(f"\nFinal test accuracy: {final_acc*100:.2f}%")

    return model


if __name__ == "__main__":
    np.random.seed(42)
    train()
