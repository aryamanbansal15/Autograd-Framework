import numpy as np
from tensor import Tensor
from nn import Linear, ReLU, Sequential
from losses import softmax_cross_entropy


def numerical_gradient(f, x_data, eps=1e-5):
    grad = np.zeros_like(x_data)
    it = np.nditer(x_data, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x_data[idx]

        x_data[idx] = orig + eps
        f_plus = f()

        x_data[idx] = orig - eps
        f_minus = f()

        x_data[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2 * eps)
        it.iternext()
    return grad


def check_linear_relu_network():
    np.random.seed(0)
    batch_size, in_dim, hidden_dim, out_dim = 4, 5, 6, 3

    model = Sequential(Linear(in_dim, hidden_dim), ReLU(), Linear(hidden_dim, out_dim))
    x_data = np.random.randn(batch_size, in_dim)
    labels = np.random.randint(0, out_dim, size=batch_size)

    x = Tensor(x_data.copy(), requires_grad=False)
    logits = model(x)
    loss, _ = softmax_cross_entropy(logits, labels)
    model.zero_grad()
    loss.backward()
    analytical_grad_W1 = model.layers[0].W.grad.copy()

    def forward_loss():
        x2 = Tensor(x_data.copy(), requires_grad=False)
        logits2 = model(x2)
        loss2, _ = softmax_cross_entropy(logits2, labels)
        return loss2.data

    numerical_grad_W1 = numerical_gradient(forward_loss, model.layers[0].W.data)

    diff = np.abs(analytical_grad_W1 - numerical_grad_W1)
    rel_error = diff / (np.abs(analytical_grad_W1) + np.abs(numerical_grad_W1) + 1e-8)

    print("Max absolute difference: ", diff.max())
    print("Max relative error:      ", rel_error.max())
    assert rel_error.max() < 1e-4
    print("Gradient check passed.")


if __name__ == "__main__":
    check_linear_relu_network()
