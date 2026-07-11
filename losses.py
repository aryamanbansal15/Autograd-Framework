import numpy as np
from tensor import Tensor


def softmax_cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    batch_size = logits.data.shape[0]

    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

    correct_logprobs = -np.log(probs[np.arange(batch_size), labels] + 1e-12)
    loss_value = correct_logprobs.mean()

    out = Tensor(loss_value, (logits,), "softmax_cross_entropy")

    def _backward():
        if logits.requires_grad:
            grad = probs.copy()
            grad[np.arange(batch_size), labels] -= 1
            grad /= batch_size
            logits.grad += grad * out.grad

    out._backward = _backward
    return out, probs
