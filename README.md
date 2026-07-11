# autograd-framework

A small autograd engine built from scratch in NumPy, similar in spirit to PyTorch's core, with a working training run on a real classification task.

## Files

- `tensor.py` - Tensor class with automatic differentiation
- `nn.py` - Linear, ReLU, Sequential layers
- `optim.py` - SGD optimizer with momentum
- `losses.py` - Fused softmax + cross-entropy loss
- `gradcheck.py` - Verifies the backward pass using finite differences
- `train_digits.py` - Trains an MLP on the sklearn digits dataset

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy scikit-learn
```

## Run

Verify the autograd math is correct:

```bash
python3 gradcheck.py
```

Train the model:

```bash
python3 train_digits.py
```

Gets to about 98% test accuracy on the digits dataset after 60 epochs.

## Example

```python
from tensor import Tensor
from nn import Linear, ReLU, Sequential
from losses import softmax_cross_entropy
import numpy as np

model = Sequential(Linear(4, 8), ReLU(), Linear(8, 2))
x = Tensor(np.random.randn(3, 4), requires_grad=False)
labels = np.array([0, 1, 0])

logits = model(x)
loss, probs = softmax_cross_entropy(logits, labels)
loss.backward()

print(loss.data)
print(model.layers[0].W.grad)
```
