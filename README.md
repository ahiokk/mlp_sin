# Learning sin(x) with a NumPy neural network

[Read in Russian](README_RU.md)

I implemented the forward pass and backpropagation in NumPy to see how a small multilayer perceptron fits `sin(x)` on the interval `[-2π, 2π]`.

## Run the experiment

```bash
python -m pip install numpy matplotlib
python mlp_sin.py
```

[The script](mlp_sin.py) trains the network with gradient descent and plots both the mean squared error over time and the predicted curve alongside the sine function.

The example uses a single input, 30 hidden units and a single output.

```python
model = MLP([1, 30, 1], activation='tanh')
```

To compare activation functions, change `tanh` to `sigmoid` or `relu` and run the script again.
