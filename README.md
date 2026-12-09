# Fruit Classification with a Neural Network from Scratch

Course project for **Computational Intelligence** at Amirkabir University of Technology.

The goal was to classify images of four kinds of fruit with a small fully connected neural network, written only with NumPy (no deep learning framework). The images are given as pre-extracted feature vectors.

## Steps

The project was built up in stages, each in its own file:

1. **Data preparation** (`main 20.40.42.py`): load the feature vectors and labels, keep only the 102 features with the highest variance, scale them to `[0, 1]`, and one-hot encode the four labels.
2. **Feed-forward only**: a network with layers `102 → 150 → 60 → 4` and sigmoid activations, using random weights. As expected, accuracy is close to chance (about 25%).
3. **Backpropagation** (`BackPropagation.py`): training with mini-batch gradient descent, written with explicit loops.
4. **Vectorized training** (`Vectorization.py`): the same algorithm rewritten with matrix operations. Training time dropped from about two minutes to under thirty seconds, and the cost per epoch is plotted with Matplotlib.
5. **Testing** (`test.py`): the trained network is evaluated on the held-out test set. In my runs, train and test accuracy both reached roughly 90%.

The full report, with plots for each step, is in `fruits classification.pdf` (in Persian).

## Running

The dataset (`Datasets/*.pkl`) was provided by the course and is not included in this repository. With the files in place:

```bash
pip install numpy matplotlib
python Vectorization.py   # train and plot the cost
python test.py            # train and evaluate on the test set
```
