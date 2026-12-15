"""
Support Vector Machine from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - standardize_features
import numpy as np

def standardize_features(x):
    # TODO: rescale each column of x to have mean 0 and std 1 (leave zero-std columns alone).
    x = np.asarray(x, dtype = float)
    x_mean = np.mean(x, axis = 0)
    x_std = np.std(x, axis = 0)
    x_std[x_std == 0] = 1.0
    return (x - x_mean) / x_std

# Step 2 - initialize_parameters
import numpy as np

def initialize_parameters(n_features):
    """Return a dict with 'w' of shape (n_features,) and scalar 'b'."""
    # TODO: create starting weights and bias for a linear SVM
    return {
        'w':np.zeros(n_features, dtype = float),
        'b':0.0,
    }

# Step 3 - compute_scores
import numpy as np

def compute_scores(x, params):
    """Return raw linear scores x @ w + b, shape (n_samples,)."""
    # TODO: score each example as a linear function of the current weights and bias.
    score = x @ params['w'].T + params['b']
    return score

# Step 4 - predict_from_scores
import numpy as np

def predict_from_scores(scores):
    # TODO: convert a 1-D array of raw scores into +1 / -1 class predictions.
    label = -np.ones(scores.shape[0])
    positive = np.where(scores >= 0)
    label[positive] = 1
    return label

# Step 5 - hinge_loss_example
def hinge_loss_example(score, y):
    # TODO: return the hinge loss for a single example with raw score `score` and label y in {-1, +1}.
    if y * score >= 1:
        return 0.0
    else:
        return (1 - y * score)

# Step 6 - svm_objective
def svm_objective(x, y, params, reg_lambda):
    # TODO: return mean hinge loss over the dataset plus reg_lambda * (w dot w)
    scores = compute_scores(x, params)
    hinge_loss = [
        hinge_loss_example(score, label) 
        for score, label in zip(scores, y)
                ]
    loss_mean = np.mean(hinge_loss)
    w = params['w']
    reg_penalty = reg_lambda * (w @ w)
    return (loss_mean + reg_penalty)

# Step 7 - compute_gradients
import numpy as np

def compute_gradients(x, y, params, reg_lambda):
    """Return {'dw': ndarray shape (n_features,), 'db': float} = gradient of svm_objective."""
    # TODO: compute the gradient of the SVM objective wrt params['w'] and params['b'].
    scores = compute_scores(x, params)
    margins_vector = 1 - y * scores

    active_m = np.where(margins_vector > 0)[0]

    n = x.shape[0]
    x_active = x[active_m]
    y_active = y[active_m]

    dw = -(x_active.T @ y_active) / n + 2 * reg_lambda * params['w']
    db = -y_active.sum() / n

    return {"dw": dw, "db":float(db)}

# Step 8 - apply_update
def apply_update(params, grads, learning_rate):
    # TODO: return a new params dict after one gradient-descent step on 'w' and 'b'.
    w = params['w']
    b = params['b']
    
    w = w -  grads['dw'] * learning_rate
    b = b -  grads['db'] * learning_rate

    return {
        'w': w,
        'b': b,
    }

# Step 9 - train_svm
def train_svm(x, y, learning_rate, reg_lambda, n_epochs):
    # TODO: fit a linear SVM by repeatedly updating parameters over n_epochs passes.
    params = initialize_parameters(x.shape[1])

    for _ in range(n_epochs):

        grads = compute_gradients(x,y, params, reg_lambda)
        params = apply_update(params, grads, learning_rate)


    return params

# Step 10 - predict_labels
import numpy as np

def predict_labels(x, params):
    # TODO: return an array of {-1, +1} labels, one per row of x, using params['w'] and params['b'].
    scores = compute_scores(x, params)
    return predict_from_scores(scores)

# Step 11 - accuracy_score
import numpy as np

def accuracy_score(y_pred, y_true):
    # TODO: return the fraction of positions where y_pred equals y_true.
    return float(np.mean(y_pred == y_true))

