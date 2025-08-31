############ CODE BLOCK 0 ################
#^ DO NOT CHANGE THIS LINE

import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from sklearn.preprocessing import scale as sk_scale
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.utils import shuffle as sk_shuffle

############ CODE BLOCK 1 ################
#^ DO NOT CHANGE THIS LINE

def helpful_eq(a, b, failing_is_good=False):
    """Basically `==` after rounding with prints. 
    `a` and `b` can be numbers or (>1D) (NumPy) arrays."""
    def print_bad_news():
        print(a)
        print("helpful_eq(...) fail: ^ does not equal:")
        print(b)

    try:
        if hasattr(a, "__len__"):
            r = np.allclose(a, b, atol=1e-3)
        else:
            r = round(a, 3) == round(b, 3)
        if failing_is_good:
            r = not r
        if not r:
            print_bad_news()
        return r
    except Exception as e:
        print_bad_news()
        print("And/or we encountered exception message")
        print(e)
        return False


def mean_squared_error(true, pred):
    """`true` and `pred` should be (numpy.nd)arrays with similar shapes.
    Returns mean (over instances/rows) of sum of squared feature difference (in columns)."""
    return np.mean(((true - pred) ** 2).mean(axis=1))


class NFolds:
    def __init__(self, X, y, n_folds=5, seed=42):
        """ Initialize the KFolds instance

        :param X: numpy.ndarray of feature columns 
        :param y: numpy.ndarray of labels
        :param n_folds: number of folds desired
        :param seed: random seed, if you want reproducible results (optional)

        After initialization, self.folds will store n_folds folds.
        Each fold is a pair of arrays with training indices and test indices.
        The folds are as evenly distributed in size as possible.
        All the test segments are pairwise disjoint.
        """
        self.X = X
        self.y = y
        self.n_folds = n_folds
        self.folds = []
        indices = np.arange(X.shape[0])
        if seed is not None:
            np.random.seed(seed=seed)
        np.random.shuffle(indices)
        fold_size = X.shape[0] / n_folds
        for fold_num in range(n_folds):
            test = indices[int(fold_num * fold_size): int((fold_num + 1) * fold_size)]
            train = np.concatenate([indices[: int(fold_num * fold_size)],
                                    indices[int((fold_num + 1) * fold_size):]])
            self.folds.append((train, test))

    def get_fold(self, fold_num):
        """ Get the training and test data of the fold_num-th fold

        :param fold_num: Which fold's division of the data to use
        :return: Training and test features/labels
        """
        train, test = self.folds[fold_num]
        X_train = self.X[train]
        X_test = self.X[test]
        y_train = self.y[train]
        y_test = self.y[test]
        return X_train, X_test, y_train, y_test

############ CODE BLOCK 2 ################
#^ DO NOT CHANGE THIS LINE

def center_and_scale(X):
    X_modified = X.copy()
    centers = X.mean(axis=0)
    stds = X.std(axis=0)
    normalized_X = (X - centers) / stds
    return normalized_X, centers, stds
    
    """`X` is a numpy.ndarray. Rows represent instances. Columns represent feature values.
    First output is a modified copy of `X` where mean of individual features is 0 and 
    standard deviation is 1. The second and third output are original values of said mean and 
    standard deviation respectively."""



def uncenter_and_unscale(X_norm, orig_center, orig_std):
    X = (X_norm * orig_std) + orig_center
    return X
    """`X_norm` is a numpy.ndarray. Rows represent instances. Columns represent feature values,
    now with mean 0 and standard deviation 1. Output is a modified copy of `X_norm` with values of
    `orig_center` as column means and values of `orig_std` as column standard deviations. (This
    function thus reverses `center_and`scale`.)"""

############ CODE BLOCK 3 ################
#^ DO NOT CHANGE THIS LINE

def svd_to_directions_and_new_features(U, Sigma_elements, V_transpose, k):

    Sigma_k = np.diag(Sigma_elements[:k])
    principal_directions = V_transpose[:k, :]
    new_features = U[:, :k].dot(Sigma_k)

    return principal_directions, new_features
    
    """ Input is output of `numpy.linalg.svd(..., full_matrices=False)` and `k` indicating # of 
    components. First output is `k`-by-d principal directions matrix numpy.ndarray; second output is n-by-`k` newly constructed feature matrix 
    numpy.ndarray.
    """

############ CODE BLOCK 4 ################
#^ DO NOT CHANGE THIS LINE

def score_new_data(new_X, orig_center, orig_std, principal_directions):
    new_X_normalized = (new_X - orig_center) / orig_std
    if principal_directions.shape[0] != new_X_normalized.shape[1]:
        principal_directions = principal_directions.transpose()
    new_features = new_X_normalized.dot(principal_directions)
    return new_features
    """`new_X` is a numpy.ndarray. Rows represent instances. Columns represent feature values.
    First, create a modified copy of `new_X` as if normalizing it using `orig_center` and 
    `orig_std`. These params refer to feature means and standard deviations respectively. 
    Output is a representation of this normalized `new_X` in terms of `newly constructed features`, i.e., a newly constructed feature matrix."""

############ CODE BLOCK 5 ################
#^ DO NOT CHANGE THIS LINE

def mean_impute(X_train, X_test):
    means = np.nanmean(X_train, axis=0)
    X_train_impute = np.where(np.isnan(X_train), np.expand_dims(means, axis=0), X_train)
    X_test_impute = np.where(np.isnan(X_test), np.expand_dims(means, axis=0), X_test)
    return X_train_impute, X_test_impute
    """We assume numpy.ndarrays `X_train` and `X_test` only have numpy.nan as missing values in 
    their numerical features (columns). The output should be modified copies of `X_train` and 
    `X_test` where the missing values are replaced by the mean of the column of `X_train` in which 
    the value was missing. (The test might enlighten you.)"""

############ CODE BLOCK 6 ################
#^ DO NOT CHANGE THIS LINE

def only_num(X, non_num_idx):
    num_idx = [i for i in range(X.shape[1]) if i not in non_num_idx]
    X_num_only = X[:, num_idx]
    return X_num_only
    
    """The columns of numpy.ndarray `X` whose indices are stored in `non_num_idx` are not 
    numerical. Return a modified copy of `X` that does _not_ contain these columns."""

############ CODE BLOCK 7 ################
#^ DO NOT CHANGE THIS LINE

def replace_num_with_new_features(X, non_num_idx, score):
    """The columns of numpy.ndarray X whose indices are stored in non_num_idx are not 
    numerical. Return a modified copy of X that has unchanged non-numerical features but in 
    which the numerical features are replaced by the elements of the newly constructed feature matrix numpy.ndarray."""
    assert all([i == non_num_idx[i] for i in range(len(non_num_idx))])
    X_copy = X.copy()
    num_idx = [i for i in range(X.shape[1]) if i not in non_num_idx]
    score = np.array(score)
    X_copy[:, num_idx[:score.shape[1]]] = score
    
    return X_copy

############ CODE BLOCK 8 ################
#^ DO NOT CHANGE THIS LINE

def repeated_cross_validation(X, y, n_repeats, n_folds, non_num_idx, pca_k=False):
    results = np.zeros((n_repeats, n_folds))

    for i in range(n_repeats):
        folds = NFolds(X, y, n_folds=n_folds, seed=i)
        
        for j in range(n_folds):
            X_train, X_test, y_train, y_test = folds.get_fold(j)
            
            X_train_pre, X_test_pre = preprocess(X_train, X_test, non_num_idx, pca_k)
            
            model = SVC(random_state=(i+1)*(j+1))
            model.fit(X_train_pre, y_train)
            
            accuracy = model.score(X_test_pre, y_test)
            
            results[i, j] = accuracy
    
    mean_accuracies = np.mean(results, axis=0)
    return mean_accuracies
    """For i = 0, ...n_repeats, create X and y folds with seed i. Then perform regular
    cross validation per set of folds. This regular CV includes 
    preprocess(X_train, X_test, non_num_idx, pca_k) and training an
    SVC(random_state=(i+1)*(j+1)) where j is the index of the test fold. Return an 
    n_repeats-by-n_folds numpy.ndarray of mean accuracies per test fold."""

