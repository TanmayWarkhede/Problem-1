import numpy as np


def precision_at_k(actual, predicted, k=10):
    predicted = predicted[:k]
    return len(set(predicted) & set(actual)) / k


def recall_at_k(actual, predicted, k=10):
    predicted = predicted[:k]
    return len(set(predicted) & set(actual)) / len(actual)
