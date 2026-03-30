"""
src package exports the main functions used by the application.

This allows other files, such as __main__.py, to import the
project modules from one central location.
"""

from .preprocess import load_and_split_data
from .features import get_dataset_summary, get_sample_rows
from .train import train_model, test_model
from .predict import predict_model, evaluate_predictions, model_accuracy

__all__ = [
    # preprocess
    "load_and_split_data",

    # features
    "get_dataset_summary",
    "get_sample_rows",

    # training
    "train_model",
    "test_model",

    # prediction / evaluation
    "predict_model",
    "evaluate_predictions",
    "model_accuracy",
]