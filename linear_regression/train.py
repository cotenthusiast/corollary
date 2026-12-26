# Run from the repo root: python -m linear_regression.train
import cotorch

from linear_regression.data import load_data
from save import save_metrics, save_plot, save_weights

x_train, y_train, x_val, y_val = load_data()

# TODO: model and training loop
