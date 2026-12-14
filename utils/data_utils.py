import csv
import pandas as pd


def append_csv_row(csv_path, row):
    """Append a single row of features and label to a CSV file."""
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def load_training_data(csv_path):
    """Load feature matrix X and target labels y from the training CSV."""
    df = pd.read_csv(csv_path, header=None)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return X, y
