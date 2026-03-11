import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset configurations to loop through
dataset_configs = [
    {
        'id': 1,
        'high_dim': True
    },
    {
        'id': 2,
        'high_dim': True
    },
    {
        'id': 3,
        'high_dim': False
    },
    {
        'id': 4,
        'high_dim': False
    }
]

MISSING_VALUE = 1.00000000000000e+99
LAST_NAME = "Song"

def load_data(dataset_id):
    print(f"Loading files for Dataset {dataset_id}")
    try:
        train_data_path = os.path.join(BASE_DIR, "classification", f"TrainData{dataset_id}.txt")
        test_data_path = os.path.join(BASE_DIR, "classification", f"TestData{dataset_id}.txt")
        label_data_path = os.path.join(BASE_DIR, "classification", f"TrainLabel{dataset_id}.txt")
        
        X_train = pd.read_csv(train_data_path, sep=r"\s+", header=None)
        X_test = pd.read_csv(test_data_path, sep=r"\s+", header=None)
        y_train = pd.read_csv(label_data_path, sep=r"\s+", header=None)
        
        # Convert to 1D array if needed for sklearn
        if y_train.shape[1] == 1:
            y_train = y_train.iloc[:, 0].values
        else:
            y_train = y_train.values.flatten()
        return X_train, X_test, y_train
    except FileNotFoundError as e:
        print(f"Error: File not found for Dataset {dataset_id}: {e}")
        return None, None, None

# Clean data by replacing missing values with NaN before replacing with median
def clean_data(df):
    return df.mask(df > 1e98, np.nan)

# Custom pipeline for high-dimensional and low-dimensional datasets
def build_pipeline(is_high_dim):
    steps = []
    steps.append(('imputer', SimpleImputer(strategy='median')))

    if is_high_dim:
        steps.extend([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=0.95, random_state=42)),
            ('clf', SVC(kernel='linear', random_state=42))
        ])
    else:
        steps.extend([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
    
    return Pipeline(steps)

# Create predictions file for each dataset
def save_predictions(dataset_id, predictions):
    filename = f"{LAST_NAME}Classification{dataset_id}.txt"
    np.savetxt(filename, predictions, fmt='%d')
    print(f"Predictions saved to {filename}")

def process_dataset(config):
    ds_id = config['id']
    is_high_dim = config['high_dim']

    print(f"\n--- Processing Dataset {ds_id} (High Dim: {is_high_dim}) ---")

    X_train_raw, X_test_raw, y_train = load_data(ds_id)
    if X_train_raw is None:
        return

    X_train = clean_data(X_train_raw)
    X_test = clean_data(X_test_raw)

    model = build_pipeline(is_high_dim)

    print(f"Training model (Features: {X_train.shape[1]})")
    model.fit(X_train, y_train)

    print("Predicting test labels.")
    predictions = model.predict(X_test)

    save_predictions(ds_id, predictions)

def main():
    for config in dataset_configs:
        process_dataset(config)


if __name__ == "__main__":
    main()