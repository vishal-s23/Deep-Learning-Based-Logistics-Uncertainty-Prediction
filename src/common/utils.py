import pickle
import os

def save_scaler(scaler, filepath):
    """Save a scaler object to file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(scaler, f)

def load_scaler(filepath):
    """Load a scaler object from file"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)
