import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from src.config import DATA_PATH, TEST_SIZE, RANDOM_STATE

def load_data():

    df = pd.read_csv(DATA_PATH)

    df = df.select_dtypes(include=[np.number])

    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    joblib.dump(scaler, "models/scaler.pkl")

    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )