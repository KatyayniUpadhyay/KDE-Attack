import json
from src.model import build_model
from src.data_loader import load_data
from src.config import EPOCHS, BATCH_SIZE
import os

def train():

    X_train, X_test, y_train, y_test = load_data()

    model = build_model(X_train.shape[1])

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2
    )

    loss, acc = model.evaluate(X_test, y_test)

    model.save("models/dnn_model.h5")

    print("Baseline Accuracy:", acc)

    return model, X_train, X_test, y_train, y_test