import numpy as np
from sklearn.neighbors import KernelDensity
from src.model import build_model
from src.config import BATCH_SIZE, EPOCHS


def generate_attacked_training_data(model, X_train, y_train, attack_ratio=0.2):
    """
    Create adversarial training samples using same replacement logic
    used in attack phase.
    """

    X_normal = X_train[y_train == 0]

    kde = KernelDensity(kernel="gaussian", bandwidth=1e-5)
    kde.fit(X_normal)

    num_samples = int(len(X_train) * attack_ratio)

    malicious_indices = np.where(y_train == 1)[0]

    replace_indices = np.random.choice(
        malicious_indices,
        size=min(num_samples, len(malicious_indices)),
        replace=False
    )

    X_fake = kde.sample(len(replace_indices))

    X_attacked = X_train.copy()
    y_attacked = y_train.copy()

    # Replace malicious samples with benign-like samples
    X_attacked[replace_indices] = X_fake
    y_attacked[replace_indices] = 1  # keep malicious label

    return X_attacked, y_attacked


def train_defensive_model(model, X_train, y_train, defense_ratio=0.2):

    print(f"\nGenerating adversarial training data ({defense_ratio*100}%)...")

    X_adv, y_adv = generate_attacked_training_data(
        model, X_train, y_train, attack_ratio=defense_ratio
    )

    print("Retraining defensive model...")

    defensive_model = model

    defensive_model.fit(
        X_adv,
        y_adv,
        epochs=5,  # smaller fine-tuning
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        verbose=1
    )

    return defensive_model