import numpy as np
from src.config import BATCH_SIZE


def generate_boundary_attack(model, X, epsilon=0.05):
    """
    Simulate DeepFool-style boundary attack.
    Push samples slightly toward decision boundary.
    """

    preds = model.predict(X, verbose=0)

    # Convert predictions into direction
    direction = (preds > 0.5).astype(int)
    direction = np.where(direction == 1, -1, 1)

    # Small perturbation
    noise = epsilon * direction

    X_adv = X + noise

    return X_adv


def train_final_defense_model(model, X_train, y_train):
    """
    Train ONE defense model using adversarial training.
    """

    print("\nGenerating boundary-based adversarial samples...")

    X_adv = generate_boundary_attack(model, X_train, epsilon=0.05)

    # Combine clean + adversarial data
    X_combined = np.vstack([X_train, X_adv])
    y_combined = np.hstack([y_train, y_train])

    print("Training defense model on augmented data...")

    model.fit(
        X_combined,
        y_combined,
        epochs=5,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        verbose=1
    )

    return model