import numpy as np
from sklearn.neighbors import KernelDensity
from src.config import ATTACK_RATIOS


def perform_kde_attack(model, X_train, X_test, y_train, y_test):

    print("Extracting benign samples for KDE...")

    X_normal = X_train[y_train == 0]

    print("Benign samples:", X_normal.shape)

    print("Fitting KDE...")

    kde = KernelDensity(
        kernel="gaussian",
        bandwidth=1e-5   # fixed bandwidth
    )

    kde.fit(X_normal)

    results = {}

    for ratio in ATTACK_RATIOS:
        print(f"\nGenerating attack with ratio {ratio}...")

        num_samples = int(len(X_test) * ratio)

        # Generate benign-like samples
        X_fake = kde.sample(num_samples)

        # Find malicious indices
        malicious_indices = np.where(y_test == 1)[0]

        # Select subset to replace
        replace_indices = np.random.choice(
            malicious_indices,
            size=min(num_samples, len(malicious_indices)),
            replace=False
        )

        X_attacked = X_test.copy()
        y_attacked = y_test.copy()

        # Replace malicious samples with benign-like samples
        X_attacked[replace_indices] = X_fake[:len(replace_indices)]

        # Keep their label as malicious (1)
        y_attacked[replace_indices] = 1

        loss, acc = model.evaluate(X_attacked, y_attacked, verbose=0)

        print(f"Attack {ratio * 100}% → Accuracy: {acc}")

        results[ratio] = float(acc)

    return results