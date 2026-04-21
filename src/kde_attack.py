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
        bandwidth=0.5
    )

    kde.fit(X_normal)

    results = {}

    # Baseline accuracy
    _, baseline_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nBaseline Accuracy: {baseline_acc}")

    # 👉 store LAST attacked dataset for detection
    final_X_attacked = None
    final_y_attacked = None
    attack_mask = None

    for ratio in ATTACK_RATIOS:
        print(f"\nGenerating attack with ratio {ratio}...")

        num_samples = int(len(X_test) * ratio)

        X_fake = kde.sample(num_samples)

        malicious_indices = np.where(y_test == 1)[0]

        replace_indices = np.random.choice(
            malicious_indices,
            size=min(num_samples, len(malicious_indices)),
            replace=False
        )

        X_attacked = X_test.copy()
        y_attacked = y_test.copy()

        X_attacked[replace_indices] = X_fake[:len(replace_indices)]

        # 👉 mark which samples were attacked
        current_mask = np.zeros(len(X_test))
        current_mask[replace_indices] = 1

        loss, acc = model.evaluate(X_attacked, y_attacked, verbose=0)

        print(f"Attack {ratio * 100}% → Accuracy: {acc}")

        results[ratio] = float(acc)

        # 👉 keep last attack (highest ratio)
        final_X_attacked = X_attacked
        final_y_attacked = y_attacked
        attack_mask = current_mask

    return baseline_acc, results, final_X_attacked, final_y_attacked, attack_mask