import os
from src.train import train
from src.kde_attack import perform_kde_attack
from src.evaluate import plot_results
from src.kde_detector import KDEDetector
from sklearn.metrics import classification_report


def main():

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    print("====================================================")
    print("STEP 1: Training Baseline Model")
    print("====================================================")

    model, X_train, X_test, y_train, y_test = train()

    print("\n====================================================")
    print("STEP 2: Evaluating Model Under KDE Attack")
    print("====================================================")

    baseline_acc, attack_results, X_attacked, y_attacked, attack_mask = perform_kde_attack(
        model,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nAttack Results:")
    print(attack_results)

    print("\nPlotting results...")
    plot_results(baseline_acc, attack_results)

    # ====================================================
    # 🔥 STEP 3: DETECTION
    # ====================================================

    print("\n====================================================")
    print("STEP 3: Detecting Adversarial Samples")
    print("====================================================")

    detector = KDEDetector()

    detector.fit(X_train, y_train)

    # ✅ Use smaller sample for fast detection
    X_sample = X_attacked[:2000]
    mask_sample = attack_mask[:2000]

    preds, scores = detector.predict(X_sample)

    print("\nDetection Results:")
    print(classification_report(mask_sample, preds))

    # Optional: detection accuracy
    detection_acc = (preds == mask_sample).mean()
    print(f"\nDetection Accuracy: {detection_acc}")


if __name__ == "__main__":
    main()