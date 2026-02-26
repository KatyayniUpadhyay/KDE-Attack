import json
from src.train import train
from src.kde_attack import perform_kde_attack
from src.evaluate import plot_results

def main():

    print("Training baseline model...")
    model, X_train, X_test, y_train, y_test = train()

    print("\nRunning KDE attack...")
    attack_results = perform_kde_attack(
        model,
        X_train, X_test,
        y_train, y_test
    )

    print("\nAttack Results:", attack_results)

    plot_results(0.999, attack_results)  # temporary baseline

if __name__ == "__main__":
    main()
