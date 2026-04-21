import matplotlib.pyplot as plt
import os

def plot_results(baseline_acc, attack_results):

    os.makedirs("results/plots", exist_ok=True)

    # Sort results (IMPORTANT)
    attack_results = dict(sorted(attack_results.items()))

    ratios = list(attack_results.keys())
    accs = list(attack_results.values())

    # Convert ratios to percentage
    ratios_percent = [r * 100 for r in ratios]

    plt.figure()

    # Plot baseline point (0%)
    plt.plot([0] + ratios_percent, [baseline_acc] + accs, marker='o')

    plt.xlabel("Attack Ratio (%)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Drop under KDE Attack")
    plt.grid()

    plt.savefig("results/plots/accuracy_drop.png")
    plt.show()