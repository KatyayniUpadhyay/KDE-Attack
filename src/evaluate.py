import matplotlib.pyplot as plt
import json
import os

def plot_results(baseline_acc, attack_results):

    os.makedirs("results/plots", exist_ok=True)

    ratios = list(attack_results.keys())
    accs = list(attack_results.values())

    plt.figure()
    plt.plot([0] + ratios, [baseline_acc] + accs)
    plt.xlabel("Attack Ratio")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Drop under KDE Attack")

    plt.savefig("results/plots/accuracy_drop.png")
    plt.close()