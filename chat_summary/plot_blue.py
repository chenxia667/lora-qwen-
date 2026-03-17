# plot_bleu.py
import matplotlib.pyplot as plt
import sys

def main():
    bleu_file = "bleu_scores.txt"
    try:
        with open(bleu_file, "r") as f:
            scores = [float(line.strip()) for line in f if line.strip()]
    except FileNotFoundError:
        print(f"File {bleu_file} not found. Please run inference_batch.py first to generate it.")
        sys.exit(1)

    if not scores:
        print("No scores found.")
        return

    plt.figure(figsize=(10, 5))
    plt.hist(scores, bins=30, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel("BLEU-1 Score")
    plt.ylabel("Frequency")
    plt.title("Distribution of BLEU-1 Scores")
    plt.grid(True, alpha=0.3)
    plt.savefig("bleu_distribution.png", dpi=150)
    plt.show()
    print("BLEU distribution saved as bleu_distribution.png")

if __name__ == "__main__":
    main()