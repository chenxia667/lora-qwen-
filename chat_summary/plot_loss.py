# plot_loss.py
import matplotlib.pyplot as plt
import re

# 读取 train_loss.txt
steps = []
losses = []
with open("train_loss.txt", "r") as f:
    for line in f:
        # 假设格式: "step 100: loss=2.345"
        match = re.search(r"step (\d+): loss=([\d.]+)", line)
        if match:
            steps.append(int(match.group(1)))
            losses.append(float(match.group(2)))

# 绘制曲线
plt.figure(figsize=(10, 5))
plt.plot(steps, losses, marker='o', linestyle='-', color='b')
plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.grid(True)
plt.savefig("loss_curve.png")
plt.show()