import csv 
import matplotlib.pyplot as plt

epochs = []
losses = []

with open("loss_history.csv", "r") as f:
    reader = csv.reader(f)
    next(reader)  # Skip header
    for row in reader:
        epochs.append(int(row[0]))
        losses.append(float(row[1]))

plt.figure()
plt.plot(epochs, losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.grid()
plt.show()