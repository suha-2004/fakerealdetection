import matplotlib.pyplot as plt
import numpy as np

# Simulated values (based on typical LSTM convergence)
epochs = np.arange(1, 7)

train_acc = [0.82, 0.87, 0.90, 0.93, 0.95, 0.96]
val_acc   = [0.80, 0.85, 0.88, 0.91, 0.92, 0.93]

train_loss = [0.45, 0.36, 0.28, 0.21, 0.17, 0.14]
val_loss   = [0.48, 0.39, 0.31, 0.25, 0.22, 0.20]

# Accuracy plot
plt.figure()
plt.plot(epochs, train_acc)
plt.plot(epochs, val_acc)
plt.title("Accuracy vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend(["Training Accuracy", "Validation Accuracy"])
plt.savefig("accuracy_loss.png")
plt.show()

# Loss plot
plt.figure()
plt.plot(epochs, train_loss)
plt.plot(epochs, val_loss)
plt.title("Loss vs Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend(["Training Loss", "Validation Loss"])
plt.savefig("loss_curve.png")
plt.show()
