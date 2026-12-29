import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

X = torch.tensor([
    [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0], [1.0, 5.0],
    [2.0, 1.0], [2.0, 2.0], [2.0, 3.0], [2.0, 4.0], [2.0, 5.0],
    [3.0, 1.0], [3.0, 2.0], [3.0, 3.0], [3.0, 4.0], [3.0, 5.0],
    [4.0, 1.0], [4.0, 2.0], [4.0, 3.0], [4.0, 4.0], [4.0, 5.0],
    [5.0, 1.0], [5.0, 2.0], [5.0, 3.0], [5.0, 4.0], [5.0, 5.0],
    [6.0, 1.0], [6.0, 2.0], [6.0, 3.0], [6.0, 4.0], [6.0, 5.0],
    [7.0, 1.0], [7.0, 2.0], [7.0, 3.0], [7.0, 4.0], [7.0, 5.0],
    [8.0, 1.0], [8.0, 2.0], [8.0, 3.0], [8.0, 4.0], [8.0, 5.0],
    [9.0, 1.0], [9.0, 2.0], [9.0, 3.0], [9.0, 4.0], [9.0, 5.0],
    [10.0, 1.0], [10.0, 2.0], [10.0, 3.0], [10.0, 4.0], [10.0, 5.0],
    [1.0, 6.0], [2.0, 6.0], [3.0, 6.0], [4.0, 6.0], [5.0, 6.0],
    [6.0, 6.0], [7.0, 6.0], [8.0, 6.0], [9.0, 6.0], [10.0, 6.0],
    [1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [4.0, 7.0], [5.0, 7.0],
    [6.0, 7.0], [7.0, 7.0], [8.0, 7.0], [9.0, 7.0], [10.0, 7.0],
    [1.0, 8.0], [2.0, 8.0], [3.0, 8.0], [4.0, 8.0], [5.0, 8.0],
    [6.0, 8.0], [7.0, 8.0], [8.0, 8.0], [9.0, 8.0], [10.0, 8.0],
    [1.0, 9.0], [2.0, 9.0], [3.0, 9.0], [4.0, 9.0], [5.0, 9.0],
    [6.0, 9.0], [7.0, 9.0], [8.0, 9.0], [9.0, 9.0], [10.0, 9.0],
    [1.0, 10.0], [2.0, 10.0], [3.0, 10.0], [4.0, 10.0], [5.0, 10.0],
    [6.0, 10.0], [7.0, 10.0], [8.0, 10.0], [9.0, 10.0], [10.0, 10.0]
], device=device)

Y = torch.tensor([
    [1.0], [2.0], [3.0], [4.0], [5.0],
    [2.0], [4.0], [6.0], [8.0], [10.0],
    [3.0], [6.0], [9.0], [12.0], [15.0],
    [4.0], [8.0], [12.0], [16.0], [20.0],
    [5.0], [10.0], [15.0], [20.0], [25.0],
    [6.0], [12.0], [18.0], [24.0], [30.0],
    [7.0], [14.0], [21.0], [28.0], [35.0],
    [8.0], [16.0], [24.0], [32.0], [40.0],
    [9.0], [18.0], [27.0], [36.0], [45.0],
    [10.0], [20.0], [30.0], [40.0], [50.0],
    [6.0], [12.0], [18.0], [24.0], [30.0],
    [36.0], [42.0], [48.0], [54.0], [60.0],
    [7.0], [14.0], [21.0], [28.0], [35.0],
    [42.0], [49.0], [56.0], [63.0], [70.0],
    [8.0], [16.0], [24.0], [32.0], [40.0],
    [48.0], [56.0], [64.0], [72.0], [80.0],
    [9.0], [18.0], [27.0], [36.0], [45.0],
    [54.0], [63.0], [72.0], [81.0], [90.0],
    [10.0], [20.0], [30.0], [40.0], [50.0],
    [60.0], [70.0], [80.0], [90.0], [100.0]
], device=device)


model = nn.Sequential(
    nn.Linear(2, 7777),
    nn.ReLU(),
    nn.Linear(7777, 1)
).to(device)

loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(epochs=10000):
    for epoch in range(epochs):
        pred = model(X)
        loss = loss_fn(pred, Y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            print(f"Epoch: {epoch} | loss={loss.item():.6f}")

    with torch.no_grad():
        pred = model(X)
        print("Predictions:")
        for i in range(len(X)):
            print(f"  {X[i].tolist()} -> {pred[i].item():.4f} (expected {Y[i].item()})")

        torch.save(model.state_dict(), "flymind_multi.pth")
    print("Model saved to flymind_multi.pth")

if input("Do you want to train the model? (y/n): ").strip().lower() == 'y':
    train()
else:
    try:
        model.load_state_dict(torch.load("flymind_multi.pth", map_location=device))
        model.eval()
        print("Model loaded from flymind_multi.pth")
    except FileNotFoundError:
        print("Model file not found. Please train the model first.")
        exit()

def main():
    cmd = input("User (x1 x2): ").strip()
    if cmd.lower() == "exit":
        return True
    try:
        parts = cmd.split()
        x1, x2 = float(parts[0]), float(parts[1])
        tensor = torch.tensor([[x1, x2]], device=device)
        with torch.no_grad():
            pred = model(tensor).item()
            print(f"FlyMind: {pred:.4f}")
    except (ValueError, IndexError):
        print("Enter two numbers separated by space or 'exit'")
    return False

if __name__ == "__main__":
    while True:
        if main():
            print("FlyMind: bye")
            break