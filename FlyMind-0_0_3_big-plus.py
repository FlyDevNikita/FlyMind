import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
], device=device)

Y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0]
], device=device)

model = nn.Sequential(
    nn.Linear(2, 6666),
    nn.ReLU(),
    nn.Linear(6666, 1)
).to(device)

loss_fn = nn.BCEWithLogitsLoss()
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
        pred = torch.sigmoid(model(X))
        print("Predictions:")
        for i in range(4):
            print(f"  {X[i].tolist()} -> {pred[i].item():.4f} (expected {Y[i].item()})")

    torch.save(model.state_dict(), "flymind_big-plus.pth")
    print("Model saved to flymind_big-plus.pth")

if input("Do you want to train the model? (y/n): ").strip().lower() == 'y':
    train()
else:
    try:
        model.load_state_dict(torch.load("flymind_big-plus.pth", map_location=device))
        model.eval()
        print("Model loaded from flymind_big-plus.pth")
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
            prob = torch.sigmoid(model(tensor)).item()
            print(f"FlyMind: {prob:.4f}")
    except (ValueError, IndexError):
        print("Enter two numbers separated by space or 'exit'")
    return False

if __name__ == "__main__":
    while True:
        if main():
            print("FlyMind: bye")
            break