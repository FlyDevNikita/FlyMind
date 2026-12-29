import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

X = torch.tensor([
	[1.0], [2.0], [3.0], [4.0], [5.0],
	[6.0], [7.0], [8.0], [9.0], [10.0],
	[11.0], [12.0], [13.0], [14.0], [15.0],
	[16.0], [17.0], [18.0], [19.0], [20.0],
	[21.0], [22.0], [23.0], [24.0], [25.0],
	[26.0], [27.0], [28.0], [29.0], [30.0],
	[31.0], [32.0], [33.0], [34.0], [35.0],
	[36.0], [37.0], [38.0], [39.0], [40.0],
	[41.0], [42.0], [43.0], [44.0], [45.0],
	[46.0], [47.0], [48.0], [49.0], [50.0]
], device=device)

Y = torch.tensor([
	[1.0], [4.0], [9.0], [16.0], [25.0],
	[36.0], [49.0], [64.0], [81.0], [100.0],
	[121.0], [144.0], [169.0], [196.0], [225.0],
	[256.0], [289.0], [324.0], [361.0], [400.0],
	[441.0], [484.0], [529.0], [576.0], [625.0],
	[676.0], [729.0], [784.0], [841.0], [900.0],
	[961.0], [1024.0], [1089.0], [1156.0], [1225.0],
	[1296.0], [1369.0], [1444.0], [1521.0], [1600.0],
	[1681.0], [1764.0], [1849.0], [1936.0], [2025.0],
	[2116.0], [2209.0], [2304.0], [2401.0], [2500.0]
], device=device)

model = nn.Sequential(
	nn.Linear(1, 1000),
	nn.ReLU(),
	nn.Linear(1000, 1)
).to(device)

loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(epochs=20000):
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
		mse = loss_fn(pred, Y).item()
		print("MSE:", mse)

	with torch.no_grad():
		print("Test x=6:", model(torch.tensor([[6.0]], device=device)).item())
		print("Test x=10:", model(torch.tensor([[10.0]], device=device)).item())

	torch.save(model.state_dict(), "flymind_neon_max.pth")
	print("Model saved to flymind_neon_max.pth")

if input("Do you want to train the model? (y/n): ").strip().lower() == 'y':
	train()
else:
	try:
		model.load_state_dict(torch.load("flymind_neon_max.pth", map_location=device))
		model.eval()
		print("Model loaded from flymind_neon_max.pth")
	except FileNotFoundError:
		print("Model file not found. Please train the model first.")
		exit()

def main():
	cmd = input("User: ").strip()

	if cmd.lower() == "exit":
		return True

	try:
		value = float(cmd)
		tensor = torch.tensor([[value]], device=device)
		with torch.no_grad():
			print("FlyMind:", model(tensor).item())
	except ValueError:
		print("Please enter a number or 'exit'")

	return False

if __name__ == "__main__":
	while True:
		if main():
			print("FlyMind: bye")
			break