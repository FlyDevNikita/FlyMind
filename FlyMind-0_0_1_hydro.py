from gradwave import NeuralNetwork

class Hydro:
	def __init__(self):
		self.net = NeuralNetwork(
			hidden_layer_sizes=[10],
			input_size=1,
			output_size=1,
			hidden_activation='relu',
			output_activation='linear'
		)

	def train(self, data, epochs=1000, lr=0.01):
		self.net.train(
			[([x], [y]) for x, y in data],
			epochs=epochs,
			optimizer='adam',
			initial_learning_rate=lr,
			batch_size=1,
			print_rate=9999
		)

	def forward(self, x):
		return self.net.forward([float(x)])[0]

data = [
	(1.0, 2.0),
	(2.0, 4.0),
	(3.0, 6.0),
	(4.0, 8.0),
	(5.0, 10.0)
]

ai = Hydro()
ai.train(data, epochs=10000, lr=0.005)

print("its a tests:")
errors = []
for x, target in data:
	pred = ai.forward(x)
	errors.append((pred - target) ** 2)
mse = sum(errors) / len(errors)
print("MSE:", mse)

print("FlyMind 0.0.1 Hydro is ready for you.")
print("Enter number or 'exit'.")

while True:
	cmd = input("You: ")
	if cmd.lower() == "exit":
		print("FlyMind: Hydro stoping.")
		break
	try:
		x = float(cmd)
		print(f"FlyMind: {ai.forward(x):.4f}")
	except ValueError:
		print("FlyMind: Enter number or 'exit'.")