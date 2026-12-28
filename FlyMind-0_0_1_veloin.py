import random

def get_dataset():
	dataset = [
	(1.0, 2.0),
	(2.0, 4.0),
	(3.0, 6.0),
	(4.0, 8.0),
	(5.0, 10.0)
]
	return dataset

class Neuron:
	def __init__(self, weight, bias, use_relu=False):
		self.weight = weight
		self.bias = bias
		self.use_relu = use_relu

	def generate(self, ins):
		result = ins * self.weight + self.bias
		if self.use_relu:
			return max(0, result)
		return result

class Velin:
	def __init__(self):
		self.n1 = Neuron(random.uniform(-1, 1), random.uniform(-1, 1), use_relu=True)
		self.n2 = Neuron(random.uniform(-1, 1), random.uniform(-1, 1), use_relu=True)
		self.w_out1 = random.uniform(-1, 1)
		self.w_out2 = random.uniform(-1, 1)
		self.b_out = random.uniform(-1, 1)

	def forward(self, x):
		a1 = self.n1.generate(x)
		a2 = self.n2.generate(x)
		return a1 * self.w_out1 + a2 * self.w_out2 + self.b_out

	def train(self, lr, epoch):
		dataset = get_dataset()
		for i in range(epoch):
			total_error = 0
			for x, target in dataset:
				a1 = self.n1.generate(x)
				a2 = self.n2.generate(x)
				prediction = a1 * self.w_out1 + a2 * self.w_out2 + self.b_out

				error = prediction - target
				total_error += error ** 2

				old_w_out1 = self.w_out1
				old_w_out2 = self.w_out2

				self.w_out1 -= lr * 2 * error * a1
				self.w_out2 -= lr * 2 * error * a2
				self.b_out  -= lr * 2 * error

				if a1 > 0:
					self.n1.weight -= lr * 2 * error * old_w_out1 * x
					self.n1.bias   -= lr * 2 * error * old_w_out1
				if a2 > 0:
					self.n2.weight -= lr * 2 * error * old_w_out2 * x
					self.n2.bias   -= lr * 2 * error * old_w_out2

			if i % 100 == 0:
				print("Epoch:", i, "Loss:", total_error / len(dataset))

if __name__ == "__main__":
	ai = Velin()
	ai.train(0.01, 1000)

	print("Test:")
	for x in range(1, 6):
		print(x, "->", ai.forward(x))
		
	while True:
		cmd = input("user: ")
		if cmd == "help":
			print("commands: exit")
		elif cmd == "exit":
			print("FlyMind: bye")
		else:
			print(f"FlyMind: {ai.forward(float(cmd))}")