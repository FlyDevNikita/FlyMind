
class Neuron:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

        self.dataset = [
            (1, 2),
            (2, 4),
            (3, 6),
            (4, 8),
            (5, 10)
        ]

    def generate(self, ins):
        return ins * self.weight + self.bias

    def train(self, lr, epoch):
        for i in range(epoch):
            total_error = 0

            for x, target in self.dataset:
                prediction = self.generate(x)
                error = prediction - target

                total_error += error ** 2

                self.weight -= lr * 2 * error * x
                self.bias -= lr * 2 * error
#
            if i % 100 == 0:
                print("Epoch:", i, "Loss:", total_error / len(self.dataset))


if __name__ == "__main__":
    w = float(input("Enter weight: "))
    b = float(input("Enter bias: "))

    ai = Neuron(w, b)
    ai.train(0.001, 1000)

    print("Final weight:", ai.weight)
    print("Final bias:", ai.bias)
    print("FlyMind is ready!")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("FlyMind stopped.")
            break

        try:
            answer = ai.generate(float(user_input))
            print("FlyMind:", answer)
        except ValueError:
            print("Enter a number or type exit.")
