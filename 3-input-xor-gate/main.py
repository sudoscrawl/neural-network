import numpy as np


x = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=np.float64)
y = np.array([[1], [1], [1], [0], [0], [0], [1], [0]], dtype=np.float64)

x_predicted = np.array([1, 0, 0], dtype=np.float64)

x = x / np.amax(x, axis=0)
x_predicted = x_predicted / np.amax(x_predicted, axis=0)


class Network:
    def __init__(self):
        self.input_layer_size: int = 3
        self.hidden_layer_size: int = 4
        self.output_layer_size: int = 1


        self.w1 = np.random.randn(self.input_layer_size, self.hidden_layer_size)
        self.w2 = np.random.randn(self.hidden_layer_size, self.output_layer_size)

    def sigmoid(self, s):
        return 1/(1+ np.exp(-s))

    def sigmoidPrime(self, s):
        return s * (1 - s)

    def feedForward(self, x):
        self.z = np.dot(x, self.w1)

        self.z2 = self.sigmoid(self.z)

        self.z3 = np.dot(self.z2, self.w2)

        o = self.sigmoid(self.z3)

        return o

    def backPropogation(self, x, y , o):
        self.o_error = y - o

        self.o_delta = self.o_error * self.sigmoidPrime(o)

        self.z2_error = self.o_delta.dot(self.w2.T)
        self.z2_delta = self.z2_error * self.sigmoidPrime(self.z2)

        self.w1 += x.T.dot(self.z2_delta)
        self.w2 += self.z2.T.dot(self.o_delta)

    def train(self, x, y):
        o = self.feedForward(x)
        self.backPropogation(x, y, o)

    def predict(self):
        print("Predicted data based on trained weights: ")
        print("Input (scaled): \n" + str(x_predicted))
        print("Output: \n" + str(self.feedForward(x_predicted)))


network = Network()
training_epochs = 100000

for epoch in range(training_epochs):
    print("Epoch #", epoch)
    print("Input (scaled): \n" + str(x))
    print("Expected Output: \n" + str(y))
    print("Actual Output: \n" + str(network.feedForward(x)))
    network.train(x, y)


network.predict()


