'''
Make sure to run "pip install -r requirements.txt" to download the required modules
'''
import numpy as np
import math

WEIGHT_INIT_SCALE = 0.2 #Keep weights between 1 and -1

def createData(points, classes):
    X = np.zeros((points * classes, 2))
    y= np.zeros(points * classes, dtype= 'uint8') #dtype= 'uint8' makes the data type an unsigned int with one byte of memory
    for classNumber in range(classes):
        ix = range(points * classNumber, points * (classNumber + 1))
        r = np.linspace(0.0, 1, points)
        t = np.linspace(classNumber * 4, (classNumber + 1) * 4, points) + np.random.randn(points) * 0.2
        X[ix] = np.c_[r * np.sin(t * 2.5), r * np.cos(t * 2.5)]
        y[ix] = classNumber
    return X, y



class LayerDense:
    def __init__(self, n_inputs, n_neurons): #n_inputs being the number of inputs and n_neurons being the amount of neurons in a layer
        self.weights = WEIGHT_INIT_SCALE * np.random.randn(n_inputs, n_neurons) #np.random.randn - makes an array of random numbers with the parameters being rows and columns.
        self.biases = np.zeros((1, n_neurons)) #np.zeros - creates an array of zeros with the parameter being a shape so it needs to be in its own parentheses
        pass
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
        pass

class ActivationReLU:
    def forward(self, inputs):
        self.output = np.maximum(0, inputs)

class ActivationSoftmax:
    def forward(self, inputs):
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities


X, y = createData(100, 3) #100 points spread in a spiral divided into 3 sections, all plotted on a graph

dense1 = LayerDense(2,3) #2 because our created data has two parameters (horizontal and vertical positions on a graph)
activation1 = ActivationReLU()

dense2 = LayerDense(3, 3)
activation2 = ActivationSoftmax()

dense1.forward(X)
activation1.forward(dense1.output)

dense2.forward(activation1.output)
activation2.forward(dense2.output)

print(activation2.output[:5])
