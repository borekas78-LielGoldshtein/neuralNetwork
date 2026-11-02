'''
Make sure to run "pip install -r requirements.txt" to download the required modules
'''
import numpy as np

WEIGHT_INIT_SCALE = 0.2 #Keep weights between 1 and -1

X = [[-1.7, 2.6, 1.2, -0.2],     #Made up numbers for testing
    [2.5, 3.2, -0.7, 0.4],
    [3.2, -1.7, 2.3, 0.7]]

class Layer_Dense:
    def __init__(self, n_inputs, n_neurons): #n_inputs being the number of inputs and n_neurons being the amount of neurons in a layer
        self.weights = WEIGHT_INIT_SCALE * np.random.randn(n_inputs, n_neurons) #np.random.randn - makes an array of random numbers with the parameters being rows and columns.
        self.biases = np.zeros((1, n_neurons)) #np.zeros - creates an array of zeros with the parameter being a shape so it needs to be in it's own parentheses
        pass
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
        pass
    
layer1 = Layer_Dense(4,5) #4 being the number of inputs (as seen in X), 5 being the number of neurons (can be any number)
layer2 = Layer_Dense(5,2) #The input in a layer must match the number of neurons in the previous layer, in the last layer the number of neurons will act as the output

layer1.forward(X)
#print(layer1.output) #The size of the batch determines the size of the output
layer2.forward(layer1.output)
print(layer2.output)