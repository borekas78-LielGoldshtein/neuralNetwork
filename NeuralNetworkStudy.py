'''
Make sure to run "pip install -r requirements.txt" to download the required modules
'''
import numpy as np
import matplotlib.pyplot as plt



#Scale down initial weights
WEIGHT_INIT_SCALE = 0.2 

def createData(points, classes):
    X = np.zeros((points * classes, 2))
    y= np.zeros(points * classes, dtype= 'uint8') #np.zeros creates a float64 array on default so we use dtype= 'uint8' to make the data type an unsigned int with one byte of memory
    for classNumber in range(classes):
        ix = range(points * classNumber, points * (classNumber + 1))
        r = np.linspace(0.0, 1, points)
        t = np.linspace(classNumber * 4, (classNumber + 1) * 4, points) + np.random.randn(points) * 0.2
        X[ix] = np.c_[r * np.sin(t * 2.5), r * np.cos(t * 2.5)]
        y[ix] = classNumber
    return X, y


#Dense Layer (a layer where every neuron is connected to every neuron in the previous layer)
class LayerDense:
    #Making a layer
    def __init__(self, nInputs, nneurons): #nInputs being the number of inputs and nNeurons being the amount of neurons in a layer
        self.weights = WEIGHT_INIT_SCALE * np.random.randn(nInputs, nneurons) #np.random.randn - makes an array of random numbers with the parameters being rows and columns.
        self.biases = np.zeros((1, nneurons)) #np.zeros - creates an array of zeros with the parameter being a shape so it needs to be in its own parentheses
        pass
    
    #Passing the output of a layer
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
        pass

#ReLU activation function (ReLu(x) = max(0, x) - this traps the function in the non-negatives)
class ActivationReLU:
    def forward(self, inputs):
        self.output = np.maximum(0, inputs)

#Softmax activation (exponentiates inputs then normalizes by their sum to create a probability distribution)
class ActivationSoftmax:
    def forward(self, inputs):
        
        #Get unnormalized probabilities
        expValues = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        
        #Normalize for each sample
        probabilities = expValues / np.sum(expValues, axis=1, keepdims=True)
        
        self.output = probabilities

#Common loss class
class Loss:
    def calculateLoss(self, output, y):
        sampleLosses = self.forward(output, y)
        dataLoss = np.mean(sampleLosses)
        return dataLoss

#Cross-entropy loss (Cross-entropy: comparison between two probability distributions)
class LossCategoricalCrossentropy(Loss):
    def forward(self, yPred, yTrue):
        samples = len(yPred)
        
        #Clip data to avoid log(0) (clipping by both sides to remove unwanted bias)
        yPredClipped = np.clip(yPred, 1e-7, 1-1e-7)
        
        #If the labels are categorical (e.g. [0, 2, 1] - each element is the index of the correct class)
        if len(yTrue.shape) == 1:
            correctConfidences = yPredClipped[range(samples), yTrue]
        
        #If the labels are one-hot encoded (e.g. [[1, 0, 0], [0, 0, 1]] - each row is a sample, with a 1 at the correct class)
        elif len(yTrue.shape) == 2:
            correctConfidences = np.sum(yPredClipped * yTrue, axis=1)
        
        negativeLogLikelihoods = -np.log(correctConfidences)
        return negativeLogLikelihoods
        
        
#Create spiral data: 100 points per class, 3 classes (X = point coordinates, y = class labels)
X, y = createData(100, 3) 

#First dense layer: 2 inputs (the x and y coordinates of each point), 3 neurons
dense1 = LayerDense(2,3)
activation1 = ActivationReLU()

#Second dense layer: 3 inputs (as we take the outputs of the first layer), 3 neurons (one per class)
dense2 = LayerDense(3, 3)
activation2 = ActivationSoftmax()

#Create loss function
lossFunction = LossCategoricalCrossentropy()

#Enters the training data into the first layer
dense1.forward(X)
activation1.forward(dense1.output)

#Enters the first layer's outputs into the second layer
dense2.forward(activation1.output)
activation2.forward(dense2.output)

print(activation2.output[:5])

#Calculate loss
loss = lossFunction.calculateLoss(activation2.output, y)

print(f"Loss: {loss}")

#Gets the max output along the first axis
predictions = np.argmax(activation2.output, axis=1)

#Convert one-hot encoded
if len(y.shape) == 2:
    y = np.argmax(y, axis=1)

#Avarage of correct predictions
accuracy = np.mean(predictions == y)

print(f"Accuracy: {accuracy}")

#Show dataset
#plt.scatter(X[:, 0], X[:, 1], c=y, cmap='brg')
#plt.show()