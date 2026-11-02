'''
Make sure to run "pip install -r requirements.txt" to download the required modules
'''

import numpy as np
inputs = [1.7, 5.6, 7.2, 1.2] #Made up numbers for testing

weights = [[3.2, 5.8, 2.4, 5.6],
           [0.2, -8.3, 0.7, 1.6],
           [4.4, 9.2, 1.3, 3.7]]

biases = [3, 1, 0.5]

output = np.dot(weights, inputs) + biases #Weights comes first so it will do the dot product on each array in the matrix (doesn't work else)
print(output)