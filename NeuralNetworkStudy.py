'''
Make sure to run "pip install -r requirements.txt" to download the required modules
'''

import numpy as np
inputs = [[1.7, 5.6, 7.2, 1.2],     #Made up numbers for testing
          [2.5, 6.2, 0.7, 3.4],
          [3.2, 5.7, 2.3, 4.7]]     #Shape -> (4,3)

weights = [[3.2, 5.8, 2.4, 5.6],
           [0.2, -8.3, 0.7, 1.6],
           [4.4, 9.2, 1.3, 3.7]]    #Shape -> (4,3)

biases = [3, 1, 0.5]

output = np.dot(inputs, np.array(weights).T) + biases #.T is to perform a transpose on the matrix
                                                      
'''
To do a dot function between two matrices the first index of the shape needs to match the second index of the other, transpose flips the indexes so the weights' (4,3) gets turned into (3,4)
Example of a transpose: [1, 2, 3]      [1, 4]
                        [4, 5, 6]  ==> [2, 5]
                                       [3, 6]
Changing the order of inputs and weights worked previously because inputs was a vector with a shape of (1, 4) instead of a matrix,
and so when we tried to do a dot function of the weights (4, 3) against the input (1, 4), the first index of the weights shape matched the second index of the inputs shape
'''

print(output)