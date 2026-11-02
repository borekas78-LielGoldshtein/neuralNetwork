inputs = [1.7, 5.6, 7.2, 1.2] #Made up numbers for testing

weights1 = [3.2, 5.8, 2.4, 5.6]
weights2 = [0.2, -8.3, 0.7, 1.6]
weights3 = [4.4, 9.2, 1.3, 3.7]

bias1 = 3
bias2 = 1
bias3 = 0.5

output = [((inputs[0] * weights1[0]) + (inputs[1] * weights1[1]) + (inputs[2] * weights1[2]) + (inputs[3] * weights1[3]) + bias1),
          ((inputs[0] * weights2[0]) + (inputs[1] * weights2[1]) + (inputs[2] * weights2[2]) + (inputs[3] * weights2[3]) + bias2),
          ((inputs[0] * weights3[0]) + (inputs[1] * weights3[1]) + (inputs[2] * weights3[2]) + (inputs[3] * weights3[3]) + bias3)] #Each neuron containing the sum of the multiplication of the inputs with their respective weights and the bias
print(output)