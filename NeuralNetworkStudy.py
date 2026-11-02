inputs = [1.7, 5.6, 7.2, 1.2] #Made up numbers for testing


weights = [[3.2, 5.8, 2.4, 5.6],
           [0.2, -8.3, 0.7, 1.6],
           [4.4, 9.2, 1.3, 3.7]]

biases = [3, 1, 0.5]

layer_outputs = [] #Output of current layer
for neuron_weights, neuron_bias in zip(weights, biases): #note to self: zip combines two lists element-wise zip([1, 3, 5], [2, 4, 6]) = [1,2], [3,4], [5,6]
    neuron_output = 0 #Output of give neuron
    for neuron_input, weight in zip(inputs, neuron_weights):
        neuron_output += neuron_input * weight
    neuron_output += neuron_bias
    layer_outputs.append(neuron_output)
    
print(layer_outputs)