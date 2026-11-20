#include <iostream>
#include <vector>
#include <cstdint>
#include <cmath>
#include <random>
#include <utility>

const double WEIGHT_INIT_SCALE = 2;

std::pair<std::vector<std::vector<double>>, std::vector<std::uint8_t>> createData(int points, int classes)
{
    std::vector<std::vector<double>> X(points * classes, std::vector<double>(2, 0.0));
    std::vector<std::uint8_t> y(points * classes, 0);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> randn(0.0, 1.0);

    for (int classNumber = 0; classNumber < classes; classNumber++)
    {
        int start = points * classNumber;
        double tStart = classNumber * 4.0;
        double tEnd = (classNumber + 1) * 4.0;

        for (int j = 0; j < points; j++)
        {
            double fraction = (points > 1) ? static_cast<double>(j) / (points - 1) : 0.0;
            double r = fraction; 
            double t = tStart + fraction * (tEnd - tStart) + randn(gen) * 0.2;

            int idx = start + j;
            X[idx][0] = r * std::sin(t * 2.5);
            X[idx][1] = r * std::cos(t * 2.5);
            y[idx] = static_cast<std::uint8_t>(classNumber);
        }
    }

    return { X, y };
}

class LayerDense
{
public:
    int nInputs;
    int nNeurons;
    std::vector<std::vector<double>> weights;
    std::vector<double> biases;
    std::vector<std::vector<double>> output;

    LayerDense(int n_inputs, int n_neurons, double weightInitScale = 0.10)
        : nInputs(n_inputs),
        nNeurons(n_neurons),
        weights(n_inputs, std::vector<double>(n_neurons, 0.0)),
        biases(n_neurons, 0.0)
    {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> randn(0.0, 1.0);

        for (int i = 0; i < nInputs; i++)
        {
            for (int n = 0; n < nNeurons; n++)
            {
                weights[i][n] = weightInitScale * randn(gen);
            }
        }
    }

    void forward(const std::vector<std::vector<double>>& inputs)
    {
        int batchSize = static_cast<int>(inputs.size());
        output.assign(batchSize, std::vector<double>(nNeurons, 0.0));

        for (int b = 0; b < batchSize; b++)
        {
            for (int n = 0; n < nNeurons; n++)
            {
                double sum = biases[n];
                for (int i = 0; i < nInputs; i++)
                {
                    sum += inputs[b][i] * weights[i][n];
                }
                output[b][n] = sum;
            }
        }
    }
};

int main()
{
    return 0;
}