#include <charconv>
#include <iomanip>
#include <iostream>
#include <string>
#include <tuple>
#include "NumCpp.hpp"

const double WEIGHT_INIT_SCALE = 0.2;

std::tuple<nc::NdArray<double>, nc::NdArray<nc::uint8>> createData(int points, int classes)
{
    nc::NdArray<double> X = nc::zeros<double>(points * classes, 2);
    nc::NdArray<nc::uint8> y = nc::zeros<nc::uint8>(points * classes);
    for (int classNumber = 0; classNumber < classes; classNumber++)
    {
        nc::NdArray<int> ix = nc::arange<int>(points * classNumber, points * (classNumber + 1));
        nc::NdArray<double> r = nc::linspace<double>(0.0, 1.0, points);
        nc::NdArray<double> t = nc::linspace<double>(classNumber * 4.0, (classNumber + 1) * 4.0, points) + nc::random::randN<double>(nc::Shape(1, points)) * 0.2;
        nc::NdArray<double> col1 = (r * nc::sin(t * 2.5)).transpose();
        nc::NdArray<double> col2 = (r * nc::cos(t * 2.5)).transpose();
        X(ix, nc::Slice()) = nc::hstack({col1, col2});
        y.put(ix, static_cast<nc::uint8>(classNumber));
    }
    return {X, y};
}

class DenseLayer
{
    private:
        nc::NdArray<double> _weights;
        nc::NdArray<double> _biases;

    public:
        nc::NdArray<double> output;

        DenseLayer(int nInputs, int nNeurons)
        {
            _weights = WEIGHT_INIT_SCALE * nc::random::randN<double>(nc::Shape(static_cast<nc::uint32>(nInputs), static_cast<nc::uint32>(nNeurons)));
            _biases = nc::zeros<double>(1, static_cast<nc::uint32>(nNeurons));
        }

        void forward(const nc::NdArray<double>& inputs)
        {
            output = nc::dot<double>(inputs, _weights) + _biases;
        }
};

class ActivationReLU
{
    public:
        nc::NdArray<double> output;

        void forward(const nc::NdArray<double>& inputs)
        {
            output = nc::maximum<double>(0.0, inputs);
        }
};

class ActivationSoftmax
{
    public:
        nc::NdArray<double> output;

        void forward(const nc::NdArray<double>& inputs)
        {
            nc::NdArray<double> rowMax = nc::max(inputs, nc::Axis::COL).reshape(inputs.numRows(), 1);
            nc::NdArray<double> expValues = nc::exp(inputs - rowMax);
            nc::NdArray<double> rowSum = nc::sum(expValues, nc::Axis::COL).reshape(expValues.numRows(), 1);
            output = expValues / rowSum;
        }
};

class Loss
{
    public:
        virtual ~Loss() = default;
        virtual nc::NdArray<double> forward(const nc::NdArray<double>& yPred, const nc::NdArray<nc::uint8>& yTrue) const = 0;

        double calculateLoss(const nc::NdArray<double>& output, const nc::NdArray<nc::uint8>& y) const
        {
            nc::NdArray<double> sampleLosses = forward(output, y);
            return nc::mean(sampleLosses).item();
        }
};

class LossCategoricalCrossentropy : public Loss
{
    public:
        nc::NdArray<double> forward(const nc::NdArray<double>& yPred, const nc::NdArray<nc::uint8>& yTrue) const override
        {
            const nc::uint32 samples = yPred.numRows();
            nc::NdArray<double> yPredClipped = nc::clip(yPred, 1e-7, 1.0 - 1e-7);
            nc::NdArray<double> correctConfidences;

            if (yTrue.size() == samples && (yTrue.numRows() == 1 || yTrue.numCols() == 1))
            {
                nc::NdArray<double> confVec(1, samples);
                for (nc::uint32 i = 0; i < samples; ++i)
                {
                    const nc::uint32 labelIdx = static_cast<nc::uint32>(yTrue[i]);
                    confVec[i] = yPredClipped(i, labelIdx);
                }
                correctConfidences = confVec;
            }
            else if (yTrue.numRows() == samples && yTrue.numCols() == yPred.numCols())
            {
                nc::NdArray<double> yTrueDouble = yTrue.astype<double>();
                correctConfidences = nc::sum(yPredClipped * yTrueDouble, nc::Axis::COL);
            }
            else
            {
                nc::NdArray<double> confVec(1, samples);
                const nc::uint32 maxCols = yTrue.numCols();
                for (nc::uint32 i = 0; i < samples; ++i)
                {
                    const nc::uint32 rowIdx = (yTrue.numRows() > 1) ? i : 0;
                    const nc::uint32 colIdx = (maxCols > 1) ? (i % maxCols) : 0;
                    const nc::uint32 labelIdx = static_cast<nc::uint32>(yTrue(rowIdx, colIdx)) % yPredClipped.numCols();
                    confVec[i] = yPredClipped(i, labelIdx);
                }
                correctConfidences = confVec;
            }

            return -nc::log(correctConfidences);
        }
};

std::string pyFloat(double v)
{
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    return std::string(buf, res.ptr);
}

void printLikeNumpy(const nc::NdArray<double>& m, nc::uint32 rows)
{
    rows = std::min(rows, m.numRows());
    std::cout << std::fixed << std::setprecision(8);
    for (nc::uint32 i = 0; i < rows; ++i)
    {
        std::cout << (i == 0 ? "[[" : " [");
        for (nc::uint32 j = 0; j < m.numCols(); ++j)
        {
            if (j > 0) std::cout << ' ';
            std::cout << m(i, j);
        }
        std::cout << (i == rows - 1 ? "]]" : "]") << '\n';
    }
    std::cout << std::defaultfloat;
}

int main()
{
    auto [X, y] = createData(100, 3);

    DenseLayer dense1(2, 3);
    ActivationReLU activation1;

    DenseLayer dense2(3, 3);
    ActivationSoftmax activation2;

    LossCategoricalCrossentropy lossFunction;

    dense1.forward(X);
    activation1.forward(dense1.output);

    dense2.forward(activation1.output);
    activation2.forward(dense2.output);

    printLikeNumpy(activation2.output, 5);

    double loss = lossFunction.calculateLoss(activation2.output, y);
    std::cout << "Loss: " << pyFloat(loss) << std::endl;

    nc::NdArray<nc::uint32> predictions = nc::argmax(activation2.output, nc::Axis::COL);

    nc::uint32 correct = 0;
    for (nc::uint32 i = 0; i < predictions.size(); ++i)
    {
        if (predictions[i] == static_cast<nc::uint32>(y[i])) ++correct;
    }
    double accuracy = static_cast<double>(correct) / predictions.size();

    std::cout << "Accuracy: " << pyFloat(accuracy) << std::endl;

    return 0;
}