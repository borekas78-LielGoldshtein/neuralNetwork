#include <algorithm>   //std::min
#include <charconv>    //std::to_chars
#include <cmath>       //std::sin, std::cos
#include <iomanip>     //std::setprecision
#include <iostream>
#include <string>
#include <tuple>
#include "NumCpp.hpp"  // IWYU pragma: keep

//Scale down initial weights
const double WEIGHT_INIT_SCALE = 0.2;


//===========================================================================
//  WHY THE OUTPUT LOOKED DIFFERENT FROM PYTHON, AND WHY TWO HELPERS EXIST
//===========================================================================
//
//Python and C++ both use the same 64-bit doubles.
//What differed was how each language turns a double into TEXT.
//Each language has its own default rules, and they don't match:
//
//1) Printing a single float (Loss and Accuracy lines)
//
//   Python: print(f"Loss: {loss}") prints a float using the same rule as
//           repr(): the SHORTEST decimal string that still converts back to exactly the same double.
//           
//
//           Why a rule is needed?
//              a double is stored in binary, and most
//              decimal numbers can't be stored exactly. The double closest to
//              0.28 is really 0.28000000000000002664..., so Python has to decide how many digits to show.
//              
//
//           How it decides?
//              it tries fewer and fewer digits and keeps the
//              shortest string that when read back lands on the very same double.
//              Nothing is lost, the short string identifies the same value.
//           
//
//             0.28 -> "0.28" is enough. Reading "0.28" back gives the same
//             double, so Python stops at 2 digits.
//             loss -> doubles near 1.09 are only ~0.0000000000000002 apart, so
//                     a shorter string like "1.09880880329552" would land on a
//                     different neighbouring double. Python needs all 17
//                     significant digits: 1.0988088032955239.
//                          (Same reason 0.1 + 0.2 prints as 0.30000000000000004: the sum is
//                          a different double from the one "0.3" maps to.)
//
//   C++: std::cout << loss does not try to round-trip. It always rounds to
//        6 significant digits (1.09861 and 0.996667). It is the same value
//        displayed with less precision, which is why the output looked
//        different.
//
//   Fix: pyFloat() below. std::to_chars(double) does exactly what
//        Python's repr does: shortest round-trip text. The only small
//        gap is that to_chars prints 1.0 as "1" while Python prints
//        "1.0", so pyFloat adds the ".0" back.
//
//2) Printing an array (the first 5 rows of the softmax output)
//
//   Python: print(array) goes through NumPy's own pretty-printer, which
//           - rounds every element to 8 digits after the decimal point
//             (np.get_printoptions()['precision'] defaults to 8),
//           - separates elements with a SPACE, not a comma,
//           - wraps the whole thing in [[ ... ]] with each row on its own
//             line, indented by one space so the columns line up.
//
//   C++: NumCpp's operator<< prints with a comma after every element
//        (even the last one, giving the odd "[0.333333, ]") and uses the
//        6 significant digit default from above.
//
//   Fix: printLikeNumpy() below. It prints the rows by hand using
//        std::fixed + setprecision(8) (= exactly 8 digits after the
//        point), a single space between elements, and the same bracket
//        layout as NumPy.
// ============================================================================


//Converts a double to text the way Python's print().
std::string pyFloat(double v)
{
    //Big enough for any double in shortest form (max ~24 chars)
    char buf[64];

    //to_chars writes the shortest text that round-trips to the same double.
    //It returns a result whose .ptr points just past the last character written,
    //so [buf, res.ptr) is our string.
    auto res = std::to_chars(buf, buf + sizeof(buf), v);
    std::string s(buf, res.ptr);

    //Python always shows a decimal point for floats (1.0, not 1).
    if (s.find_first_of(".eEni") == std::string::npos)
    {
        s += ".0";
    }
    return s;
}

//Prints the first `rows` rows of a matrix the way NumPy prints an array:
//  [[0.33333333 0.33333333 0.33333333]
//   [0.33338635 0.33331507 0.33329858]
//   ...
//   [0.33372179 0.33241253 0.33386568]]
void printLikeNumpy(const nc::NdArray<double>& m, nc::uint32 rows)
{
    //This is the C++ equivalent of Python's slicing array[:5]
    rows = std::min(rows, m.numRows());

    //std::fixed + setprecision(8) means "exactly 8 digits after the decimal point".
    std::cout << std::fixed << std::setprecision(8);

    for (nc::uint32 i = 0; i < rows; ++i)
    {
        //The first row opens the outer bracket too ("[[").
        std::cout << (i == 0 ? "[[" : " [");

        for (nc::uint32 j = 0; j < m.numCols(); ++j)
        {
            //A space between elements.
            if (j > 0) std::cout << ' ';
            std::cout << m(i, j);
        }

        //The last row closes both brackets ("]]")
        std::cout << (i == rows - 1 ? "]]" : "]") << '\n';
    }

    std::cout << std::defaultfloat;
}


//Create spiral data: `points` points per class, `classes` classes
//(X = point coordinates, y = class labels)
std::tuple<nc::NdArray<double>, nc::NdArray<nc::uint8>> createData(int points, int classes)
{
    const auto n = static_cast<nc::uint32>(points);

    //`X` has one row per point and 2 columns (x and y coordinate).
    nc::NdArray<double> X = nc::zeros<double>(n * classes, 2);

    //`y` has one label per point.
    nc::NdArray<nc::uint8> y = nc::zeros<nc::uint8>(1, n * classes);

    for (int classNumber = 0; classNumber < classes; classNumber++)
    {
        //Angle of each point along this class's spiral arm, plus a little
        //random noise (randN = standard normal, like np.random.randn).
        //Python: t = np.linspace(c*4, (c+1)*4, points) + np.random.randn(points) * 0.2
        nc::NdArray<double> t = nc::linspace<double>(classNumber * 4.0, (classNumber + 1) * 4.0, n) + nc::random::randN<double>(nc::Shape(1, n)) * 0.2;

        for (int i = 0; i < points; i++)
        {
            //Row of this point in X (the Python version's `ix` range)
            const nc::uint32 row = classNumber * n + i;

            //Radius grows from 0 to 1 along the arm, same as
            //np.linspace(0.0, 1, points). It is computed directly here
            //instead of building another array.
            const double r = (points > 1) ? static_cast<double>(i) / (points - 1) : 0.0;

            X(row, 0) = r * std::sin(t[i] * 2.5);
            X(row, 1) = r * std::cos(t[i] * 2.5);

            //Python: y[ix] = classNumber
            y[row] = static_cast<nc::uint8>(classNumber);
        }
    }
    return {X, y};
}


//Dense Layer
class DenseLayer
{
    private:
        nc::NdArray<double> _weights;
        nc::NdArray<double> _biases;

    public:
        nc::NdArray<double> output;

        //`nInputs` number of inputs, `nNeurons` number of neurons in this layer
        DenseLayer(int nInputs, int nNeurons)
        {
            //Random weights with shape (nInputs, nNeurons), scaled down.
            _weights = WEIGHT_INIT_SCALE * nc::random::randN<double>(
                nc::Shape(static_cast<nc::uint32>(nInputs), static_cast<nc::uint32>(nNeurons)));

            //One bias per neuron, all starting at 0. Shape (1, nNeurons).
            _biases = nc::zeros<double>(1, static_cast<nc::uint32>(nNeurons));
        }

        //Passing the output of a layer: output = inputs * weights + biases
        void forward(const nc::NdArray<double>& inputs)
        {
            output = nc::dot<double>(inputs, _weights) + _biases;
        }
};

//ReLU activation function (ReLU(x) = max(0, x) - this traps the function in the non-negatives)
class ActivationReLU
{
    public:
        nc::NdArray<double> output;

        void forward(const nc::NdArray<double>& inputs)
        {
            output = nc::maximum<double>(0.0, inputs);
        }
};

//Softmax activation (exponentiates inputs then normalizes by their sum to create a probability distribution)
class ActivationSoftmax
{
    public:
        nc::NdArray<double> output;

        void forward(const nc::NdArray<double>& inputs)
        {
            //Largest value in each row, reshaped into a column (n, 1) so it can be subtracted from every element of its row.
            //Subtracting the max keeps exp() from overflowing and doesn't change the final probabilities.
            nc::NdArray<double> rowMax = nc::max(inputs, nc::Axis::COL).reshape(inputs.numRows(), 1);

            //Get unnormalized probabilities
            nc::NdArray<double> expValues = nc::exp(inputs - rowMax);

            //Sum of each row, again as a column (n, 1)
            nc::NdArray<double> rowSum = nc::sum(expValues, nc::Axis::COL).reshape(expValues.numRows(), 1);

            //Normalize for each sample so every row sums to 1
            output = expValues / rowSum;
        }
};

//Common loss class
class Loss
{
    public:
        virtual ~Loss() = default;

        //Each concrete loss implements this: one loss value per sample.
        //"= 0" makes it pure virtual, so Loss itself can't be instantiated.
        virtual nc::NdArray<double> forward(const nc::NdArray<double>& yPred, const nc::NdArray<nc::uint8>& yTrue) const = 0;

        //Average of the per-sample losses (Python: np.mean(sampleLosses))
        double calculateLoss(const nc::NdArray<double>& output, const nc::NdArray<nc::uint8>& y) const
        {
            nc::NdArray<double> sampleLosses = forward(output, y);
            return nc::mean(sampleLosses).item();
        }
};

//Cross-entropy loss (Cross-entropy: comparison between two probability distributions)
class LossCategoricalCrossentropy : public Loss
{
    public:
        nc::NdArray<double> forward(const nc::NdArray<double>& yPred, const nc::NdArray<nc::uint8>& yTrue) const override
        {
            const nc::uint32 samples = yPred.numRows();

            //Clip data to avoid log(0) (clipping by both sides to remove unwanted bias)
            nc::NdArray<double> yPredClipped = nc::clip(yPred, 1e-7, 1.0 - 1e-7);
            nc::NdArray<double> correctConfidences;

            //If the labels are categorical (e.g. [0, 2, 1] - each element is the index of the correct class).
            //Python checks len(yTrue.shape) == 1; NumCpp arrays are always 2D,
            //so a "1D" label array is one with a single row or a single column.
            if (yTrue.size() == samples && (yTrue.numRows() == 1 || yTrue.numCols() == 1))
            {
                nc::NdArray<double> confVec(1, samples);
                for (nc::uint32 i = 0; i < samples; ++i)
                {
                    //Pick the predicted probability of the correct class for sample i.
                    //Python: yPredClipped[range(samples), yTrue]
                    const nc::uint32 labelIdx = static_cast<nc::uint32>(yTrue[i]);
                    confVec[i] = yPredClipped(i, labelIdx);
                }
                correctConfidences = confVec;
            }

            //If the labels are one-hot encoded (e.g. [[1, 0, 0], [0, 0, 1]] - each row is a sample, with a 1 at the correct class)
            else if (yTrue.numRows() == samples && yTrue.numCols() == yPred.numCols())
            {
                //Multiplying by the one-hot matrix zeroes every probability except
                //the correct one, and the row sum then picks it out.
                //Python: np.sum(yPredClipped * yTrue, axis=1)
                nc::NdArray<double> yTrueDouble = yTrue.astype<double>();
                correctConfidences = nc::sum(yPredClipped * yTrueDouble, nc::Axis::COL);
            }

            //Negative log likelihood of the correct class
            return -nc::log(correctConfidences);
        }
};


int main()
{
    //Create spiral data: 100 points per class, 3 classes (X = point coordinates, y = class labels)
    auto [X, y] = createData(100, 3);

    //First dense layer: 2 inputs (the x and y coordinates of each point), 3 neurons
    DenseLayer dense1(2, 3);
    ActivationReLU activation1;

    //Second dense layer: 3 inputs (as we take the outputs of the first layer), 3 neurons (one per class)
    DenseLayer dense2(3, 3);
    ActivationSoftmax activation2;

    //Create loss function
    LossCategoricalCrossentropy lossFunction;

    //Enters the training data into the first layer
    dense1.forward(X);
    activation1.forward(dense1.output);

    //Enters the first layer's outputs into the second layer
    dense2.forward(activation1.output);
    activation2.forward(dense2.output);

    //Python: print(activation2.output[:5])
    //The first row is exactly 0.33333333 x3 because the first spiral point
    //is (0, 0), so every neuron's output there is just its bias (0).
    printLikeNumpy(activation2.output, 5);

    //Calculate loss
    double loss = lossFunction.calculateLoss(activation2.output, y);

    std::cout << "Loss: " << pyFloat(loss) << std::endl;

    //Gets the index of the max output in each row (the predicted class)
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