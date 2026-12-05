#pragma once

#include "tensor.hpp"
#include <cmath>
#include <algorithm>

namespace activations {

// relu: f(x) = max(0, x)
inline Tensor relu(const Tensor& x) {
    Tensor result(x.shape);
    for (size_t i = 0; i < x.size(); ++i) {
        result.data[i] = std::max(0.0, x.data[i]);
    }
    return result;
}

// relu': f'(x) = 1 si x > 0, sinon 0
inline Tensor relu_derivative(const Tensor& x) {
    Tensor result(x.shape);
    for (size_t i = 0; i < x.size(); ++i) {
        result.data[i] = (x.data[i] > 0) ? 1.0 : 0.0;
    }
    return result;
}

// sigmoide: f(x) = 1 / (1 + exp(-x))
inline Tensor sigmoid(const Tensor& x) {
    Tensor result(x.shape);
    for (size_t i = 0; i < x.size(); ++i) {
        // Stabilité numérique
        if (x.data[i] >= 0) {
            result.data[i] = 1.0 / (1.0 + std::exp(-x.data[i]));
        } else {
            double exp_x = std::exp(x.data[i]);
            result.data[i] = exp_x / (1.0 + exp_x);
        }
    }
    return result;
}

// sigmoide': f'(x) = s * (1 - s) où s = sigmoid(x)
inline Tensor sigmoid_derivative(const Tensor& sigmoid_output) {
    Tensor result(sigmoid_output.shape);
    for (size_t i = 0; i < sigmoid_output.size(); ++i) {
        double s = sigmoid_output.data[i];
        result.data[i] = s * (1.0 - s);
    }
    return result;
}

// tanh: f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x)) = tanh(x)
inline Tensor tanh_activation(const Tensor& x) {
    Tensor result(x.shape);
    for (size_t i = 0; i < x.size(); ++i) {
        result.data[i] = std::tanh(x.data[i]);
    }
    return result;
}

// tanh': f'(x) = 1 - tanh^2(x)
inline Tensor tanh_derivative(const Tensor& tanh_output) {
    Tensor result(tanh_output.shape);
    for (size_t i = 0; i < tanh_output.size(); ++i) {
        double t = tanh_output.data[i];
        result.data[i] = 1.0 - t * t;
    }
    return result;
}

// Softmax: f(x_i) = exp(x_i) / sum(exp(x_j))
// (input: {batch, num_classes})
inline Tensor softmax(const Tensor& x) {
    if (x.ndim() != 2) {
        throw std::invalid_argument("Softmax attend un tenseur à deux dimensions (batch, classes)");
    }
    
    size_t batch = x.shape[0];
    size_t num_classes = x.shape[1];
    Tensor result(x.shape);
    
    for (size_t b = 0; b < batch; ++b) {
        double max_val = x.at2d(b, 0);
        for (size_t c = 1; c < num_classes; ++c) {
            max_val = std::max(max_val, x.at2d(b, c));
        }
        
        double sum_exp = 0.0;
        for (size_t c = 0; c < num_classes; ++c) {
            result.at2d(b, c) = std::exp(x.at2d(b, c) - max_val);
            sum_exp += result.at2d(b, c);
        }
        
        // normalisation
        for (size_t c = 0; c < num_classes; ++c) {
            result.at2d(b, c) /= sum_exp;
        }
    }
    
    return result;
}

// Leaky ReLU: f(x) = x si x > 0, alpha * x sinon
inline Tensor leaky_relu(const Tensor& x, double alpha = 0.01) {
    Tensor result(x.shape);
    for (size_t i = 0; i < x.size(); ++i) {
        result.data[i] = (x.data[i] > 0) ? x.data[i] : alpha * x.data[i];
    }
    return result;
}

// (Leaky relu)': f'(x) = 1 si x > 0, alpha sinon
inline Tensor leaky_relu_derivative(const Tensor& x, double alpha = 0.01) {
    Tensor result(x.shape);
    for (size_t i = 0; i < x.size(); ++i) {
        result.data[i] = (x.data[i] > 0) ? 1.0 : alpha;
    }
    return result;
}


} // namespace activations
