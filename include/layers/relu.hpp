#pragma once
#include "layer.hpp"
#include "../activations.hpp"

class ReLU : public Layer {
public:
    Tensor forward(const Tensor& input, bool training = true) override {
        // relu = max(0, x)
        input_cache = input;
        return activations::relu(input);
    }
    
    Tensor backward(const Tensor& grad_output) override {
        // dL/dx = dL/dy * dy/dx = dL/dy * relu'(x)
        // relu'(x) = 1 si x > 0, sinon 0
        Tensor grad_input(grad_output.shape);
        
        for (size_t i = 0; i < grad_output.size(); ++i) {
            grad_input.data[i] = (input_cache.data[i] > 0) ? grad_output.data[i] : 0.0;
        }
        
        return grad_input;
    }
    
    std::string name() const override { return "ReLU"; }
};


class LeakyReLU : public Layer {
private:
    double alpha;
public:
    LeakyReLU(double alpha = 0.01) : alpha(alpha) {}
    

    Tensor forward(const Tensor& input, bool training = true) override {
        // leaky_relu = x si x > 0, alpha * x sinon
        input_cache = input;
        return activations::leaky_relu(input, alpha);
    }
    
    Tensor backward(const Tensor& grad_output) override {
        // dL/dx = dL/dy * dy/dx = dL/dy * leaky_relu'(x)
        // leaky_relu'(x) = 1 si x > 0, sinon =alpha
        Tensor grad_input(grad_output.shape);
        
        for (size_t i = 0; i < grad_output.size(); ++i) {
            double grad_mult = (input_cache.data[i] > 0) ? 1.0 : alpha;
            grad_input.data[i] = grad_output.data[i] * grad_mult;
        }
        
        return grad_input;
    }
    
    std::string name() const override { return "LeakyReLU"; }
};
