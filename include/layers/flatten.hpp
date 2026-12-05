#pragma once
#include "layer.hpp"

class Flatten : public Layer {
private:
    std::vector<size_t> original_shape;
public:
    Tensor forward(const Tensor& input, bool training = true) override {
        original_shape = input.shape;
        
        // préserver la 1re dimension (batch)
        size_t batch = input.shape[0];
        size_t flat_size = input.size() / batch;
        
        // Reshape en {batch, flat_size}
        return input.reshape({batch, flat_size});
    }
    
    Tensor backward(const Tensor& grad_output) override {
        // juste reshape le gradient vers la forme originale
        return grad_output.reshape(original_shape);
    }
    
    std::string name() const override { return "Flatten"; }
};
