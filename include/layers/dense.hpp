#pragma once

#include "layer.hpp"
#include <random>
#include <cmath>

class Dense : public Layer {
private:
    size_t in_features;
    size_t out_features;
    
    Tensor weights;  // {in_features, out_features}
    Tensor bias;     // {out_features}
    
    Tensor grad_weights;
    Tensor grad_bias;
public:
    Dense(size_t in_features, size_t out_features)
        : in_features(in_features), out_features(out_features),
          weights({in_features, out_features}),
          bias({out_features}),
          grad_weights({in_features, out_features}),
          grad_bias({out_features}) {
        
         // initialisation He = gaussienne avec µ = 0 et σ = sqrt(2 / fan_in)
        double std_dev = std::sqrt(2.0 / in_features);
        weights.randomize(0.0, std_dev);
        bias.fill(0.0);
    }
    
    Tensor forward(const Tensor& input, bool training = true) override {
        // input: {batch, in_features}
        if (input.ndim() != 2 || input.shape[1] != in_features) {
            throw std::invalid_argument(
                "Dense forward: input shape incorrect. Attendu: {batch, " + 
                std::to_string(in_features) + "}, reçu: {" +
                std::to_string(input.shape[0]) + ", " + 
                std::to_string(input.shape[1]) + "}"
            );
        }
        
        input_cache = input;
        size_t batch = input.shape[0];
        
        Tensor output({batch, out_features});
        
        // Y = X @ W + b
        for (size_t b = 0; b < batch; ++b) {
            for (size_t j = 0; j < out_features; ++j) {
                double sum = bias.data[j];
                for (size_t i = 0; i < in_features; ++i) {
                    sum += input.at2d(b, i) * weights.at2d(i, j);
                }
                output.at2d(b, j) = sum;
            }
        }
        
        return output;
    }
    
    Tensor backward(const Tensor& grad_output) override {
        // grad_output: {batch, out_features}
        size_t batch = input_cache.shape[0];
        
        // grad poids: dL/dW = X^T @ dL/dY ("@" = multiplication matricielle)
        grad_weights.zero();
        for (size_t i = 0; i < in_features; ++i) {
            for (size_t j = 0; j < out_features; ++j) {
                double sum = 0.0;
                for (size_t b = 0; b < batch; ++b) {
                    sum += input_cache.at2d(b, i) * grad_output.at2d(b, j);
                }
                grad_weights.at2d(i, j) = sum;
            }
        }
        
        // grad biais : dL/db = somme sur le batch de dL/dY
        grad_bias.zero();
        for (size_t j = 0; j < out_features; ++j) {
            double sum = 0.0;
            for (size_t b = 0; b < batch; ++b) {
                sum += grad_output.at2d(b, j);
            }
            grad_bias.data[j] = sum;
        }
        
        // grad entrée: dL/dX = dL/dY @ W^T
        Tensor grad_input({batch, in_features});
        for (size_t b = 0; b < batch; ++b) {
            for (size_t i = 0; i < in_features; ++i) {
                double sum = 0.0;
                for (size_t j = 0; j < out_features; ++j) {
                    sum += grad_output.at2d(b, j) * weights.at2d(i, j);
                }
                grad_input.at2d(b, i) = sum;
            }
        }
        
        return grad_input;
    }
    
    std::vector<Tensor*> parameters() override {
        return {&weights, &bias};
    }
    
    std::vector<Tensor*> gradients() override {
        return {&grad_weights, &grad_bias};
    }
    
    std::string name() const override { 
        return "Dense(" + std::to_string(in_features) + " -> " + 
               std::to_string(out_features) + ")"; 
    }
    
     size_t get_in_features() const { return in_features; }
    size_t get_out_features() const { return out_features; }
    
    Tensor& get_weights() { return weights; }
    Tensor& get_bias() { return bias; }
    Tensor& get_grad_weights() { return grad_weights; }
    Tensor& get_grad_bias() { return grad_bias; }
    


};





