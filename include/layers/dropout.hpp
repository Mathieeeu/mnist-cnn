#pragma once
#include "layer.hpp"
#include <random>

class Dropout : public Layer {
private:
    double drop_prob;
    Tensor mask;
    std::mt19937 gen;
public:
    Dropout(double drop_prob = 0.5) : drop_prob(drop_prob), gen(std::random_device{}()) {}
    
    Tensor forward(const Tensor& input, bool training = true) override {
        if (!training || drop_prob == 0.0) {
            // si mode inférence (=prediction), pas de dropout
            return input;
        }
        
        // masque avec scaling (inverted dropout) = on divise par (1 - drop_prob) pour que l'espérance reste la meme
        mask = Tensor(input.shape);
        std::bernoulli_distribution dist(1.0 - drop_prob);
        for (size_t i = 0; i < input.size(); ++i) {
            mask.data[i] = dist(gen) ? 1.0 : 0.0;
        }
        double scale = 1.0 / (1.0 - drop_prob);
        Tensor output(input.shape);
        for (size_t i = 0; i < input.size(); ++i) {
            output.data[i] = input.data[i] * mask.data[i] * scale;
        }
        
        return output;
    }
    
    Tensor backward(const Tensor& grad_output) override {
        // le gradient passe uniquement par les neurones non masqué
        double scale = 1.0 / (1.0 - drop_prob);
        
        Tensor grad_input(grad_output.shape);
        for (size_t i = 0; i < grad_output.size(); ++i) {
            grad_input.data[i] = grad_output.data[i] * mask.data[i] * scale;
        }
        
        return grad_input;
    }
    
    std::string name() const override { 
        return "Dropout(" + std::to_string(drop_prob) + ")"; 
    }
    
    void set_seed(unsigned seed) {
        gen.seed(seed);
    }
    

};
