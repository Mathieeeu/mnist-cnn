#pragma once
#include "../tensor.hpp"
#include <vector>
#include <string>

// classe abstraite pour toutes les autres couches
class Layer {
protected:
    // cache pour sauvegarder l'entrée  (pour  backward)
    Tensor input_cache;

    
public:
    virtual ~Layer() = default;
    
    // forward pass: calcule la sortie à partir de l'entrée
    virtual Tensor forward(const Tensor& input, bool training = true) = 0;
    
    // Backward pass: calcule le gradient par rapport à l'entrée et maj les gradients des params internes
    virtual Tensor backward(const Tensor& grad_output) = 0;
    
    // obtenir params apprenables (poids, biais)
    virtual std::vector<Tensor*> parameters() { return {}; }
    
    // obtenir gradients des params
    virtual std::vector<Tensor*> gradients() { return {}; }
    
    virtual std::string name() const = 0;
    virtual size_t num_parameters() const {
        size_t total = 0;
        for (auto* p : const_cast<Layer*>(this)->parameters()) {
            total += p->size();
        }
        return total;
    }



};
