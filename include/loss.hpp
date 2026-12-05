#pragma once
#include "tensor.hpp"
#include "activations.hpp"
#include <vector>
#include <cmath>
#include <stdexcept>

// Cross-entropy + softmax intégré pour la stabilité numérique
class CrossEntropyLoss {

private:
    Tensor softmax_output;
    std::vector<int> targets_cache;

public:
    // Forward : calcule la perte cross-entropy
    // predictions : {batch, num_classes} (logits)
    // targets : vecteur indices de classes réelles
    double forward(const Tensor& predictions, const std::vector<int>& targets) {
        if (predictions.ndim() != 2) {
            throw std::invalid_argument("CrossEntropyLoss: predictions doit être 2D");
        }
        
        size_t batch = predictions.shape[0];
        size_t num_classes = predictions.shape[1];
        
        if (targets.size() != batch) {
            throw std::invalid_argument("CrossEntropyLoss: taille targets != batch size");
        }
        
        // save pour le backward
        targets_cache = targets;
        
        // application softmax aux logits pour avoir les probas
        softmax_output = activations::softmax(predictions);
        
        // cross-entropy: -log(p[target_class] + epsilon)
        double loss = 0.0;
        for (size_t b = 0; b < batch; ++b) {
            int target_class = targets[b];
            if (target_class < 0 || target_class >= static_cast<int>(num_classes)) {
                throw std::invalid_argument("CrossEntropyLoss: target class hors limites");
            }
            double prob = softmax_output.at2d(b, target_class);
            loss -= std::log(prob + 1e-10);
        }
        
        // retourne moyenne sur le batch
        return loss / batch;
    }
    
    // backward: calcule le gradient par rapport aux logits
    // (pour softmax + cross-entropy, le gradient est softmax - one_hot)
    Tensor backward() {
        size_t batch = softmax_output.shape[0];
        size_t num_classes = softmax_output.shape[1];
        
        // copier sortie softmax
        Tensor grad = softmax_output.copy();
        
        // -1 aux positions des classes cibles pour avoir softmax - one_hot
        for (size_t b = 0; b < batch; ++b) {
            grad.at2d(b, targets_cache[b]) -= 1.0;
        }
        
        for (auto& val : grad.data) {
            val /= batch;
        }
        
        return grad;
    }
    
    const Tensor& get_softmax_output() const {
        return softmax_output;
    }


    std::vector<int> predict(const Tensor& logits) {
        Tensor probs = activations::softmax(logits);
        
        size_t batch = probs.shape[0];
        size_t num_classes = probs.shape[1];
        
        std::vector<int> predictions(batch);
        
        for (size_t b = 0; b < batch; ++b) {
            int best_class = 0;
            double best_prob = probs.at2d(b, 0);
            
            for (size_t c = 1; c < num_classes; ++c) {
                if (probs.at2d(b, c) > best_prob) {
                    best_prob = probs.at2d(b, c);
                    best_class = static_cast<int>(c);
                }
            }
            
            predictions[b] = best_class;
        }
        
        return predictions;
    }
    
    // calcul precision (accuracy) = nombre corrects / total
    double accuracy(const Tensor& logits, const std::vector<int>& targets) {
        std::vector<int> preds = predict(logits);
        
        int correct = 0;
        for (size_t i = 0; i < targets.size(); ++i) {
            if (preds[i] == targets[i]) {
                correct++;
            }
        }
        
        return static_cast<double>(correct) / targets.size();
    }

};

// Erreur quadratique moyenne (MSE)
class MSELoss {
private:
    Tensor predictions_cache;
    Tensor targets_cache;
public:
    // MSE = 1/N * somme((pred - target)^2)
    double forward(const Tensor& predictions, const Tensor& targets) {
        if (predictions.shape != targets.shape) {
            throw std::invalid_argument("MSELoss: shapes incompatibles");
        }
        
        predictions_cache = predictions;
        targets_cache = targets;
        
        double sum = 0.0;
        for (size_t i = 0; i < predictions.size(); ++i) {
            double diff = predictions.data[i] - targets.data[i];
            sum += diff * diff;
        }
        
        return sum / predictions.size();
    }
    
    // Gradient de la MSE: dL/dpred = 2/N * (pred - target)
    Tensor backward() {
        Tensor grad(predictions_cache.shape);
        
        double scale = 2.0 / predictions_cache.size();
        for (size_t i = 0; i < predictions_cache.size(); ++i) {
            grad.data[i] = scale * (predictions_cache.data[i] - targets_cache.data[i]);
        }
        
        return grad;
    }
    
};
