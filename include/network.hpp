#pragma once
#include "tensor.hpp"
#include "layers/layer.hpp"
#include "layers/conv2d.hpp"
#include "layers/pooling.hpp"
#include "layers/flatten.hpp"
#include "layers/dense.hpp"
#include "layers/relu.hpp"
#include "layers/dropout.hpp"
#include "loss.hpp"
#include "optimizer.hpp"
#include <vector>
#include <memory>
#include <iostream>
#include <fstream>
#include <iomanip>

class Network {
private:

    std::vector<std::unique_ptr<Layer>> layers;


public:
    void add(std::unique_ptr<Layer> layer) {
        layers.push_back(std::move(layer));
    }
    
    Tensor forward(const Tensor& input, bool training = true) {
        Tensor x = input;
        for (auto& layer : layers) {
            x = layer->forward(x, training);
        }
        return x;
    }
    
    void backward(const Tensor& grad_loss) {
        Tensor grad = grad_loss;
        for (int i = layers.size() - 1; i >= 0; --i) {
            grad = layers[i]->backward(grad);
        }
    }
    
    // boucle complete d'entrainement sur un batch
    double train_step(const Tensor& input, const std::vector<int>& targets,
                      CrossEntropyLoss& loss_fn, Optimizer& optimizer) {
        
        Tensor logits = forward(input, true);
        double loss = loss_fn.forward(logits, targets);
        Tensor grad_loss = loss_fn.backward();
        backward(grad_loss);
        
        // maj les paramètres
        auto params = all_parameters();
        auto grads = all_gradients();
        optimizer.step(params, grads);
        optimizer.zero_grad(grads);
        
        return loss;
    }
    
    //prediction (retourne les indices des classes)
    std::vector<int> predict(const Tensor& input) {
        Tensor logits = forward(input, false);
        
        size_t batch = logits.shape[0];
        size_t num_classes = logits.shape[1];
        
        std::vector<int> predictions(batch);
        
        for (size_t b = 0; b < batch; ++b) {
            int best_class = 0;
            double best_val = logits.at2d(b, 0);
            
            for (size_t c = 1; c < num_classes; ++c) {
                if (logits.at2d(b, c) > best_val) {
                    best_val = logits.at2d(b, c);
                    best_class = static_cast<int>(c);
                }
            }
            
            predictions[b] = best_class;
        }
        
        return predictions;
    }
    
    // precision sur l'ensemble des données (accuracy = nb_correct / total)
    double accuracy(const Tensor& inputs, const std::vector<int>& targets) {
        std::vector<int> preds = predict(inputs);
        
        int correct = 0;
        for (size_t i = 0; i < targets.size(); ++i) {
            if (preds[i] == targets[i]) {
                correct++;
            }
        }
        
        return static_cast<double>(correct) / targets.size();
    }
    
    // évaluer précision par batches (pour les grands ensembles)
    double evaluate(const Tensor& inputs, const std::vector<int>& targets, 
                   size_t batch_size = 100) {
        size_t total = targets.size();
        int correct = 0;
        
        for (size_t start = 0; start < total; start += batch_size) {
            size_t end = std::min(start + batch_size, total);
            size_t actual_batch = end - start;
            
            // Extraire batch
            Tensor batch_input({actual_batch, inputs.shape[1], inputs.shape[2], inputs.shape[3]});
            std::vector<int> batch_targets(actual_batch);
            
            for (size_t i = 0; i < actual_batch; ++i) {
                batch_targets[i] = targets[start + i];
                for (size_t c = 0; c < inputs.shape[1]; ++c) {
                    for (size_t h = 0; h < inputs.shape[2]; ++h) {
                        for (size_t w = 0; w < inputs.shape[3]; ++w) {
                            batch_input.at4d(i, c, h, w) = inputs.at4d(start + i, c, h, w);
                        }
                    }
                }
            }
            
            std::vector<int> preds = predict(batch_input);
            for (size_t i = 0; i < actual_batch; ++i) {
                if (preds[i] == batch_targets[i]) {
                    correct++;
                }
            }
        }
        return static_cast<double>(correct) / total;
    }
    
    size_t num_parameters() const {
        size_t total = 0;
        for (const auto& layer : layers) {
            total += layer->num_parameters();
        }
        return total;
    }
    
    void summary() const {
        std::cout << "========================================" << std::endl;
        std::cout << "             Summary (CNN)              " << std::endl;
        std::cout << "========================================" << std::endl;
        
        size_t total_params = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            size_t params = layers[i]->num_parameters();
            total_params += params;
            
            std::cout << std::setw(3) << i << ". " 
                      << std::setw(25) << std::left << layers[i]->name()
                      << " Params: " << params << std::endl;
        }
        
        std::cout << "----------------------------------------" << std::endl;
        std::cout << "Total parameters: " << total_params << std::endl;
        std::cout << "========================================" << std::endl;
    }
    

    void save(const std::string& filename) const {
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Impossible d'ouvrir le fichier pour sauvegarde");
        }
        
        // nb de couches avec paramètres
        auto params = const_cast<Network*>(this)->all_parameters();
        size_t num_param_tensors = params.size();
        file.write(reinterpret_cast<const char*>(&num_param_tensors), sizeof(num_param_tensors));
        
        // pour chaque tenseur de paramètres
        for (auto* p : params) {
            // nb dimensions
            size_t ndim = p->shape.size();
            file.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));
            
            // shape
            file.write(reinterpret_cast<const char*>(p->shape.data()), ndim * sizeof(size_t));
            
            // données
            file.write(reinterpret_cast<const char*>(p->data.data()), p->size() * sizeof(double));
        }
    }
    
    void load(const std::string& filename) {
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Impossible d'ouvrir le fichier pour chargement");
        }
        
        auto params = all_parameters();
        
        size_t num_param_tensors;
        file.read(reinterpret_cast<char*>(&num_param_tensors), sizeof(num_param_tensors));
        
        if (num_param_tensors != params.size()) {
            throw std::runtime_error("Nombre de paramètres incompatible");
        }
        
        for (auto* p : params) {
            size_t ndim;
            file.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));
            
            std::vector<size_t> shape(ndim);
            file.read(reinterpret_cast<char*>(shape.data()), ndim * sizeof(size_t));
            
            if (shape != p->shape) {
                throw std::runtime_error("Shape des paramètres incompatible");
            }
            
            file.read(reinterpret_cast<char*>(p->data.data()), p->size() * sizeof(double));
        }
    }
    
    Layer* get_layer(size_t idx) {
        return layers.at(idx).get();
    }
    
    size_t num_layers() const {
        return layers.size();
    }
    
private:    
    // récup tous les paramètres
    std::vector<Tensor*> all_parameters() {
        std::vector<Tensor*> params;
        for (auto& layer : layers) {
            auto layer_params = layer->parameters();
            params.insert(params.end(), layer_params.begin(), layer_params.end());
        }
        return params;
    }
    
    // récup tous les gradients
    std::vector<Tensor*> all_gradients() {
        std::vector<Tensor*> grads;
        for (auto& layer : layers) {
            auto layer_grads = layer->gradients();
            grads.insert(grads.end(), layer_grads.begin(), layer_grads.end());
        }
        return grads;
    }
};


// fonction pour creer un CNN spécialement pour MNIST
inline Network create_mnist_cnn() {
    Network net;
    
    // Input: 1x28x28
    // conv1: 32 filtres 3x3, padding 1 -> 32x28x28
    net.add(std::make_unique<Conv2D>(1, 32, 3, 1, 1));
    net.add(std::make_unique<ReLU>());
    // MaxPool 2x2 -> 32x14x14
    net.add(std::make_unique<MaxPool2D>(2, 2));
    
    // Conv2: 64 filtres 3x3, padding 1 -> 64x14x14
    net.add(std::make_unique<Conv2D>(32, 64, 3, 1, 1));
    net.add(std::make_unique<ReLU>());
    // MaxPool 2x2 -> 64x7x7
    net.add(std::make_unique<MaxPool2D>(2, 2));
    
    // flatten -> 64*7*7 = 3136
    net.add(std::make_unique<Flatten>());
    
    // dense 3136 -> 128
    net.add(std::make_unique<Dense>(3136, 128));
    net.add(std::make_unique<ReLU>());
    net.add(std::make_unique<Dropout>(0.5));
    
    //dense 128 -> 10 (classes) 
    net.add(std::make_unique<Dense>(128, 10));
    
    return net;
}


// cnn plus simple pour des tests vite fait
inline Network create_simple_mnist_cnn() {
    Network net;
    
    // Input: 1x28x28
    // Conv1: 16 filtres 3x3 -> 16x26x26
    net.add(std::make_unique<Conv2D>(1, 16, 3, 1, 0));
    net.add(std::make_unique<ReLU>());
    // MaxPool 2x2 -> 16x13x13
    net.add(std::make_unique<MaxPool2D>(2, 2));
    
    // conv2: 32 filtres 3x3 -> 32x11x11
    net.add(std::make_unique<Conv2D>(16, 32, 3, 1, 0));
    net.add(std::make_unique<ReLU>());
    // maxpool 2x2 -> 32x5x5
    net.add(std::make_unique<MaxPool2D>(2, 2));
    
    // flatten -> 32*5*5 = 800
    net.add(std::make_unique<Flatten>());
    
    // dense 800 -> 64
    net.add(std::make_unique<Dense>(800, 64));
    net.add(std::make_unique<ReLU>());
    
    // dense 64 -> 10
    net.add(std::make_unique<Dense>(64, 10));
    
    return net;

}
