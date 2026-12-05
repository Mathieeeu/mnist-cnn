#pragma once
#include "layer.hpp"
#include <cmath>
#include <random>

class Conv2D : public Layer {
private:
    size_t in_channels;
    size_t out_channels;
    size_t kernel_size;
    size_t stride;
    size_t padding;
    
    Tensor weights;  // {out_channels, in_channels, kernel_size, kernel_size (c'est carre)}
    Tensor bias;     // {out_channels}
    
    Tensor grad_weights;
    Tensor grad_bias;


public:
    Conv2D(size_t in_channels, size_t out_channels, size_t kernel_size, 
           size_t stride = 1, size_t padding = 0)
        : in_channels(in_channels), out_channels(out_channels),
          kernel_size(kernel_size), stride(stride), padding(padding),
          weights({out_channels, in_channels, kernel_size, kernel_size}),
          bias({out_channels}),
          grad_weights({out_channels, in_channels, kernel_size, kernel_size}),
          grad_bias({out_channels}) {
        
        // initialisation He = gaussienne avec µ = 0 et σ = sqrt(2 / fan_in)
        size_t fan_in = in_channels * kernel_size * kernel_size;
        double std_dev = std::sqrt(2.0 / fan_in);
        weights.randomize(0.0, std_dev);
        bias.fill(0.0);
    }
    
    Tensor forward(const Tensor& input, bool training = true) override {
        // input: {batch, in_channels, H_in (heuteur), W_in (largeur)}
        if (input.ndim() != 4) {
            throw std::invalid_argument("Conv2D: input doit être 4D");
        }
        if (input.shape[1] != in_channels) {
            throw std::invalid_argument("Conv2D: nombre de canaux d'entrée incorrect");
        }
        
        input_cache = input;
        
        size_t batch = input.shape[0];
        size_t H_in = input.shape[2];
        size_t W_in = input.shape[3];
        size_t H_out = compute_output_size(H_in);
        size_t W_out = compute_output_size(W_in);
        
        Tensor output({batch, out_channels, H_out, W_out});
        output.fill(0.0);
        
        for (size_t b = 0; b < batch; ++b) { // pour chaque exemple du batch
            for (size_t oc = 0; oc < out_channels; ++oc) { // pour chaque canal de sortie
                for (size_t oh = 0; oh < H_out; ++oh) { // pour chaque position hauteur
                    for (size_t ow = 0; ow < W_out; ++ow) { // pour chaque position largeur
                        double sum = bias.data[oc];
                        
                        for (size_t ic = 0; ic < in_channels; ++ic) { // pour chaque canal d'entrée
                            for (size_t kh = 0; kh < kernel_size; ++kh) { // pour chaque position du kernel hauteur
                                for (size_t kw = 0; kw < kernel_size; ++kw) { // pour chaque position du kernel largeur
                                    int ih = static_cast<int>(oh * stride + kh) - static_cast<int>(padding);
                                    int iw = static_cast<int>(ow * stride + kw) - static_cast<int>(padding);
                                    
                                    if (ih >= 0 && ih < static_cast<int>(H_in) && 
                                        iw >= 0 && iw < static_cast<int>(W_in)) { // si dans les bornes
                                        sum += input.at4d(b, ic, ih, iw) * 
                                               weights.at4d(oc, ic, kh, kw);
                                    }
                                }
                            }
                        }
                        output.at4d(b, oc, oh, ow) = sum;
                    }
                }
            }
        }
        return output;
    }
    
    Tensor backward(const Tensor& grad_output) override {
        // grad_output: {batch, out_channels, H_out, W_out}
        size_t batch = input_cache.shape[0];
        size_t H_in = input_cache.shape[2];
        size_t W_in = input_cache.shape[3];
        size_t H_out = grad_output.shape[2];
        size_t W_out = grad_output.shape[3];
        
        grad_weights.zero();
        grad_bias.zero();
        Tensor grad_input({batch, in_channels, H_in, W_in});
        grad_input.zero();
        
        // calcul gradients
        for (size_t b = 0; b < batch; ++b) { // pour chaque exemple du batch
            for (size_t oc = 0; oc < out_channels; ++oc) { // pour chaque canal de sortie
                for (size_t oh = 0; oh < H_out; ++oh) { // pour chaque position hauteur
                    for (size_t ow = 0; ow < W_out; ++ow) { // pour chaque position largeur
                        double grad_out_val = grad_output.at4d(b, oc, oh, ow);
                        
                        // grad biais
                        grad_bias.data[oc] += grad_out_val;
                        
                        // grad poids et entrée
                        for (size_t ic = 0; ic < in_channels; ++ic) { // pour chaque canal d'entrée
                            for (size_t kh = 0; kh < kernel_size; ++kh) { // pour chaque position du kernel hauteur
                                for (size_t kw = 0; kw < kernel_size; ++kw) { // pour chaque position du kernel largeur
                                    int ih = static_cast<int>(oh * stride + kh) - static_cast<int>(padding);
                                    int iw = static_cast<int>(ow * stride + kw) - static_cast<int>(padding);
                                    
                                    if (ih >= 0 && ih < static_cast<int>(H_in) && 
                                        iw >= 0 && iw < static_cast<int>(W_in)) { // si dans les bornes 
                                        // grad des poids : dL/dW += input * dL/dY
                                        grad_weights.at4d(oc, ic, kh, kw) += 
                                            input_cache.at4d(b, ic, ih, iw) * grad_out_val;
                                        // grad de l'entrée : dL/dX += W * dL/dY
                                        grad_input.at4d(b, ic, ih, iw) += 
                                            weights.at4d(oc, ic, kh, kw) * grad_out_val;
                                    }
                                }
                            }
                        }
                    }
                }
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
        return "Conv2D(" + std::to_string(in_channels) + " -> " + 
               std::to_string(out_channels) + ", " + 
               std::to_string(kernel_size) + "x" + std::to_string(kernel_size) + ")";
    }
    
    size_t compute_output_size(size_t input_size) const {
        return (input_size + 2 * padding - kernel_size) / stride + 1;
    }
    
    Tensor& get_weights() { return weights; }
    Tensor& get_bias() { return bias; }
    Tensor& get_grad_weights() { return grad_weights; }
    Tensor& get_grad_bias() { return grad_bias; }
    
    size_t get_in_channels() const { return in_channels; }
    size_t get_out_channels() const { return out_channels; }
    size_t get_kernel_size() const { return kernel_size; }
    
};
