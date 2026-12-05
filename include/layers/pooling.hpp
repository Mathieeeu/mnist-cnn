#pragma once
#include "layer.hpp"
#include <limits>

class MaxPool2D : public Layer {
private:
    size_t pool_size;
    size_t stride;
    Tensor max_indices;
    
public:
    MaxPool2D(size_t pool_size = 2, size_t stride = 0)
        : pool_size(pool_size), stride(stride == 0 ? pool_size : stride) {}
    
    Tensor forward(const Tensor& input, bool training = true) override {
        // input: {batch, channels, H_in, W_in}
        if (input.ndim() != 4) {
            throw std::invalid_argument("MaxPool2D: input doit être 4d");
        }
        
        input_cache = input;
        
        size_t batch = input.shape[0];
        size_t channels = input.shape[1];
        size_t H_in = input.shape[2];
        size_t W_in = input.shape[3];
        size_t H_out = (H_in - pool_size) / stride + 1;
        size_t W_out = (W_in - pool_size) / stride + 1;
        
        Tensor output({batch, channels, H_out, W_out});
        max_indices = Tensor({batch, channels, H_out, W_out, 2});  // 2 pour (h, w)
        
        for (size_t b = 0; b < batch; ++b) {
            for (size_t c = 0; c < channels; ++c) {
                for (size_t oh = 0; oh < H_out; ++oh) {
                    for (size_t ow = 0; ow < W_out; ++ow) {
                        double max_val = -std::numeric_limits<double>::infinity();
                        size_t max_h = 0, max_w = 0;
                        
                        // trouver le max dans la fenêtre (taille pool_size*pool_size)
                        for (size_t ph = 0; ph < pool_size; ++ph) {
                            for (size_t pw = 0; pw < pool_size; ++pw) {
                                size_t ih = oh * stride + ph;
                                size_t iw = ow * stride + pw;
                                
                                double val = input.at4d(b, c, ih, iw);
                                if (val > max_val) {
                                    max_val = val;
                                    max_h = ih;
                                    max_w = iw;
                                }
                            }
                        }
                        
                        output.at4d(b, c, oh, ow) = max_val;
                        
                        // save position du max
                        size_t idx_base = ((((b * channels + c) * H_out + oh) * W_out) + ow) * 2;
                        max_indices.data[idx_base] = static_cast<double>(max_h);
                        max_indices.data[idx_base + 1] = static_cast<double>(max_w);
                    }
                }
            }
        }
        return output;


    }
    

    Tensor backward(const Tensor& grad_output) override {
        // grad_output: {batch, channels, H_out, W_out}
        size_t batch = input_cache.shape[0];
        size_t channels = input_cache.shape[1];
        size_t H_in = input_cache.shape[2];
        size_t W_in = input_cache.shape[3];
        size_t H_out = grad_output.shape[2];
        size_t W_out = grad_output.shape[3];
        
        Tensor grad_input({batch, channels, H_in, W_in});
        grad_input.zero();
        
        for (size_t b = 0; b < batch; ++b) {
            for (size_t c = 0; c < channels; ++c) {
                for (size_t oh = 0; oh < H_out; ++oh) {
                    for (size_t ow = 0; ow < W_out; ++ow) {
                        size_t idx_base = ((((b * channels + c) * H_out + oh) * W_out) + ow) * 2;
                        size_t max_h = static_cast<size_t>(max_indices.data[idx_base]);
                        size_t max_w = static_cast<size_t>(max_indices.data[idx_base + 1]);
                        
                        grad_input.at4d(b, c, max_h, max_w) += grad_output.at4d(b, c, oh, ow);
                    }
                }
            }
        }
        
        return grad_input;
    }
    
    std::string name() const override { 
        return "MaxPool2d(" + std::to_string(pool_size) + "x" + 
               std::to_string(pool_size) + ")"; 
    }
    
    size_t get_pool_size() const { return pool_size; }
    size_t get_stride() const { return stride; }
};

class AvgPool2D : public Layer {
private:
    size_t pool_size;
    size_t stride;
    
public:
    AvgPool2D(size_t pool_size = 2, size_t stride = 0)
        : pool_size(pool_size), stride(stride == 0 ? pool_size : stride) {}
    
    Tensor forward(const Tensor& input, bool training = true) override {
        if (input.ndim() != 4) {
            throw std::invalid_argument("AvgPool2D: input doit être 4D");
        }
        
        input_cache = input;
        
        size_t batch = input.shape[0];
        size_t channels = input.shape[1];
        size_t H_in = input.shape[2];
        size_t W_in = input.shape[3];
        size_t H_out = (H_in - pool_size) / stride + 1;
        size_t W_out = (W_in - pool_size) / stride + 1;
        
        Tensor output({batch, channels, H_out, W_out});
        double pool_area = static_cast<double>(pool_size * pool_size);
        
        for (size_t b = 0; b < batch; ++b) {
            for (size_t c = 0; c < channels; ++c) {
                for (size_t oh = 0; oh < H_out; ++oh) {
                    for (size_t ow = 0; ow < W_out; ++ow) {
                        double sum = 0.0;
                        
                        for (size_t ph = 0; ph < pool_size; ++ph) {
                            for (size_t pw = 0; pw < pool_size; ++pw) {
                                size_t ih = oh * stride + ph;
                                size_t iw = ow * stride + pw;
                                sum += input.at4d(b, c, ih, iw);
                            }
                        }
                        
                        output.at4d(b, c, oh, ow) = sum / pool_area;
                    }
                }
            }
        }
        return output;
    }
    
    Tensor backward(const Tensor& grad_output) override {
        size_t batch = input_cache.shape[0];
        size_t channels = input_cache.shape[1];
        size_t H_in = input_cache.shape[2];
        size_t W_in = input_cache.shape[3];
        size_t H_out = grad_output.shape[2];
        size_t W_out = grad_output.shape[3];
        
        Tensor grad_input({batch, channels, H_in, W_in});
        grad_input.zero();
        
        double pool_area = static_cast<double>(pool_size * pool_size);
        
        for (size_t b = 0; b < batch; ++b) {
            for (size_t c = 0; c < channels; ++c) {
                for (size_t oh = 0; oh < H_out; ++oh) {
                    for (size_t ow = 0; ow < W_out; ++ow) {
                        double grad_val = grad_output.at4d(b, c, oh, ow) / pool_area;
                        
                        for (size_t ph = 0; ph < pool_size; ++ph) {
                            for (size_t pw = 0; pw < pool_size; ++pw) {
                                size_t ih = oh * stride + ph;
                                size_t iw = ow * stride + pw;
                                grad_input.at4d(b, c, ih, iw) += grad_val;
                            }
                        }
                    }
                }
            }
        }
        
        return grad_input;
        
    }
    
    std::string name() const override { 
        return "AvgPool2d(" + std::to_string(pool_size) + "x" + 
               std::to_string(pool_size) + ")"; 
    }


};


