#pragma once
#include "tensor.hpp"
#include <vector>
#include <cmath>

// Classe abstraite pour les optimizers
class Optimizer {
public:
    virtual ~Optimizer() = default;
    
    // étape de maj des paramètres
    virtual void step(std::vector<Tensor*>& params, std::vector<Tensor*>& grads) = 0;
    
    // remet les gradients à zero
    void zero_grad(std::vector<Tensor*>& grads) {
        for (auto* g : grads) {
            g->zero();
        }
    }
};


// Stochastic gradient descent (SGD) avec momentum (optionel)
class SGD : public Optimizer {
private:
    double lr;
    double momentum;
    double weight_decay;
    bool initialized;
    std::vector<Tensor> velocities;

public:
    SGD(double learning_rate, double momentum = 0.0, double weight_decay = 0.0)
        : lr(learning_rate), momentum(momentum), weight_decay(weight_decay), 
          initialized(false) {}
    
    void step(std::vector<Tensor*>& params, std::vector<Tensor*>& grads) override {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("SGD: params et grads de tailles différentes");
        }
        
        // init vitesses
        if (!initialized || velocities.size() != params.size()) {
            velocities.clear();
            for (auto* p : params) {
                velocities.push_back(Tensor(p->shape, 0.0));
            }
            initialized = true;
        }
        
        for (size_t i = 0; i < params.size(); ++i) {
            Tensor* param = params[i];
            Tensor* grad = grads[i];
            
            for (size_t j = 0; j < param->size(); ++j) {
                // calcul du gradient avec weight decay pour faire L2 regularization
                double g = grad->data[j] + weight_decay * param->data[j];
                
                if (momentum > 0.0) {
                    velocities[i].data[j] = momentum * velocities[i].data[j] + g;
                    param->data[j] -= lr * velocities[i].data[j];
                } else {
                    param->data[j] -= lr * g;
                }
            }
        }
    }

    void set_learning_rate(double new_lr) { lr = new_lr; }
    double get_learning_rate() const { return lr; }
    
};


// Adaptive moment estimation (Adam)
class Adam : public Optimizer {
private:
    double lr;
    double beta1;
    double beta2;
    double eps;
    double weight_decay;
    int t;  // compteur d'itérations
    bool initialized;
    std::vector<Tensor> m;  // premier moment (moyenne gradients)
    std::vector<Tensor> v;  // second moment (variance gradients)
public:
    Adam(double learning_rate = 0.001, double beta1 = 0.9, double beta2 = 0.999, 
         double epsilon = 1e-8, double weight_decay = 0.0)
        : lr(learning_rate), beta1(beta1), beta2(beta2), eps(epsilon),
          weight_decay(weight_decay), t(0), initialized(false) {}
    
    void step(std::vector<Tensor*>& params, std::vector<Tensor*>& grads) override {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("Adam: params et grads de tailles différentes");
        }
        
        // init m et v
        if (!initialized || m.size() != params.size()) {
            m.clear();
            v.clear();
            for (auto* p : params) {
                m.push_back(Tensor(p->shape, 0.0));  // premier moment
                v.push_back(Tensor(p->shape, 0.0));  // Second moment
            }
            initialized = true;
        }
        
        t++;
        
        // correction biais
        double bias_correction1 = 1.0 - std::pow(beta1, t);
        double bias_correction2 = 1.0 - std::pow(beta2, t);
        
        for (size_t i = 0; i < params.size(); ++i) {
            Tensor* param = params[i];
            Tensor* grad = grads[i];
            
            for (size_t j = 0; j < param->size(); ++j) {
                double g = grad->data[j];
                
                if (weight_decay > 0.0) {
                    param->data[j] -= lr * weight_decay * param->data[j];
                }
                
                // mise à jour des moments
                m[i].data[j] = beta1 * m[i].data[j] + (1 - beta1) * g;
                v[i].data[j] = beta2 * v[i].data[j] + (1 - beta2) * g * g;
                
                double m_hat = m[i].data[j] / bias_correction1;
                double v_hat = v[i].data[j] / bias_correction2;
                
                // maj params
                param->data[j] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            }
        }
    }
    
    void set_learning_rate(double new_lr) { lr = new_lr; }
    double get_learning_rate() const { return lr; }
    
    void reset() {
        t = 0;
        initialized = false;
        m.clear();
        v.clear();
    }
    
};


// root mean square propagation (RMSprop)
class RMSprop : public Optimizer {
private:
    double lr;
    double alpha;
    double eps;
    bool initialized;
    std::vector<Tensor> v; // moyenne mobile du carré des gradients


public:
    RMSprop(double learning_rate = 0.001, double alpha = 0.99, double epsilon = 1e-8)
        : lr(learning_rate), alpha(alpha), eps(epsilon), initialized(false) {}
    
    void step(std::vector<Tensor*>& params, std::vector<Tensor*>& grads) override {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("RMSprop: params et grads de tailles différentes");
        }
        
        if (!initialized || v.size() != params.size()) {
            v.clear();
            for (auto* p : params) {
                v.push_back(Tensor(p->shape, 0.0));
            }
            initialized = true;
        }
        
        for (size_t i = 0; i < params.size(); ++i) {
            Tensor* param = params[i];
            Tensor* grad = grads[i];
            
            for (size_t j = 0; j < param->size(); ++j) {
                double g = grad->data[j];
                
                // moyenne mobile du carré des gradients
                v[i].data[j] = alpha * v[i].data[j] + (1 - alpha) * g * g;
                
                // maj params
                param->data[j] -= lr * g / (std::sqrt(v[i].data[j]) + eps);
            }
        }
    }
    
    void set_learning_rate(double new_lr) { lr = new_lr; }
    
};
