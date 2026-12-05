#pragma once
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <random>
#include <cmath>
#include <iostream>
#include <string>
#include <numeric>
#include <algorithm>
#include <cassert>

class Tensor {
public:
    std::vector<double> data;
    std::vector<size_t> shape;

    Tensor() : shape({0}), data({}) {}
    
    explicit Tensor(const std::vector<size_t>& shape) : shape(shape) {
        size_t total = compute_size(shape);
        data.resize(total, 0.0);
    }
    
    Tensor(const std::vector<size_t>& shape, double value) : shape(shape) {
        size_t total = compute_size(shape);
        data.resize(total, value);
    }

    static size_t compute_size(const std::vector<size_t>& shape) {
        if (shape.empty()) return 0;
        size_t total = 1;
        for (size_t dim : shape) {
            total *= dim;
        }
        return total;
    }

    size_t size() const { return data.size(); }
    size_t ndim() const { return shape.size(); }

    // calcul index lineaire à partir des indices multidimensionnels
    size_t linear_index(const std::vector<size_t>& indices) const {
        if (indices.size() != shape.size()) {
            throw std::invalid_argument("Nombre d'indices incorrect");
        }
        size_t idx = 0;
        size_t stride = 1;
        for (int i = shape.size() - 1; i >= 0; --i) {
            if (indices[i] >= shape[i]) {
                throw std::out_of_range("Index hors limites");
            }
            idx += indices[i] * stride;
            stride *= shape[i];
        }
        return idx;
    }

    // accès aux données 
    // (-> T[i1, i2, ..., in])
    double& at(const std::vector<size_t>& indices) {
        return data[linear_index(indices)];
    }
    
    // (-> T[i1, i2, ..., in])
    double at(const std::vector<size_t>& indices) const {
        return data[linear_index(indices)];
    }

    // accès pour tenseur 4d (batch, channel, height, width)
    // (-> T[b, c, h, w] -> T[i])
    inline size_t idx4d(size_t b, size_t c, size_t h, size_t w) const {
        return ((b * shape[1] + c) * shape[2] + h) * shape[3] + w;
    }
    
    // (-> T[b, c, h, w])
    double& at4d(size_t b, size_t c, size_t h, size_t w) {
        return data[idx4d(b, c, h, w)];
    }
    
    // (-> T[b, c, h, w])
    double at4d(size_t b, size_t c, size_t h, size_t w) const {
        return data[idx4d(b, c, h, w)];
    }

    // Accès pour tenseur 3d (channel, height, width)
    // (-> T[c, h, w] -> T[i])
    inline size_t idx3d(size_t c, size_t h, size_t w) const {
        return (c * shape[1] + h) * shape[2] + w;
    }
    
    // (-> T[c, h, w])
    double& at3d(size_t c, size_t h, size_t w) {
        return data[idx3d(c, h, w)];
    }
    
    // (-> T[c, h, w])
    double at3d(size_t c, size_t h, size_t w) const {
        return data[idx3d(c, h, w)];
    }

    // Accès pour tenseur 2D (rows, cols)
    // (-> T[r, c] -> T[i])
    inline size_t idx2d(size_t r, size_t c) const {
        return r * shape[1] + c;
    }
    
    // (-> T[r, c])
    double& at2d(size_t r, size_t c) {
        return data[idx2d(r, c)];
    }
    
    double at2d(size_t r, size_t c) const {
        return data[idx2d(r, c)];
    }

    // Accès 1d
    // (-> T[i])
    double& at1d(size_t i) {
        return data[i];
    }
    
    double at1d(size_t i) const {
        return data[i];
    }

    // Remplissage
    void fill(double value) {
        std::fill(data.begin(), data.end(), value);
    }

    void zero() {
        fill(0.0);
    }

    // init random (normale)
    void randomize(double mean = 0.0, double std_dev = 1.0, unsigned seed = 42) {
        std::mt19937 gen(seed);
        std::normal_distribution<double> dist(mean, std_dev);
        for (auto& val : data) {
            val = dist(gen);
        }
    }

    // init He (pour ReLU surtout)
    void he_init(size_t fan_in, unsigned seed = 42) {
        double std_dev = std::sqrt(2.0 / fan_in);
        randomize(0.0, std_dev, seed);
    }

    // init Xavier (pour sigmoid/tanh)
    void xavier_init(size_t fan_in, size_t fan_out, unsigned seed = 42) {
        double std_dev = std::sqrt(2.0 / (fan_in + fan_out));
        randomize(0.0, std_dev, seed);
    }

    // (reshape = retourne une nouvelle vue avec les mêmes données)
    Tensor reshape(const std::vector<size_t>& new_shape) const {
        size_t new_size = compute_size(new_shape);
        if (new_size != data.size()) {
            throw std::invalid_argument("Incompatible reshape: taille différente");
        }
        Tensor result;
        result.shape = new_shape;
        result.data = data;  // (copie des données)
        return result;
    }

    // operations element par eelment
    Tensor operator+(const Tensor& other) const {
        if (shape != other.shape) {
            throw std::invalid_argument("Shapes incompatibles pour addition");
        }
        Tensor result(shape);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] + other.data[i];
        }
        return result;
    }

    Tensor operator-(const Tensor& other) const {
        if (shape != other.shape) {
            throw std::invalid_argument("Shapes incompatibles pour soustraction");
        }
        Tensor result(shape);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] - other.data[i];
        }
        return result;
    }

    Tensor operator*(const Tensor& other) const {  // Hadamard product
        if (shape != other.shape) {
            throw std::invalid_argument("Shapes incompatibles pour multiplication");
        }
        Tensor result(shape);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] * other.data[i];
        }
        return result;
    }

    Tensor operator*(double scalar) const {
        Tensor result(shape);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] * scalar;
        }
        return result;
    }

    Tensor& operator+=(const Tensor& other) {
        if (shape != other.shape) {
            throw std::invalid_argument("Shapes incompatibles pour +=");
        }
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] += other.data[i];
        }
        return *this;
    }

    Tensor& operator-=(const Tensor& other) {
        if (shape != other.shape) {
            throw std::invalid_argument("Shapes incompatibles pour -=");
        }
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] -= other.data[i];
        }
        return *this;
    }




    Tensor copy() const {
        Tensor result(shape);
        result.data = data;
        return result;
    }

    double sum() const {
        double total = 0.0;
        for (double val : data) {
            total += val;
        }
        return total;
    }

    double max() const {
        return *std::max_element(data.begin(), data.end());
    }

    double min() const {
        return *std::min_element(data.begin(), data.end());
    }



    void print(const std::string& name = "") const {
        if (!name.empty()) {
            std::cout << name << " ";
        }
        std::cout << "Shape: (";
        for (size_t i = 0; i < shape.size(); ++i) {
            std::cout << shape[i];
            if (i < shape.size() - 1) std::cout << ", ";
        }
        std::cout << ") Size: " << data.size() << std::endl;
        
        // (affichage premières valeurs)
        std::cout << "Data: [";
        size_t to_print = std::min(data.size(), size_t(10));
        for (size_t i = 0; i < to_print; ++i) {
            std::cout << data[i];
            if (i < to_print - 1) std::cout << ", ";
        }
        if (data.size() > 10) std::cout << ", ...";
        std::cout << "]" << std::endl;
    }

    // comparaison shape
    bool same_shape(const Tensor& other) const {
        return shape == other.shape;
    }
};

// multiplication scalaire commutative (double * Tensor au lieu de Tensor * double)
inline Tensor operator*(double scalar, const Tensor& t) {
    return t * scalar;
}
