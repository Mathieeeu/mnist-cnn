#pragma once

#include "tensor.hpp"
#include <string>
#include <fstream>
#include <vector>
#include <random>
#include <algorithm>
#include <stdexcept>

class MNISTLoader {
private: 
    std::string images_path;
    std::string labels_path;
    Tensor images;           // Shape: {N, 1, 28, 28}
    std::vector<int> labels;
    std::vector<size_t> indices;  // Pour le shuffle
    bool loaded;
    std::mt19937 gen;

public:
    // constructeur avec répertoires de données
    MNISTLoader(const std::string& data_dir, bool is_train = true)
        : gen(std::random_device{}()) {
        if (is_train) {
            images_path = data_dir + "/train-images-idx3-ubyte";
            labels_path = data_dir + "/train-labels-idx1-ubyte";
        } else {
            images_path = data_dir + "/t10k-images-idx3-ubyte";
            labels_path = data_dir + "/t10k-labels-idx1-ubyte";
        }
        loaded = false;
    }
    
    // constructeur avec chemins explicites
    MNISTLoader(const std::string& images_file, const std::string& labels_file, bool /*dummy*/)
        : images_path(images_file), labels_path(labels_file), loaded(false),
          gen(std::random_device{}()) {}
    
        // charge les données depuis les fichiers
    void load() {
        load_images();
        load_labels();
        
        if (images.shape[0] != labels.size()) {
            throw std::runtime_error("MNIST: nombre d'images != nombre de labels");
        }
        
        // creation indices pour shuffle
        indices.resize(labels.size());
        for (size_t i = 0; i < indices.size(); ++i) {
            indices[i] = i;
        }
        loaded = true;
    }
    
    const Tensor& get_images() const { 
        check_loaded();
        return images; 
    }
    
    const std::vector<int>& get_labels() const { 
        check_loaded();
        return labels; 
    }
    
    size_t size() const { 
        check_loaded();
        return labels.size(); 
    }
    
    void shuffle() {
        check_loaded();
        std::shuffle(indices.begin(), indices.end(), gen);
    }
    
    std::pair<Tensor, std::vector<int>> get_batch(size_t batch_size, size_t batch_idx) {
        check_loaded();
        
        size_t start = batch_idx * batch_size;
        size_t end = std::min(start + batch_size, indices.size());
        size_t actual_batch_size = end - start;
        
        if (actual_batch_size == 0) {
            throw std::runtime_error("MNIST: batch_idx hors limites");
        }
        
        Tensor batch_images({actual_batch_size, 1, 28, 28});
        std::vector<int> batch_labels(actual_batch_size);
        
        for (size_t i = 0; i < actual_batch_size; ++i) {
            size_t idx = indices[start + i];
            batch_labels[i] = labels[idx];
            
            for (size_t h = 0; h < 28; ++h) {
                for (size_t w = 0; w < 28; ++w) {
                    batch_images.at4d(i, 0, h, w) = images.at4d(idx, 0, h, w);
                }
            }
        }
        
        return {batch_images, batch_labels};
    }
    
    std::pair<Tensor, std::vector<int>> get_random_batch(size_t batch_size) {
        check_loaded();
        
        std::uniform_int_distribution<size_t> dist(0, indices.size() - 1);
        
        Tensor batch_images({batch_size, 1, 28, 28});
        std::vector<int> batch_labels(batch_size);
        
        for (size_t i = 0; i < batch_size; ++i) {
            size_t idx = dist(gen);
            batch_labels[i] = labels[idx];
            
            for (size_t h = 0; h < 28; ++h) {
                for (size_t w = 0; w < 28; ++w) {
                    batch_images.at4d(i, 0, h, w) = images.at4d(idx, 0, h, w);
                }
            }
        }
        
        return {batch_images, batch_labels};
    }
    
    size_t num_batches(size_t batch_size) const {
        check_loaded();
        return (indices.size() + batch_size - 1) / batch_size;
    }
    
    void set_seed(unsigned seed) {
        gen.seed(seed);
    }
    


private:
    void check_loaded() const {
        if (!loaded) {
            throw std::runtime_error("MNIST: données non chargées. Appelez load() d'abord.");
        }
    }
    
    static int read_int32_be(std::ifstream& file) {
        unsigned char bytes[4];
        file.read(reinterpret_cast<char*>(bytes), 4);
        return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
    }
    
    void load_images() {
        std::ifstream file(images_path, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("MNIST: impossible d'ouvrir " + images_path);
        }
        
        // entete
        int magic = read_int32_be(file);
        if (magic != 2051) { // 2051 = 0x00000803 car 0x08 = unsigned byte, 0x03 = 3 dimensions en gros
            throw std::runtime_error("MNIST: magic number incorrect pour images (attendu 2051, reçu " + std::to_string(magic) + ")");
        }
        
        int num_images = read_int32_be(file);
        int rows = read_int32_be(file);
        int cols = read_int32_be(file);
        
        if (rows != 28 || cols != 28) {
            throw std::runtime_error("MNIST: taille d'image inattendue");
        }
        
        std::cout << "  Chargement de " << num_images << " images..." << std::endl;
        
        images = Tensor({static_cast<size_t>(num_images), 1, 28, 28});
        for (int i = 0; i < num_images; ++i) {
            for (int r = 0; r < 28; ++r) {
                for (int c = 0; c < 28; ++c) {
                    unsigned char pixel;
                    file.read(reinterpret_cast<char*>(&pixel), 1);
                    images.at4d(i, 0, r, c) = pixel / 255.0; // normaliser entre 0 et 1
                }
            }
            
            // display progression
            if ((i + 1) % 10000 == 0) {
                std::cout << "    " << (i + 1) << "/" << num_images << " images chargées\r" << std::flush;
            }
        }
        std::cout << std::endl;
    }
    
    void load_labels() {
        std::ifstream file(labels_path, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("MNIST: impossible d'ouvrir " + labels_path);
        }
        
        // ebtete
        int magic = read_int32_be(file);
        if (magic != 2049) { // 2049 = 0x00000801 car 0x08 = unsigned byte, 0x01 = 1 dimension
            throw std::runtime_error("MNIST: magic number incorrect pour labels (attendu 2049, reçu " + std::to_string(magic) + ")");
        }
        
        int num_labels = read_int32_be(file);
        
        std::cout << "  Chargement de " << num_labels << " labels..." << std::endl;
        
        labels.resize(num_labels);
        for (int i = 0; i < num_labels; ++i) {
            unsigned char label;
            file.read(reinterpret_cast<char*>(&label), 1);
            labels[i] = label;
        }
    }
};
