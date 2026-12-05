#include "include/tensor.hpp"
#include "include/network.hpp"
#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <chrono>

// lit 28 lignes de 28 valeurs depuis un flux : un fichier, ou l'entrée standard
std::vector<std::vector<double>> load_matrix(std::istream& in) {
    std::vector<std::vector<double>> matrix;
    std::string line;
    while (std::getline(in, line)) {
        std::vector<double> row;
        std::stringstream ss(line);
        double value;
        
        while (ss >> value) {
            row.push_back(value);
            // ignore les virgules éventuelles
            if (ss.peek() == ',' || ss.peek() == ';') {
                ss.ignore();
            }
        }
        
        if (!row.empty()) {
            matrix.push_back(row);
        }
    }
    if (matrix.size() != 28) {
        throw std::runtime_error("La matrice doit avoir 28 lignes (trouvé: " + std::to_string(matrix.size()) + ")");
    }
    for (size_t i = 0; i < matrix.size(); ++i) {
        if (matrix[i].size() != 28) {
            throw std::runtime_error("Chaque ligne doit avoir 28 valeurs (ligne " + std::to_string(i) + " a " + std::to_string(matrix[i].size()) + " valeurs)");
        }
    }
    return matrix;
}

// "-" ou aucun fichier : la matrice arrive sur l'entrée standard (utilisé par app.py, sans fichier temporaire)
std::vector<std::vector<double>> load_matrix_from(const std::string& source) {
    if (source.empty() || source == "-") {
        return load_matrix(std::cin);
    }
    std::ifstream file(source);
    if (!file.is_open()) {
        throw std::runtime_error("Impossible d'ouvrir le fichier: " + source);
    }
    return load_matrix(file);
}

std::vector<double> predict_from_matrix(Network& net, const std::vector<std::vector<double>>& matrix) {
    Tensor image({1, 1, 28, 28});  // batch=1, channel=1, height=28, width=28
    
    // remplir le tenseur avec les valeurs de la matrice
    for (size_t h = 0; h < 28; ++h) {
        for (size_t w = 0; w < 28; ++w) {
            image.at4d(0, 0, h, w) = matrix[h][w];
        }
    }
    
    Tensor logits = net.forward(image, false);
    Tensor probs = activations::softmax(logits);
    
    std::vector<double> result(10);
    for (int i = 0; i < 10; ++i) {
        result[i] = probs.at2d(0, i);
    }
    
    return result;
}

void display_image(const std::vector<std::vector<double>>& matrix) {
    const char* shades = " .:-=+*#%@";
    
    std::cout << "\nImage chargee:" << std::endl;
    for (size_t h = 0; h < 28; ++h) {
        std::cout << "  ";
        for (size_t w = 0; w < 28; ++w) {
            double val = matrix[h][w];
            int shade_idx = static_cast<int>(val * 9);
            shade_idx = std::min(9, std::max(0, shade_idx));
            std::cout << shades[shade_idx];
        }
        std::cout << std::endl;
    }
}

void display_predictions(const std::vector<double>& probs) {
    std::cout << "\nProbabilites:" << std::endl;
    
    int max_idx = 0;
    double max_prob = probs[0];
    for (int i = 1; i < 10; ++i) {
        if (probs[i] > max_prob) {
            max_prob = probs[i];
            max_idx = i;
        }
    }
    
    for (int i = 0; i < 10; ++i) {
        std::cout << "  Classe " << i << ": " 
                  << std::fixed << std::setprecision(4) << probs[i];
        
        if (i == max_idx) {
            std::cout << " <- PREDICTION";
        }
        std::cout << std::endl;
    }
    
    std::cout << "\nVecteur: [";
    for (int i = 0; i < 10; ++i) {
        std::cout << std::setprecision(6) << probs[i];
        if (i < 9) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}

int main(int argc, char* argv[]) {

    // mesure temps 
    auto start_time = std::chrono::high_resolution_clock::now();

    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: " << argv[0] << " <fichier_poids.bin> [fichier_matrice.txt | -]" << std::endl;
        std::cerr << "\nSans fichier matrice (ou avec -), la matrice est lue sur l'entree standard." << std::endl;
        std::cerr << "La matrice contient 28 lignes de 28 valeurs (entre 0.0 et 1.0)" << std::endl;
        std::cerr << "Format: valeurs separees par des espaces ou virgules" << std::endl;
        std::cerr << "\nExemple:" << std::endl;
        std::cerr << "  0.0 0.0 0.0 0.1 0.2 ... 0.0 0.0" << std::endl;
        std::cerr << "  0.0 0.0 0.1 0.5 0.8 ... 0.0 0.0" << std::endl;
        std::cerr << "  ..." << std::endl;
        return 1;
    }
    
    std::string weights_file = argv[1];
    std::string matrix_file = argc == 3 ? argv[2] : "-";
    
    
    std::cout << "Chargement de la matrice: " << (matrix_file == "-" ? "entree standard" : matrix_file) << std::endl;
    std::vector<std::vector<double>> image;
    
    try {
        image = load_matrix_from(matrix_file);
        std::cout << "Matrice 28x28 chargee avec succes!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Erreur: " << e.what() << std::endl;
        return 1;
    }
    
    std::cout << "\nChargement du modele: " << weights_file << std::endl;
    Network net = create_mnist_cnn();
    
    try {
        net.load(weights_file);
        std::cout << "Modele charge avec succes!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Erreur: " << e.what() << std::endl;
        return 1;
    }
    
    display_image(image);
    
    std::cout << "\nPrediction en cours..." << std::endl;
    std::vector<double> probabilities = predict_from_matrix(net, image);
    
    display_predictions(probabilities);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "\nTemps total: " << duration.count() << " ms" << std::endl;
    
    return 0;
}