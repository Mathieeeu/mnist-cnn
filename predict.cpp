#include "include/tensor.hpp"
#include "include/network.hpp"
#include "include/activations.hpp"
#include "include/mnist_loader.hpp"
#include <algorithm>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#ifdef _WIN32
const std::string DEFAULT_MNIST_PATH = "D:/data/mnist/MNIST/raw";
#else
const std::string DEFAULT_MNIST_PATH = "./data";
#endif

const std::string TRAINED_WEIGHTS_FILE = "models/mnist_cnn_weights.bin";                  // créé par train_cnn
const std::string PROVIDED_WEIGHTS_FILE = "models/mnist_cnn_weights_202512100131.bin";    // fourni avec le projet

// le dernier modèle entrainé s'il existe, sinon celui fourni avec le projet
std::string default_weights_file() {
    return std::ifstream(TRAINED_WEIGHTS_FILE).good() ? TRAINED_WEIGHTS_FILE : PROVIDED_WEIGHTS_FILE;
}

void display_digit(const Tensor& images, size_t idx) {
    const char* shades = " .:-=+*#%@";
    
    for (size_t h = 0; h < 28; ++h) {
        std::cout << "    ";
        for (size_t w = 0; w < 28; ++w) {
            double val = images.at4d(idx, 0, h, w);
            int shade_idx = static_cast<int>(val * 9);
            shade_idx = std::min(9, std::max(0, shade_idx));
            std::cout << shades[shade_idx];
        }
        std::cout << std::endl;
    }
}

double evaluate_full(Network& net, MNISTLoader& test_loader) {
    size_t total = test_loader.size();
    size_t num_batches = test_loader.num_batches(100);
    int correct = 0;
    
    std::vector<std::vector<int>> confusion(10, std::vector<int>(10, 0));
    
    for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
        auto [batch_images, batch_labels] = test_loader.get_batch(100, batch_idx);
        std::vector<int> preds = net.predict(batch_images);
        
        for (size_t i = 0; i < batch_labels.size(); ++i) {
            if (preds[i] == batch_labels[i]) {
                correct++;
            }
            confusion[batch_labels[i]][preds[i]]++;
        }
        
        std::cout << "\r  Evaluation: " << (batch_idx + 1) << "/" << num_batches << std::flush;
    }
    std::cout << std::endl;
    
    std::cout << "\n  Confusion matrix:" << std::endl;
    std::cout << "           Prediction" << std::endl;
    std::cout << "           0    1    2    3    4    5    6    7    8    9" << std::endl;
    std::cout << "       --------------------------------------------------" << std::endl;
    
    for (int i = 0; i < 10; ++i) {
        if (i == 5) std::cout << "Vrai ";
        else std::cout << "     ";
        std::cout << i << " |";
        for (int j = 0; j < 10; ++j) {
            std::cout << std::right << std::setw(4) << confusion[i][j] << " ";
        }
        std::cout << std::endl;
    }
    
    std::cout << "\n  Accuracy / class :" << std::endl;
    for (int i = 0; i < 10; ++i) {
        int class_total = 0;
        int class_correct = confusion[i][i];
        for (int j = 0; j < 10; ++j) {
            class_total += confusion[i][j];
        }
        double acc = class_total > 0 ? 100.0 * class_correct / class_total : 0;
        std::cout << "    Classe " << i << ": " << std::fixed << std::setprecision(1) 
                  << acc << "% (" << class_correct << "/" << class_total << ")" << std::endl;
    }
    
    return static_cast<double>(correct) / total;
}


void interactive_mode(Network& net, MNISTLoader& test_loader) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "       MODE INTERACTIF                 " << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Commandes:" << std::endl;
    std::cout << "  [Entree]  - Image suivante" << std::endl;
    std::cout << "  [numero]  - Aller a l'image numero" << std::endl;
    std::cout << "  q         - Quitter" << std::endl;
    std::cout << "========================================" << std::endl;
    
    std::string input;
    size_t current_idx = 0;
    
    while (true) {
        auto [img, labels] = test_loader.get_batch(1, current_idx);
        
        std::vector<int> pred = net.predict(img);
        
        std::cout << "\n  Image #" << current_idx << std::endl;
        display_digit(img, 0);
        
        std::cout << "\n    Vrai label:  " << labels[0] << std::endl;
        std::cout << "    Prediction:  " << pred[0];
        
        if (pred[0] == labels[0]) {
            std::cout << " [CORRECT]" << std::endl;
        } else {
            std::cout << " [ERREUR]" << std::endl;
        }
        
        // probas (softmax)
        Tensor logits = net.forward(img, false);
        Tensor probs = activations::softmax(logits);
        
        std::cout << "\n    Probabilites:" << std::endl;
        for (int c = 0; c < 10; ++c) {
            double prob = probs.at2d(0, c) * 100;
            std::cout << "      " << c << ": ";
            int bar_len = static_cast<int>(prob / 5);
            for (int b = 0; b < bar_len; ++b) std::cout << "#";
            for (int b = bar_len; b < 20; ++b) std::cout << ".";
            std::cout << " " << std::fixed << std::setprecision(1) << prob << "%" << std::endl;
        }
        
        std::cout << "\n  > ";
        if (!std::getline(std::cin, input)) {
            break;  // fin de l'entrée (Ctrl+D / Ctrl+Z)
        }
        
        if (input == "q" || input == "Q") {
            break;
        } else if (input.empty()) {
            // image suivante
            current_idx = (current_idx + 1) % test_loader.size();
        } else {
            // Essayer de parser un numéro
            try {
                size_t idx = std::stoul(input);
                if (idx < test_loader.size()) {
                    current_idx = idx;
                } else {
                    std::cout << "  Index invalide (max: " << test_loader.size() - 1 << ")" << std::endl;
                }
            } catch (...) {
                std::cout << "  Commande non reconnue" << std::endl;
            }
        }
    }
}


void find_errors(Network& net, MNISTLoader& test_loader, int max_errors = 10) {
    std::cout << "\n  Recherche des erreurs de classification..." << std::endl;
    
    int errors_found = 0;
    size_t num_batches = test_loader.num_batches(100);
    
    std::vector<std::tuple<size_t, int, int>> errors;  // (index, vrai, prédit)
    
    for (size_t batch_idx = 0; batch_idx < num_batches && errors_found < max_errors * 2; ++batch_idx) {
        auto [batch_images, batch_labels] = test_loader.get_batch(100, batch_idx);
        std::vector<int> preds = net.predict(batch_images);
        
        for (size_t i = 0; i < batch_labels.size(); ++i) {
            if (preds[i] != batch_labels[i]) {
                errors.push_back({batch_idx * 100 + i, batch_labels[i], preds[i]});
                errors_found++;
            }
        }
    }
    
    std::cout << "\n  Premieres " << std::min((int)errors.size(), max_errors) << " erreurs:" << std::endl;
    
    for (int i = 0; i < std::min((int)errors.size(), max_errors); ++i) {
        auto [idx, true_label, pred_label] = errors[i];
        
        auto [img, _] = test_loader.get_batch(1, idx);
        
        std::cout << "\n  --- Erreur " << (i + 1) << " (image #" << idx << ") ---" << std::endl;
        std::cout << "  Vrai: " << true_label << " | Predit: " << pred_label << std::endl;
        display_digit(img, 0);
    }
}

void print_menu() {
    std::cout << "\n========================================" << std::endl;
    std::cout << "       MENU PRINCIPAL                  " << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "  1. Evaluer sur tout le test set" << std::endl;
    std::cout << "  2. Mode interactif (image par image)" << std::endl;
    std::cout << "  3. Afficher les erreurs de classification" << std::endl;
    std::cout << "  4. Tester sur quelques images" << std::endl;
    std::cout << "  5. Quitter" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "  Choix: ";
}

int main(int argc, char* argv[]) {
    std::string data_dir = DEFAULT_MNIST_PATH;
    std::string weights_file = default_weights_file();
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
            std::cout << "Options:" << std::endl;
            std::cout << "  -d, --data PATH     Chemin vers les donnees MNIST (defaut: " << data_dir << ")" << std::endl;
            std::cout << "  -w, --weights FILE  Fichier de poids (defaut: " << weights_file << ")" << std::endl;
            std::cout << "  -h, --help          Afficher cette aide" << std::endl;
            return 0;
        } else if ((arg == "-d" || arg == "--data") && i + 1 < argc) {
            data_dir = argv[++i];
        } else if ((arg == "-w" || arg == "--weights") && i + 1 < argc) {
            weights_file = argv[++i];
        } else {
            std::cerr << "Option inconnue ou incomplete: " << arg << " (voir --help)" << std::endl;
            return 1;
        }
    }
    
    std::cout << "\n";
    std::cout << "  ____  _   _  _   _       _____         _   \n";
    std::cout << " / ___|| \\ | || \\ | |     |_   _|__  ___| |_ \n";
    std::cout << "| |    |  \\| ||  \\| | _____ | |/ _ \\/ __| __|\n";
    std::cout << "| |___ | |\\  || |\\  ||_____|| |  __/\\__ \\ |_ \n";
    std::cout << " \\____||_| \\_||_| \\_|       |_|\\___||___/\\__|\n";
    std::cout << "\n";
    std::cout << "    Test du modele CNN pre-entraine\n";
    std::cout << "\n";
    
    std::cout << "Chargement des donnees de test..." << std::endl;
    std::cout << "  Chemin: " << data_dir << std::endl;
    
    MNISTLoader test_loader(data_dir, false);  // false = test set
    
    try {
        test_loader.load();
    } catch (const std::exception& e) {
        std::cerr << "\nErreur: " << e.what() << std::endl;
        std::cerr << "\nVerifiez le chemin des donnees MNIST (option -d)." << std::endl;
        return 1;
    }
    
    std::cout << "  " << test_loader.size() << " images de test chargees." << std::endl;
    
    std::cout << "\nChargement du modele..." << std::endl;
    std::cout << "  Fichier: " << weights_file << std::endl;
    
    Network net = create_mnist_cnn();
    
    try {
        net.load(weights_file);
        std::cout << "  Modele charge avec succes!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "\nErreur: " << e.what() << std::endl;
        std::cerr << "\nAssurez-vous d'avoir d'abord entraine le modele avec:" << std::endl;
        std::cerr << "  train_cnn" << std::endl;
        std::cerr << "\nOu specifiez un autre fichier de poids avec -w" << std::endl;
        return 1;
    }
    
    net.summary();
    
    std::string choice;
    
    while (true) {
        print_menu();
        if (!std::getline(std::cin, choice)) {
            break;  // fin de l'entrée (Ctrl+D / Ctrl+Z)
        }
        
        if (choice == "1") {
            std::cout << "\n  Evaluation complete sur " << test_loader.size() << " images..." << std::endl;
            double acc = evaluate_full(net, test_loader);
            std::cout << "\n  ========================================" << std::endl;
            std::cout << "  ACCURACY GLOBALE: " << std::fixed << std::setprecision(2) 
                      << (acc * 100) << "%" << std::endl;
            std::cout << "  ========================================" << std::endl;
            
        } else if (choice == "2") {
            interactive_mode(net, test_loader);
            
        } else if (choice == "3") {
            find_errors(net, test_loader, 10);
            
        } else if (choice == "4") {
            std::cout << "\n  Test sur 20 images aleatoires:" << std::endl;
            auto [imgs, labels] = test_loader.get_random_batch(20);
            std::vector<int> preds = net.predict(imgs);
            
            std::cout << "\n  Vrai:   ";
            for (int i = 0; i < 20; ++i) std::cout << labels[i] << " ";
            std::cout << std::endl;
            
            std::cout << "  Predit: ";
            for (int i = 0; i < 20; ++i) std::cout << preds[i] << " ";
            std::cout << std::endl;
            
            int correct = 0;
            std::cout << "          ";
            for (int i = 0; i < 20; ++i) {
                if (preds[i] == labels[i]) {
                    std::cout << "o ";
                    correct++;
                } else {
                    std::cout << "x ";
                }
            }
            std::cout << std::endl;
            std::cout << "\n  Correct: " << correct << "/20 (" 
                      << (correct * 100 / 20) << "%)" << std::endl;
            
        } else if (choice == "5" || choice == "q" || choice == "Q") {
            std::cout << "\nAu revoir!" << std::endl;
            break;
            
        } else {
            std::cout << "  Choix invalide." << std::endl;
        }
    }
    
    return 0;
}
