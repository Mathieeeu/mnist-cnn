#include "include/tensor.hpp"
#include "include/network.hpp"
#include "include/loss.hpp"
#include "include/optimizer.hpp"
#include "include/mnist_loader.hpp"
#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// chemin par défault vers les données mnist
#ifdef _WIN32
const std::string DEFAULT_MNIST_PATH = "D:/data/mnist/MNIST/raw";
#else
const std::string DEFAULT_MNIST_PATH = "./data";
#endif

void display_digit(const Tensor& images, size_t idx, int label) {
    const char* shades = " .:-=+*#%@";
    
    std::cout << "Label: " << label << std::endl;
    for (size_t h = 0; h < 28; ++h) {
        for (size_t w = 0; w < 28; ++w) {
            double val = images.at4d(idx, 0, h, w);
            int shade_idx = static_cast<int>(val * 9);
            shade_idx = std::min(9, std::max(0, shade_idx));
            std::cout << shades[shade_idx];
        }
        std::cout << std::endl;
    }
}

double evaluate_accuracy(Network& net, MNISTLoader& test_loader, size_t batch_size = 100) {
    size_t total = test_loader.size();
    size_t num_batches = test_loader.num_batches(batch_size);
    int correct = 0;
    
    for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
        auto [batch_images, batch_labels] = test_loader.get_batch(batch_size, batch_idx);
        std::vector<int> preds = net.predict(batch_images);
        
        for (size_t i = 0; i < batch_labels.size(); ++i) {
            if (preds[i] == batch_labels[i]) {
                correct++;
            }
        }
    }
    
    return static_cast<double>(correct) / total;
}

// retourne false si les données n'ont pas pu être chargées
bool train_mnist(const std::string& data_dir) {
    std::cout << "\n";
    std::cout << "  ____  _   _  _   _       __  __  _   _  ___   ____  _____ \n";
    std::cout << " / ___|| \\ | || \\ | |     |  \\/  || \\ | ||_ _| / ___||_   _|\n";
    std::cout << "| |    |  \\| ||  \\| |     | |\\/| ||  \\| | | |  \\___ \\  | |  \n";
    std::cout << "| |___ | |\\  || |\\  |     | |  | || |\\  | | |   ___) | | |  \n";
    std::cout << " \\____||_| \\_||_| \\_|     |_|  |_||_| \\_||___| |____/  |_|  \n";
    std::cout << "\n";
    
    std::cout << "========================================" << std::endl;
    std::cout << "    ENTRAINEMENT CNN SUR MNIST          " << std::endl;
    std::cout << "========================================" << std::endl;
    
    std::cout << "\nDonnees: " << data_dir << std::endl;
    
    std::cout << "\n--- Chargement des donnees d'entrainement ---" << std::endl;
    MNISTLoader train_loader(data_dir, true);  // true = train
    
    try {
        train_loader.load();
    } catch (const std::exception& e) {
        std::cerr << "\nErreur: " << e.what() << std::endl;
        std::cerr << "\nVerifiez que les fichiers suivants existent dans:" << std::endl;
        std::cerr << "  " << data_dir << std::endl;
        std::cerr << "  - train-images-idx3-ubyte" << std::endl;
        std::cerr << "  - train-labels-idx1-ubyte" << std::endl;
        std::cerr << "  - t10k-images-idx3-ubyte" << std::endl;
        std::cerr << "  - t10k-labels-idx1-ubyte" << std::endl;
        std::cerr << "\nOu indiquez le bon dossier: train_cnn [chemin_mnist]" << std::endl;
        return false;
    }
    
    std::cout << "\n--- Chargement des donnees de test ---" << std::endl;
    MNISTLoader test_loader(data_dir, false);  // false = test
    
    try {
        test_loader.load();
    } catch (const std::exception& e) {
        std::cerr << "Erreur: " << e.what() << std::endl;
        return false;
    }
    
    std::cout << "\nDonnees chargees:" << std::endl;
    std::cout << "  Train: " << train_loader.size() << " images" << std::endl;
    std::cout << "  Test:  " << test_loader.size() << " images" << std::endl;
    
    std::cout << "\n--- Exemples d'images ---" << std::endl;
    auto [sample_imgs, sample_labels] = train_loader.get_batch(3, 0);
    for (size_t i = 0; i < 3; ++i) {
        std::cout << "\nImage " << i << ":" << std::endl;
        display_digit(sample_imgs, i, sample_labels[i]);
    }
    
    std::cout << "\n--- Creation du reseau CNN ---" << std::endl;
    Network net = create_mnist_cnn();
    net.summary();
    
    Adam optimizer(0.001);
    CrossEntropyLoss loss_fn;

    // ========================================
    // hyperparamètres d'entraînement
    const size_t batch_size = 64;
    const int num_epochs = 5;
    const int update_progress_every = 10;
    // ========================================
    
    std::cout << "\n--- Parametres d'entrainement ---" << std::endl;
    std::cout << "  Batch size: " << batch_size << std::endl;
    std::cout << "  Epochs: " << num_epochs << std::endl;
    std::cout << "  Optimizer: Adam (lr=0.001)" << std::endl;
    std::cout << "  Loss: Cross-Entropy" << std::endl;
    
    // dossier de sauvegarde créé avant l'entrainement, pour ne pas échouer après des heures de calcul
    const std::string weights_file = "models/mnist_cnn_weights.bin";
    std::filesystem::create_directories("models");
    
    std::cout << "\n--- Debut de l'entrainement ---" << std::endl;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    for (int epoch = 0; epoch < num_epochs; ++epoch) {
        auto epoch_start = std::chrono::high_resolution_clock::now();

        train_loader.shuffle();
        
        double epoch_loss = 0.0;
        size_t num_batches = train_loader.num_batches(batch_size);

        std::cout << "\r  Epoch " << (epoch + 1) << "/" << num_epochs
                  << " [";
        for (int i = 0; i < 50; ++i) {
            std::cout << " ";
        }
        std::cout << "] 0/" << num_batches << std::flush;
        
        for (size_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
            auto [batch_images, batch_labels] = train_loader.get_batch(batch_size, batch_idx);
            
            double loss = net.train_step(batch_images, batch_labels, loss_fn, optimizer);
            epoch_loss += loss;
            
            if ((batch_idx + 1) % update_progress_every == 0 || batch_idx == num_batches - 1) {
                int progress = static_cast<int>((batch_idx + 1) * 50 / num_batches);
                std::cout << "\r  Epoch " << (epoch + 1) << "/" << num_epochs 
                          << " [";
                for (int i = 0; i < 50; ++i) {
                    std::cout << (i < progress ? "=" : (i == progress ? ">" : " "));
                }
                std::cout << "] " << (batch_idx + 1) << "/" << num_batches
                          << " - loss: " << std::fixed << std::setprecision(4) 
                          << (epoch_loss / (batch_idx + 1)) << std::flush;
            }
        }
        
        double test_acc = evaluate_accuracy(net, test_loader, 100);
        
        auto epoch_end = std::chrono::high_resolution_clock::now();
        auto epoch_time = std::chrono::duration_cast<std::chrono::seconds>(epoch_end - epoch_start);
        
        std::cout << " - test_acc: " << std::setprecision(2) << (test_acc * 100) << "%"
                  << " - " << epoch_time.count() << "s" << std::endl;
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto total_time = std::chrono::duration_cast<std::chrono::seconds>(end_time - start_time);
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "            RESULTATS                   " << std::endl;
    std::cout << "========================================" << std::endl;
    
    double final_acc = evaluate_accuracy(net, test_loader, 100);
    
    std::cout << "Test accuracy : " << std::fixed << std::setprecision(2) 
              << (final_acc * 100) << "%" << std::endl;
    std::cout << "Training time : " << total_time.count() << " sec" << std::endl;
    
    // sauvegarde du modèle
    net.save(weights_file);
    std::cout << "\nModel saved as " << weights_file << std::endl;
    
    std::cout << "\n--- Examples of predictions ---" << std::endl;
    auto [test_imgs, test_labels] = test_loader.get_batch(10, 0);
    std::vector<int> predictions = net.predict(test_imgs);
    
    std::cout << "True label:  ";
    for (int i = 0; i < 10; ++i) std::cout << test_labels[i] << " ";
    std::cout << std::endl;
    
    std::cout << "Prediction:  ";
    for (int i = 0; i < 10; ++i) std::cout << predictions[i] << " ";
    std::cout << std::endl;
    
    int correct = 0;
    for (int i = 0; i < 10; ++i) {
        if (test_labels[i] == predictions[i]) correct++;
    }
    std::cout << "Correct: " << correct << "/10" << std::endl;
    
    std::cout << "\n--- Exemple d'image ---" << std::endl;
    display_digit(test_imgs, 0, test_labels[0]);
    std::cout << "Prediction du reseau: " << predictions[0] << std::endl;
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "         ENTRAINEMENT TERMINE          " << std::endl;
    std::cout << "========================================" << std::endl;
    
    return true;
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [chemin_mnist]" << std::endl;
    std::cout << std::endl;
    std::cout << "Si aucun chemin n'est specifie, utilise le chemin par defaut:" << std::endl;
    std::cout << "  " << DEFAULT_MNIST_PATH << std::endl;
    std::cout << std::endl;
    std::cout << "Le dossier doit contenir:" << std::endl;
    std::cout << "  - train-images-idx3-ubyte" << std::endl;
    std::cout << "  - train-labels-idx1-ubyte" << std::endl;
    std::cout << "  - t10k-images-idx3-ubyte" << std::endl;
    std::cout << "  - t10k-labels-idx1-ubyte" << std::endl;
}

int main(int argc, char* argv[]) {
    std::string data_dir;
    
    if (argc > 1) {
        std::string arg = argv[1];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        data_dir = arg;
    } else {
        data_dir = DEFAULT_MNIST_PATH;
    }
    
    try {
        return train_mnist(data_dir) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "\nErreur: " << e.what() << std::endl;
        return 1;
    }
}
