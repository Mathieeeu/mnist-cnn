# dectecter OS
ifeq ($(OS),Windows_NT)
    EXE_EXT = .exe
    RM = del /Q /F
else
    EXE_EXT =
    RM = rm -f
endif

# compilateur
CXX = g++
CXXFLAGS = -std=c++17 -O3

# noms executables
TRAIN_EXE = train_cnn$(EXE_EXT)
PREDICT_EXE = predict$(EXE_EXT)
CUSTOM_PREDICT_EXE = predict_custom$(EXE_EXT)

# cible par défaut (compile main.cpp et predict.cpp)
.PHONY: all
all: train predict

# compilation du programme d'entrainement
.PHONY: train
train: $(TRAIN_EXE)

$(TRAIN_EXE): main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# compilation du prog de predctiion
.PHONY: predict
predict: $(PREDICT_EXE)

$(PREDICT_EXE): predict.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# Compilation de simple_predict
.PHONY: custom
custom: $(CUSTOM_PREDICT_EXE)

$(CUSTOM_PREDICT_EXE): predict_custom.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# nettoyage
.PHONY: clean
clean:
	$(RM) $(TRAIN_EXE) $(PREDICT_EXE) $(CUSTOM_PREDICT_EXE)