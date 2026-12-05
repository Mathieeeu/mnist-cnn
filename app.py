from flask import Flask, render_template, request, jsonify
import subprocess
import os
import re

app = Flask(__name__)

WEIGHTS_FILE = "models/mnist_cnn_weights_202512100131.bin"
DATA_FILE = "data/custom_digit.txt"
PREDICT_EXE = "./predict_custom"  # ou "predict_custom.exe" sur Windows

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        matrix = data.get('matrix', [])
        
        if len(matrix) != 28 or any(len(row) != 28 for row in matrix):
            return jsonify({'error': 'Invalid matrix size'}), 400
        
        os.makedirs('data', exist_ok=True)
        
        with open(DATA_FILE, 'w') as f:
            for row in matrix:
                f.write(' '.join(f"{val:.1f}" for val in row) + '\n')
        
        cmd = [PREDICT_EXE, WEIGHTS_FILE, DATA_FILE]
        # print(f"Executing command: {' '.join(cmd)}")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode != 0:
            print(f"Error executing prediction: {result.stderr}")
            return jsonify({'error': f'Prediction failed: {result.stderr}'}), 500
        
        output = result.stdout
        probabilities = parse_probabilities(output)
        
        if probabilities is None:
            return jsonify({'error': 'Could not parse probabilities'}), 500
        
        return jsonify({
            'success': True,
            'probabilities': probabilities
        })
        
    except subprocess.TimeoutExpired:
        return jsonify({'error': 'Prediction timeout'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def parse_probabilities(output):
    """
    Parse la sortie de predict_custom pour extraire les probabilités.
    Cherche la ligne contenant le vecteur de probabilités.
    """
    try:
        match = re.search(r'Vecteur:\s*\[([\d.,\s]+)\]', output)
        if match:
            values_str = match.group(1)
            values = [float(x.strip()) for x in values_str.split(',')]
            if len(values) == 10:
                return values
        
        probabilities = []
        for i in range(10):
            pattern = rf'Classe {i}:\s*([\d.]+)'
            match = re.search(pattern, output)
            if match:
                probabilities.append(float(match.group(1)))
        
        if len(probabilities) == 10:
            return probabilities
        
        return None
        
    except Exception as e:
        print(f"Error parsing probabilities: {e}")
        return None

if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    print("=" * 50)
    print("Flask Server Starting")
    print("=" * 50)
    print(f"Weights file: {WEIGHTS_FILE}")
    print(f"Data file: {DATA_FILE}")
    print(f"Predict executable: {PREDICT_EXE}")
    print("=" * 50)
    print("Open your browser at: http://localhost:5100")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5100)
