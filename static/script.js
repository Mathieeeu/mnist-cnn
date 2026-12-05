const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const predictionsDiv = document.getElementById('predictions');

let isDrawing = false;
let predictionInterval = null;

const DISPLAY_SIZE = 280;
const GRID_SIZE = 28;
const CELL_SIZE = DISPLAY_SIZE / GRID_SIZE;

// init canvas
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, DISPLAY_SIZE, DISPLAY_SIZE);
ctx.lineCap = 'round';
ctx.lineJoin = 'round';

// lignes de prédictions
for (let i = 0; i < 10; i++) {
    const row = document.createElement('div');
    row.className = 'pred-row';
    row.innerHTML = `
        <div class="pred-label">Classe ${i}</div>
        <div class="pred-bar-bg">
            <div class="pred-bar" id="bar-${i}" style="width: 0%"></div>
        </div>
        <div class="pred-value" id="val-${i}">0%</div>
    `;
    predictionsDiv.appendChild(row);
}

// event listeners pour le dessinage
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

function startDrawing(e) {
    isDrawing = true;
    draw(e);
}

function stopDrawing() {
    isDrawing = false;
    ctx.beginPath();
}

function draw(e) {
    if (!isDrawing) return;
    
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    ctx.strokeStyle = 'black';
    ctx.lineWidth = 20;
    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
}

function clearCanvas() {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, DISPLAY_SIZE, DISPLAY_SIZE);
    updatePredictions([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
}

function getCanvasMatrix() {
    const imageData = ctx.getImageData(0, 0, DISPLAY_SIZE, DISPLAY_SIZE);
    const matrix = [];
    
    for (let row = 0; row < GRID_SIZE; row++) {
        const matrixRow = [];
        for (let col = 0; col < GRID_SIZE; col++) {
            let sum = 0;
            let count = 0;
            
            for (let dy = 0; dy < CELL_SIZE; dy++) {
                for (let dx = 0; dx < CELL_SIZE; dx++) {
                    const y = Math.floor(row * CELL_SIZE + dy);
                    const x = Math.floor(col * CELL_SIZE + dx);
                    const idx = (y * DISPLAY_SIZE + x) * 4;
                    
                    const r = imageData.data[idx];
                    const g = imageData.data[idx + 1];
                    const b = imageData.data[idx + 2];
                    const gray = (r + g + b) / 3;
                    
                    sum += (255 - gray) / 255;
                    count++;
                }
            }
            
            matrixRow.push(sum / count);
        }
        matrix.push(matrixRow);
    }
    
    return matrix;
}

async function predict() {
    const matrix = getCanvasMatrix();
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ matrix: matrix })
        });
        
        const data = await response.json();
        
        if (data.success) {
            updatePredictions(data.probabilities);
        }
    } catch (error) {
        console.error('Error:', error);
    }
}

function updatePredictions(probabilities) {
    for (let i = 0; i < 10; i++) {
        const prob = probabilities[i] * 100;
        const bar = document.getElementById(`bar-${i}`);
        const val = document.getElementById(`val-${i}`);
        
        bar.style.width = prob + '%';
        val.textContent = prob.toFixed(1) + '%';
    }
}


predictionInterval = setInterval(predict, 1000);