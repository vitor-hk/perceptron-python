from flask import Flask, render_template, request, jsonify
from perceptron import Perceptron
import random

app = Flask(__name__, template_folder='.')

# estado global
perceptron_model = None
dataset = []   # formato matemático para o treino
dataset_visual = [] # formato com IDs para a tabela
test_set = []

def generate_synthetic_data(n=120):
    """
    Gera dados sintéticos (x1, x2, x3).
    Regra secreta: Se soma > 1.5 -> Classe 1.
    """
    data = []
    for i in range(n):
        x1 = round(random.random(), 2)
        x2 = round(random.random(), 2)
        x3 = round(random.random(), 2)

        label = 1 if (x1 + x2 + x3) > 1.5 else 0

        # cria objeto para visualização e treino
        data.append({
            "id": f"Amostra {i+1}",
            "inputs": [x1, x2, x3],
            "label": label
        })
    return data

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/setup', methods=['POST'])
def setup():
    global perceptron_model, dataset, dataset_visual, test_set

    lr = float(request.json.get('learning_rate', 0.1))

    # inicializa Perceptron (3 entradas)
    perceptron_model = Perceptron(num_inputs=3, learning_rate=lr)

    # gera 115 dados (100 treino, 15 teste)
    full_data = generate_synthetic_data(115)

    # separa visualização
    dataset_visual = full_data[:100]
    test_visual = full_data[100:]

    # prepara formato para o perceptron treinar: ([x,y,z], label)
    dataset = [(d['inputs'], d['label']) for d in dataset_visual]
    test_set = [(d['inputs'], d['label']) for d in test_visual]

    return jsonify({
        "status": "Iniciado",
        "weights": perceptron_model.weights,
        "bias": perceptron_model.bias,
        "dataset_preview": dataset_visual # Envia dados para preencher a tabela
    })

@app.route('/train', methods=['POST'])
def train():
    global perceptron_model, dataset
    if not perceptron_model: return jsonify({"error": "Configure primeiro!"})

    epochs = int(request.json.get('epochs', 1))
    run_converge = request.json.get('converge', False)

    # limite de segurança de 5000 épocas se for rodar até convergir
    limit = 5000 if run_converge else epochs

    total_epochs, history = perceptron_model.train(dataset, limit)

    return jsonify({
        "epochs_run": total_epochs,
        "final_weights": perceptron_model.weights,
        "final_bias": perceptron_model.bias,
        "errors": history
    })

@app.route('/test', methods=['POST'])
def test():
    global perceptron_model, test_set
    if not perceptron_model: return jsonify({"error": "Treine primeiro!"})

    correct = 0
    results = []

    # Pega 10 casos de teste
    subset = test_set[:10]

    for inputs, label in subset:
        pred = perceptron_model.predict(inputs)
        is_correct = (pred == label)
        if is_correct: correct += 1
        results.append({
            "inputs": inputs,
            "expected": label,
            "predicted": pred,
            "correct": is_correct
        })

    return jsonify({
        "accuracy": (correct/len(subset))*100,
        "details": results
    })

if __name__ == '__main__':
    app.run(debug=True)