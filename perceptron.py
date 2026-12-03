import random

class Perceptron:
    def __init__(self, num_inputs, learning_rate=0.1):
        # inicializa pesos aleatórios entre -1 e 1
        self.weights = [random.uniform(-1, 1) for _ in range(num_inputs)]
        self.bias = random.uniform(-1, 1)
        self.learning_rate = learning_rate

    def activation(self, z):
        # degrau: 1 se >= 0, senão 0
        return 1 if z >= 0 else 0

    def predict(self, inputs):
        # produto escalar: (x1*w1 + x2*w2...) + bias
        summation = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return self.activation(summation)

    def train_epoch(self, training_data):
        errors_in_epoch = 0
        for inputs, label in training_data:
            prediction = self.predict(inputs)
            error = label - prediction

            if error != 0:
                # atualiza pesos: w_novo = w_velho + (taxa * erro * entrada)
                for i in range(len(self.weights)):
                    self.weights[i] += self.learning_rate * error * inputs[i]

                # atualiza bias
                self.bias += self.learning_rate * error
                errors_in_epoch += 1

        return errors_in_epoch

    def train(self, training_data, max_epochs):
        history = []
        for epoch in range(max_epochs):
            errors = self.train_epoch(training_data)
            history.append(errors)
            if errors == 0: # convergiu
                break
        return epoch + 1, history