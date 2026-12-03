# Perceptron em Python Puro com Dashboard Interativo

Implementação do algoritmo **Perceptron Simples** do zero em Python puro — sem bibliotecas de Machine Learning como Scikit-learn, NumPy ou Pandas — acompanhada de uma interface web em tempo real para visualização do treinamento, ajuste de hiperparâmetros e acompanhamento da convergência.

Projeto desenvolvido para a disciplina de **Inteligência Artificial** do Bacharelado em Ciência da Computação (FURB).

## Funcionalidades

- **Motor matemático do zero (`perceptron.py`):** inicialização de pesos aleatórios, função de ativação degrau (*Step Function*) e atualização supervisionada pela Regra Delta.
- **Controles de treinamento:** ajuste dinâmico da taxa de aprendizado ($\eta$) e execução passo a passo (**+1 Época**, **+100 Épocas** ou **Convergir**).
- **Monitoramento em tempo real:** cards exibindo os valores atualizados de $w_1$, $w_2$, $w_3$ e viés (*bias*) a cada época.
- **Gráfico de convergência:** visualização da queda do número de erros ao longo das épocas com Chart.js.

## Tecnologias Utilizadas

- **Back-end e lógica matemática:** Python 3 e Flask
- **Front-end:** HTML5, CSS3 (Dark Mode responsivo) e JavaScript
- **Visualização de dados:** Chart.js

## Modelo Matemático e Dataset

O neurônio calcula a soma ponderada das entradas com o viés:

$$z = \sum (x_i \cdot w_i) + b$$

A saída utiliza a **Função Degrau**: retorna `1` se $z \ge 0$ e `0` caso contrário. Quando há erro de predição, os parâmetros são atualizados pela **Regra Delta**:

$$w_{\text{novo}} = w_{\text{atual}} + (\eta \cdot \text{erro} \cdot x_i)$$
$$b_{\text{novo}} = b_{\text{atual}} + (\eta \cdot \text{erro})$$

Os dados são gerados sinteticamente de forma linearmente separável:
- **Entradas:** 3 variáveis $(x_1, x_2, x_3)$ aleatórias entre `0` e `1`.
- **Regra oculta:** classe `1` se $(x_1 + x_2 + x_3) > 1.5$; caso contrário, classe `0`.
- **Divisão:** 100 registros para treinamento e conjunto separado para validação com dados inéditos.

## Principais Resultados

- **Taxa de aprendizado moderada (`0.01` a `0.1`):** convergência estável até erro zero.
- **Taxa de aprendizado alta (`> 1.0`):** oscilações no gráfico de erro e maior instabilidade nos pesos.
- **Generalização:** acurácia típica de **100%** (ou próxima disso) no conjunto de testes inédito após a convergência.

> A documentação completa da análise está disponível em [`Relatório.pdf`](./Relatório.pdf).

## Como Executar Localmente

1. Clone o repositório e acesse a pasta:
   ```bash
   git clone [https://github.com/SEU_USUARIO/perceptron-python-puro.git](https://github.com/SEU_USUARIO/perceptron-python-puro.git)
   cd perceptron-python-puro
   ```

2. Crie e ative um ambiente virtual:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # macOS/Linux
   # No Windows: venv\Scripts\activate
   ```

3. Instale as dependências e inicie o servidor:
   ```bash
   pip install -r requirements.txt
   python app.py
   ```

4. Acesse no navegador: `http://127.0.0.1:5000`

## Autores

- **Vitor Hugo Koehler**
- **Daniel Loes**
- **Vitor Silva**