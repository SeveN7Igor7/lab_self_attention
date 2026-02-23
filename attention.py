import numpy as np

# Função para calcular o softmax
def softmax(x):
    # Subtrai o max para não dar erro de overflow
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Função principal do laboratório
def self_attention(Q, K, V):
    # Pega a dimensão dk para o scaling
    dk = K.shape[-1]
    
    # 1. Produto escalar entre Q e K transposto
    scores = np.matmul(Q, K.T)
    
    # 2. Scaling (dividir pela raiz de dk)
    scaled_scores = scores / np.sqrt(dk)
    
    # 3. Softmax para pegar os pesos
    weights = softmax(scaled_scores)
    
    # 4. Multiplica pelos valores V
    output = np.matmul(weights, V)
    
    return output, weights
