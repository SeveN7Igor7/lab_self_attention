import numpy as np
from attention import self_attention

print("--- Testando Self-Attention ---")

# Criando dados de exemplo (3 palavras, cada uma com 4 números)
# X seria a nossa frase de entrada
X = np.array([
    [1.0, 0.5, 0.2, 0.1], # Palavra 1
    [0.1, 0.9, 0.4, 0.2], # Palavra 2
    [0.3, 0.2, 0.8, 0.9]  # Palavra 3
])

# No self-attention simples, Q, K e V podem ser o próprio X
# ou projeções lineares. Vamos usar X direto para testar a lógica.
Q = X
K = X
V = X

resultado, pesos = self_attention(Q, K, V)

print("\nPesos de Atenção (o quanto cada palavra olha para a outra):")
print(pesos)

print("\nResultado Final (vetores com contexto):")
print(resultado)

# Verificando se a soma das linhas dá 1 
print("\nSoma das linhas dos pesos (deve ser 1.0):")
print(pesos.sum(axis=1))
