# Implementação do Mecanismo de Self-Attention

Este repositório contém a implementação do mecanismo de Scaled Dot-Product Attention, conforme descrito no artigo "Attention Is All You Need" [1]. O foco desta implementação é demonstrar a lógica central da transformação das matrizes de Query (Q), Key (K) e Value (V) sem o uso de bibliotecas de alto nível de Deep Learning.

## Estrutura do Projeto

O projeto está organizado da seguinte forma:

- `attention.py`: Contém a implementação da função `self_attention` e da função auxiliar `softmax`.
- `test_attention.py`: Um script de teste para validar a correção da implementação da atenção com um exemplo numérico.
- `README.md`: Este documento, fornecendo informações sobre o projeto.

## Como Executar

Para executar o script de teste e verificar a funcionalidade da implementação, siga os passos abaixo:

1. Navegue até o diretório raiz do projeto.
2. Execute o script `test_attention.py` utilizando o interpretador Python:
   ```bash
   python test_attention.py
   ```

## Exemplo de Input (Exemplo usado no test_attention.py)

```python
X = np.array([
    [1.0, 0.5, 0.2, 0.1],
    [0.1, 0.9, 0.4, 0.2],
    [0.3, 0.2, 0.8, 0.9]
])

Q = X
K = X
V = X
```

## Exemplo de Output

```
--- Testando Self-Attention ---

Pesos de Atenção (o quanto cada palavra olha para a outra):
[[0.4089888  0.2955056  0.2955056 ]
 [0.30924587 0.37209033 0.3186638 ]
 [0.27605483 0.28446195 0.43948321]]

Resultado Final (vetores com contexto):
[[0.52719104 0.52955056 0.43640448 0.36595504]
 [0.44205404 0.55323699 0.46561635 0.39214008]
 [0.43634599 0.48193982 0.52058232 0.48003276]]

Soma das linhas dos pesos (deve ser 1.0):
[1. 1. 1.]
```

## Explicação da Normalização (Scaling Factor)

A normalização pela raiz quadrada da dimensão das chaves (`sqrt(dk)`) é um componente crucial do mecanismo de Scaled Dot-Product Attention. Este fator de escala é aplicado aos scores de atenção antes da função softmax para mitigar o problema de gradientes muito pequenos (vanishing gradients) ou muito grandes (exploding gradients) durante o treinamento de modelos de atenção. Quando os valores de entrada para o softmax são muito grandes, a função pode se tornar muito "rígida", resultando em gradientes extremamente pequenos para a maioria das entradas e um gradiente grande para apenas uma, o que dificulta o aprendizado eficaz do modelo [1]. A divisão por `sqrt(dk)` ajuda a manter a variância dos scores de atenção em uma faixa mais estável, promovendo um treinamento mais robusto.

## Referências

[1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems*, *30*. [https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf](https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)
