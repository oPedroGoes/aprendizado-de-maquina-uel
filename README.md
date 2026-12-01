# Aprendizado de Máquina – UEL

Trabalhos da disciplina Aprendizado de Máquina do curso de Ciência da Computação da UEL (2026).

## Trabalhos

| Arquivo | Tema | O que faz | Dataset | Principais métricas |
|---|---|---|---|---|
| [`classificacao/knn/knn-sklearn.ipynb`](classificacao/knn/knn-sklearn.ipynb) | k-NN | Classificação com k-NN do scikit-learn (pipeline com padronização). Compara votação uniforme e ponderada pela distância, distâncias Euclidiana e Manhattan, e varia k de 1 a 30 | Iris (150 amostras, 4 atributos; 80% treino e 20% teste) | Acurácia no teste com k=3: 0,9333; 0,9667 com pesos por distância; 0,9667 com Manhattan |
| [`classificacao/knn/knn-implementacao-propria.ipynb`](classificacao/knn/knn-implementacao-propria.ipynb) e [`kNN.py`](classificacao/knn/kNN.py) | k-NN do zero | Classe `kNN` em NumPy com quatro distâncias (Euclidiana, Manhattan, Chebyshev e Minkowski), votação uniforme ou ponderada e padronização z-score própria. O scikit-learn só carrega a base e divide treino e teste | Iris | Acurácia no teste com k=3: 0,9333 (Euclidiana) e 0,9667 (Manhattan); 2 erros em 30 exemplos (virginica classificada como versicolor). O melhor k de cada métrica é escolhido no próprio conjunto de teste |
| [`classificacao/regressao-logistica/`](classificacao/regressao-logistica) | Regressão Logística | Classe `RegressaoLogistica` em Python puro, treinada por gradiente descendente, com a sigmoide e a classificação por limiar 0,5 | 4 pontos definidos no próprio código | Coeficientes β0 e β1 e classes preditas; gráfico da curva sigmoide |
| [`classificacao/naive-bayes/`](classificacao/naive-bayes) | Naive Bayes | Classe `NaiveBayes` em Python puro, para atributos categóricos, com probabilidades a priori e condicionais | Tabela de 10 exemplos (Clima, Humor e Passeio) definida no código | Probabilidades a priori e condicionais, classe predita e gráfico de barras |
| [`classificacao/medidas-avaliacao/medidas-avaliacao.ipynb`](classificacao/medidas-avaliacao/medidas-avaliacao.ipynb) | Métricas de avaliação | Implementa do zero matriz de confusão, acurácia, precisão, recall, F1, curva ROC e AUC. Compara k-NN (k=5), Regressão Logística e Naive Bayes do scikit-learn, com a classe maligno como positiva | Breast Cancer Wisconsin (569 amostras, 30 atributos; 70% treino e 30% teste) | Acurácia: 0,9649 (k-NN), 0,9708 (Regressão Logística) e 0,9357 (Naive Bayes). Recall: 0,9062, 0,9375 e 0,8750. AUC: 0,9882, 0,9975 e 0,9933 |
| [`regressao/regressao-linear-multipla.ipynb`](regressao/regressao-linear-multipla.ipynb) | Regressão linear múltipla | Mínimos quadrados em forma matricial (inversa de XᵀX), conferidos com `np.linalg.lstsq` | 8 pedidos de entrega definidos no notebook (tempo de entrega em função de distância, número de itens e pedidos em preparo) | Coeficientes b0 = 9,6305, b1 = 2,5751, b2 = 1,0162 e b3 = 0,5651; previsões para novos pedidos; resultado idêntico ao do `lstsq` |
| [`agrupamento/kmeans.py`](agrupamento/kmeans.py) | k-means | Classe `KMeans` em NumPy (k=3, semente 42), com atribuição aos centroides, atualização e critério de parada por tolerância | 8 clientes definidos no código (IMC e frequência) | Rótulos de cluster, centroides finais e gráfico dos agrupamentos |

Observações:

- Regressão Logística, Naive Bayes e k-means são scripts `.py` (cada pasta tem um `main.py` ou o próprio script), e não notebooks.
- `classificacao/medidas-avaliacao/medidas_avaliacao.py` é um rascunho incompleto, que não executa; o trabalho completo está no notebook da mesma pasta.

## Estudos teóricos

Perceptron, MLP, árvores de decisão (ID3 e C4.5) e pré-processamento de dados, estudados de forma conceitual, sem código neste repositório.

## Como rodar

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

No Windows, ative o ambiente com `.venv\Scripts\activate`.

Para rodar os scripts, entre na pasta de cada um, por exemplo:

```
cd classificacao/naive-bayes
python main.py
```

## Tecnologias

Python, NumPy, pandas, Matplotlib, scikit-learn e Jupyter.

---

Trabalhos acadêmicos desenvolvidos com apoio de ferramentas de IA, revisados e compreendidos por mim.
