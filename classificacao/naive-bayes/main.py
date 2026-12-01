import pandas as pd
import matplotlib.pyplot as plt

from NaiveBayes import NaiveBayes

dados = pd.DataFrame({
    "Clima": ["Ensolarado", "Ensolarado", "Ensolarado", "Chuvoso", "Ensolarado",
              "Ensolarado", "Nublado", "Nublado", "Chuvoso", "Chuvoso"],
    "Humor": ["Feliz", "Feliz", "Triste", "Feliz", "Feliz",
              "Triste", "Feliz", "Triste", "Triste", "Triste"],
    "Passeio": ["Sim", "Sim", "Sim", "Sim", "Nao",
                "Nao", "Nao", "Nao", "Nao", "Nao"]
})

atributos = ["Clima", "Humor"]

X_train = dados[atributos].values.tolist()
y_train = dados["Passeio"].tolist()

modelo = NaiveBayes()
modelo.fit(X_train, y_train)

print("Conjunto de treinamento:")
print(dados)

print()
print("Probabilidades a priori:")
for c in modelo.classes:
    print("P(Passeio =", c, ") =", round(modelo.priori[c], 4))

print()
print("Probabilidades condicionais:")
for j in range(len(atributos)):
    for c in modelo.classes:
        for v in modelo.valores[j]:
            p = modelo.condicional[(j, v, c)]
            print("P(", atributos[j], "=", v, "| Passeio =", c, ") =", round(p, 4))

X_test = [["Ensolarado", "Feliz"], ["Nublado", "Feliz"]]
y_pred = modelo.predict(X_test)

print()
print("Classificacao dos exemplos:")
for i in range(len(X_test)):
    resultado = modelo.probabilidades(X_test[i])
    print(X_test[i][0], "e", X_test[i][1])
    for c in modelo.classes:
        print("   P(Passeio =", c, "| x) proporcional a", round(resultado[c], 4))
    print("   Classe predita:", y_pred[i])

for i in range(len(X_test)):
    resultado = modelo.probabilidades(X_test[i])

    alturas = []
    for c in modelo.classes:
        alturas.append(resultado[c])

    plt.subplot(1, len(X_test), i + 1)
    plt.bar(modelo.classes, alturas)
    plt.title(X_test[i][0] + ", " + X_test[i][1])
    plt.xlabel("Passeio")
    plt.ylabel("Probabilidade")

plt.tight_layout()
plt.savefig("naive_bayes.png")
plt.show()
