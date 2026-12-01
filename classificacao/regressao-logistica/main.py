import matplotlib.pyplot as plt

from RegressaoLogistica import RegressaoLogistica

X_train = [[2], [4], [6], [8]]
y_train = [0, 0, 1, 1]

modelo = RegressaoLogistica(eta=0.5, max_iter=20000, tol=0.00000001)
modelo.fit(X_train, y_train)

beta0 = modelo.beta[0]
beta1 = modelo.beta[1]

print("beta0 =", beta0)
print("beta1 =", beta1)

y_pred = modelo.predict(X_train)
print("Classes preditas:", y_pred)

x_pontos = [2, 4, 6, 8]

x_grafico = []
y_grafico = []
x = 0.0
while x <= 10.0:
    z = beta0 + beta1 * x
    p = modelo.sigmoide(z)
    x_grafico.append(x)
    y_grafico.append(p)
    x = x + 0.1

plt.plot(x_grafico, y_grafico)
plt.scatter(x_pontos, y_train)
plt.xlabel("x")
plt.ylabel("P(Y = 1 | x)")
plt.title("Regressão Logística")
plt.show()
