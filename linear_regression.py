import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Örnek veri seti oluşturalım
np.random.seed(0)
X = np.random.rand(100, 1) * 10
y = 2 * X + 1 + np.random.randn(100, 1) * 2

# Veri setini eğitim ve test olarak ayıralım
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Lineer regresyon modelini oluşturalım ve eğitelim
model = LinearRegression()
model.fit(X_train, y_train)

# Test seti üzerinde tahmin yapalım
y_pred = model.predict(X_test)

# Modelin performansını değerlendirelim
mse = mean_squared_error(y_test, y_pred)
print(f"Ortalama Kare Hata (Mean Squared Error): {mse}")

# Sonuçları görselleştirelim
plt.scatter(X_test, y_test, color='black', label='Gerçek Değerler')
plt.plot(X_test, y_pred, color='blue', linewidth=3, label='Tahmin Edilen Değerler')
plt.xlabel("Bağımsız Değişken (X)")
plt.ylabel("Bağımlı Değişken (y)")
plt.title("Doğrusal Regresyon Modeli")
plt.legend()
plt.show()
