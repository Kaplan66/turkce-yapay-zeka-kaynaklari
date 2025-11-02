import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# Titanic veri setini yükleyelim
titanic = sns.load_dataset('titanic')

# Veri ön işleme
# 'deck', 'embark_town', 'alive' gibi gereksiz sütunları ve çok fazla eksik veri içeren 'deck' sütununu kaldıralım
titanic = titanic.drop(['deck', 'embark_town', 'alive', 'who', 'adult_male', 'alone'], axis=1)

# Eksik 'age' değerlerini medyan ile dolduralım
titanic['age'].fillna(titanic['age'].median(), inplace=True)

# Eksik 'embarked' değerlerini en sık görülen değerle dolduralım
titanic['embarked'].fillna(titanic['embarked'].mode()[0], inplace=True)

# Kategorik değişkenleri sayısal değişkenlere dönüştürelim
titanic = pd.get_dummies(titanic, columns=['sex', 'embarked', 'class'], drop_first=True)

# Bağımlı ve bağımsız değişkenleri ayıralım
X = titanic.drop('survived', axis=1)
y = titanic['survived']

# Veriyi eğitim ve test setlerine ayıralım
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Sayısal değişkenleri ölçeklendirelim
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Lojistik regresyon modelini oluşturalım ve eğitelim
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Test seti üzerinde tahmin yapalım
y_pred = model.predict(X_test)

# Modelin performansını değerlendirelim
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print(f"Doğruluk (Accuracy): {accuracy}")
print("Karışıklık Matrisi (Confusion Matrix):")
print(conf_matrix)
print("Sınıflandırma Raporu:")
print(class_report)

# Karışıklık matrisini görselleştirelim
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçek")
plt.title("Titanic Veri Seti - Karışıklık Matrisi")
plt.show()
