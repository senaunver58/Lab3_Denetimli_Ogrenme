import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

# 1-4 Adımları (Veri hazırlığı Logistic Regression ile birebir aynı)
df = pd.read_csv(r'Social_Network_Ads.csv')
X = df[['Age', 'EstimatedSalary']].values
y = df['Purchased'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

# 5. Modeli kur ve eğit
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)

# 6. Tahmin yap (Sürekli değerler döndürür)
y_pred_lin_cont = lin_reg.predict(X_test_scaled)

# 7. 0.5 Eşik değeri (Threshold) kullanarak sınıflara çevir
# Eğer tahmin edilen değer >= 0.5 ise 1 (Satın aldı), değilse 0 (Almadı)
y_pred_lin = (y_pred_lin_cont >= 0.5).astype(int)

# 8. Metrikleri hesapla ve yazdır
print("--- Linear Regression Model Sonuçları ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lin)}")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred_lin)}")
print(f"Precision: {precision_score(y_test, y_pred_lin)}")
print(f"Recall: {recall_score(y_test, y_pred_lin)}")
print(f"F1-Score: {f1_score(y_test, y_pred_lin)}")

def plot_linear_boundary(X_set, y_set, title):
    """Lineer regresyon karar sınırlarını (eşik değeri ile) çizen yardımcı fonksiyon."""
    X1, X2 = np.meshgrid(
        np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
        np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01)
    )
    
    # Piksellerin tahminini alıp anında 0.5 eşiğine göre dönüştürüyoruz
    grid_points = np.array([X1.ravel(), X2.ravel()]).T
    Z = (lin_reg.predict(grid_points) >= 0.5).astype(int)
    Z = Z.reshape(X1.shape)
    
    plt.contourf(X1, X2, Z, alpha=0.5, cmap=ListedColormap(('red', 'green')))
    plt.xlim(X1.min(), X1.max())
    plt.ylim(X2.min(), X2.max())
    
    colors = ListedColormap(('red', 'green'))
    for i, j in enumerate(np.unique(y_set)):
        plt.scatter(
            X_set[y_set == j, 0], X_set[y_set == j, 1],
            color=colors(i), label=j, edgecolors='k', s=40
        )
        
    plt.title(title)
    plt.xlabel('Yaş (Standartlaştırılmış)')
    plt.ylabel('Maaş (Standartlaştırılmış)')
    plt.legend(title="Satın Aldı mı?")
    plt.show()

# Eğitim ve Test grafikleri çizdirilir
plot_linear_boundary(X_train_scaled, y_train, 'Linear Reg. - Eğitim Verisi (Eşik: 0.5)')
plot_linear_boundary(X_test_scaled, y_test, 'Linear Reg. - Test Verisi (Eşik: 0.5)')