import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

# 1. Veriyi yükle
df = pd.read_csv('Social_Network_Ads.csv')

# 2. X ve y'yi ayır (Gereksiz sütunları almıyoruz)
X = df[['Age', 'EstimatedSalary']].values
y = df['Purchased'].values

# 3. Eğitim ve test verisi olarak böl (%75 Train, %25 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

# 4. Feature Scaling (Özellik Ölçeklendirme)
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train) # Sadece eğitim verisi ile fit edilir
X_test_scaled = sc.transform(X_test)       # Test verisi sadece transform edilir (Data leakage'ı önlemek için)

# 5. Modeli kur ve eğit
log_reg = LogisticRegression()
log_reg.fit(X_train_scaled, y_train)

# 6. Test verisi üzerinde tahmin yap
y_pred_log = log_reg.predict(X_test_scaled)

# 7. Metrikleri hesapla ve yazdır
print("--- Logistic Regression Model Sonuçları ---")
print(f"Accuracy (Doğruluk): {accuracy_score(y_test, y_pred_log)}")
print(f"Confusion Matrix (Karmaşıklık Matrisi):\n{confusion_matrix(y_test, y_pred_log)}")
print(f"Precision (Kesinlik): {precision_score(y_test, y_pred_log)}")
print(f"Recall (Duyarlılık): {recall_score(y_test, y_pred_log)}")
print(f"F1-Score: {f1_score(y_test, y_pred_log)}")

def plot_logistic_boundary(X_set, y_set, title):
    """Lojistik regresyon karar sınırlarını çizen yardımcı fonksiyon."""
    # Arka plan için ızgara (meshgrid) oluşturulur
    X1, X2 = np.meshgrid(
        np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.01),
        np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.01)
    )
    
    # Model arka plandaki tüm pikselleri tahmin eder
    Z = log_reg.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape)
    
    # Arka planı kırmızı ve yeşil olarak boyarız
    plt.contourf(X1, X2, Z, alpha=0.5, cmap=ListedColormap(('red', 'green')))
    plt.xlim(X1.min(), X1.max())
    plt.ylim(X2.min(), X2.max())
    
    # Gerçek veri noktalarını (Scatter) grafiğe ekleriz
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
plot_logistic_boundary(X_train_scaled, y_train, 'Logistic Regression - Eğitim Verisi')
plot_logistic_boundary(X_test_scaled, y_test, 'Logistic Regression - Test Verisi')