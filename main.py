# ============================================================
# SENTIMENT ANALYSIS - 3 MODEL KARŞILAŞTIRMASI
# Dataset: winvoker/turkish-sentiment-analysis-dataset
# ============================================================

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Dataset yükle 
print("Dataset yükleniyor...")
dataset = load_dataset("winvoker/turkish-sentiment-analysis-dataset")

#  2. Veriyi küçültme
data = dataset["train"].select(range(15000))

#  3. Text ve label ayır 
texts = [x["text"] for x in data]
labels = [x["label"] for x in data]

#  4. Label'ları sayıya çevir 
label_map = {"Negative": 0, "Notr": 1, "Positive": 2}
labels = [label_map[l] for l in labels]

#  5. Train / Test ayır (%80 train, %20 test) 
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

#  6. TF-IDF (metni sayıya çevirir) 
print("TF-IDF uygulanıyor...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ============================================================
# MODEL 1: Logistic Regression
# ============================================================
print("\n[1/3] Logistic Regression eğitiliyor...")
model1 = LogisticRegression(max_iter=1000)
model1.fit(X_train_vec, y_train)
pred1 = model1.predict(X_test_vec)
acc1  = accuracy_score(y_test, pred1)
print(f"Accuracy: {acc1:.4f}")
print(classification_report(y_test, pred1, target_names=["Negative","Notr","Positive"]))

# ============================================================
# MODEL 2: Naive Bayes
# ============================================================
print("\n[2/3] Naive Bayes eğitiliyor...")
model2 = MultinomialNB()
model2.fit(X_train_vec, y_train)
pred2 = model2.predict(X_test_vec)
acc2  = accuracy_score(y_test, pred2)
print(f"Accuracy: {acc2:.4f}")
print(classification_report(y_test, pred2, target_names=["Negative","Notr","Positive"]))

# ============================================================
# MODEL 3: SVM
# ============================================================
print("\n[3/3] SVM eğitiliyor...")
model3 = LinearSVC(max_iter=2000)
model3.fit(X_train_vec, y_train)
pred3 = model3.predict(X_test_vec)
acc3  = accuracy_score(y_test, pred3)
print(f"Accuracy: {acc3:.4f}")
print(classification_report(y_test, pred3, target_names=["Negative","Notr","Positive"]))

# ============================================================
# ÖZET KARŞILAŞTIRMA
# ============================================================
print("\n========== SONUÇ KARŞILAŞTIRMASI ==========")
print(f"Logistic Regression : {acc1:.4f}")
print(f"Naive Bayes         : {acc2:.4f}")
print(f"SVM                 : {acc3:.4f}")
print(f"\nEn iyi model: ", end="")

best = max([("Logistic Regression", acc1), ("Naive Bayes", acc2), ("SVM", acc3)], key=lambda x: x[1])
print(f"{best[0]} ({best[1]:.4f})")

print("\n--- Örnek Tahmin ---")
ornek = ["bu ürün gerçekten çok iyi", "berbat bir deneyimdi", "fena değil idare eder"]
tahmin = model3.predict(vectorizer.transform(ornek))
etiket = {0: "Negative", 1: "Notr", 2: "Positive"}
for metin, t in zip(ornek, tahmin):
    print(f"'{metin}'  →  {etiket[t]}")
    # ============================================================
# GRAFİKLER
# ============================================================
import matplotlib.pyplot as plt
import matplotlib
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ---- 1. BAR CHART: Model Karşılaştırması ----
modeller = ["Logistic\nRegression", "Naive\nBayes", "SVM"]
accuracyler = [acc1, acc2, acc3]
renkler = ["#4C72B0", "#DD8452", "#55A868"]

plt.figure(figsize=(8, 5))
bars = plt.bar(modeller, accuracyler, color=renkler, width=0.5, edgecolor="black")

# Her barın üstüne değer yaz
for bar, acc in zip(bars, accuracyler):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.003,
        f"{acc:.4f}",
        ha="center", va="bottom", fontsize=12, fontweight="bold"
    )

plt.title("Model Accuracy Karşılaştırması", fontsize=14, fontweight="bold")
plt.ylabel("Accuracy", fontsize=12)
plt.ylim(0.80, 0.92)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("model_karsilastirma.png", dpi=150)
plt.show()
print("Bar chart kaydedildi: model_karsilastirma.png")

#  2. CONFUSION MATRIX 
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sinif_isimleri = ["Negative", "Notr", "Positive"]

for ax, pred, model_adi in zip(
    axes,
    [pred1, pred2, pred3],
    ["Logistic Regression", "Naive Bayes", "SVM"]
):
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sinif_isimleri)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(model_adi, fontsize=13, fontweight="bold")
    ax.set_xlabel("Tahmin Edilen", fontsize=10)
    ax.set_ylabel("Gerçek", fontsize=10)

plt.suptitle("Confusion Matrix Karşılaştırması", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Confusion matrix kaydedildi: confusion_matrix.png")
