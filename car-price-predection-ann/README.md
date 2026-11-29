# Car Price Prediction (Regression & PyTorch ANN)

English | Türkçe

---

## 🇬🇧 English

### Project Overview
This project implements an end-to-end Machine Learning and Deep Learning pipeline (`Machine-Learning-Practices/car-price-prediction`) to predict used car selling prices (`selling_price`) from tabular data. It starts with Scikit-Learn baselines (**Multiple Linear Regression** and **Polynomial Regression**) and extends to a **PyTorch Artificial Neural Network (MLP)** (`main.py`) trained on GPU (`CUDA`) with scaled features and targets.

- **Dataset:** [Car Details from Car Dekho Dataset on Kaggle](https://www.kaggle.com/datasets/akshaydattatraykhare/car-details-dataset)
- **ANN Architecture:** `Linear(41, 64) -> ReLU -> Linear(64, 32) -> ReLU -> Linear(32, 1)`
- **ANN Training Setup:** `nn.MSELoss()`, `torch.optim.Adam(lr=0.001)`, `batch_size=64`, `epochs=250`

### Key Engineering Decisions & Challenges Handled
1. **Handling High Cardinality and Preventing Overfitting (`name` Feature Engineering):**
  - The raw `name` column contained hundreds of distinct, highly specific car models. Directly applying One-Hot Encoding (`get_dummies`) would generate over 1,500 columns, causing the model to memorize (overfit) individual car names rather than learning general price trends.
  - **Solution:** We extracted only the primary brand (`str.split().str[0]`) using string manipulation, reducing the feature space to meaningful car brands (e.g., *Maruti*, *Hyundai*, *Honda*) and yielding `41` input features (`input_dim=41`).
2. **Solving the `MemoryError` in Polynomial Regression (Combinatorial Explosion):**
  - Initially, a Polynomial Regression loop with higher degrees (`range(2, 5)`) combined with raw model dummies caused a combinatorial explosion, demanding over 7 GiB of RAM and crashing with a `MemoryError`.
  - **Solution:** Simplifying `name` to brand names and narrowing the polynomial degree loop to `range(2, 3)` (Degree 2) stabilized memory usage.
3. **Multicollinearity Prevention:**
  - Applied `pd.get_dummies(..., drop_first=True)` during One-Hot Encoding to avoid the dummy variable trap.
4. **Separate Feature & Target Scaling in PyTorch (`StandardScaler`):**
  - Because `selling_price` spans a wide numerical range, unscaled targets caused large loss magnitudes during neural network training.
  - **Solution:** Used separate `StandardScaler` instances for `X` and `y` after `train_test_split` (`test_size=0.2`, `random_state=42`) to prevent data leakage and stabilize gradient updates, then converted predictions back to original currency units via `y_scaler.inverse_transform(...)` to compute real-scale `MSE` and `RMSE`.

### Training Progress
![Training Loss Curve](training_loss.png)

<details>
<summary><b>Terminal Output (Training & Test Logs)</b></summary>

```text
cuda
the training is starting
dataset is loading
eksik veri var mı ? False
NeuralNetwork(
  (layer1): Linear(in_features=41, out_features=64, bias=True)
  (relu): ReLU()
  (layer2): Linear(in_features=64, out_features=32, bias=True)
  (layer3): Linear(in_features=32, out_features=1, bias=True)
)
epch: 1/250, loss = 0.723 
epch: 2/250, loss = 0.329 
epch: 3/250, loss = 0.250 
...
epch: 247/250, loss = 0.080 
epch: 248/250, loss = 0.078 
epch: 249/250, loss = 0.083 
epch: 250/250, loss = 0.081 
Test Ortalama Hatası (Ölçekli MSE): 0.2345
Gerçek Fiyat Test MSE:  81150771200.00
Gerçek Fiyat Test RMSE: 284869.75
```
</details>

### Experimental Results
- **Missing Values Check:** `False` (No missing values found in the dataset)

| Model | Directory | Test RMSE (Real Price) | Test MSE (Real Price) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **PyTorch ANN (`ReLU` + Separate `StandardScaler`)** | `car-price-prediction/ann` | **284,869.75** | **81,150,771,200.00** | Final Train Loss (Scaled MSE): `~0.081`, Test Scaled MSE: `0.2345` |
| **Multiple Linear Regression** | [`Machine-Learning-Practices/car-price-prediction`](https://github.com/mali21ezgin/Machine-Learning-Practices/tree/main/car-price-prediction) | 390,871.48 | 152,780,514,424.72 | Linear hyperplane baseline |
| **Polynomial Regression (Degree 2)** | [`Machine-Learning-Practices/car-price-prediction`](https://github.com/mali21ezgin/Machine-Learning-Practices/tree/main/car-price-prediction) | 480,538.71 | — | Best Degree: `2` |

**Conclusion:** The PyTorch ANN achieved the lowest test error (`RMSE: 284,869.75`), outperforming both Multiple Linear Regression and Degree-2 Polynomial Regression by capturing non-linear interactions across vehicle attributes and brand features.

---

## 🇹🇷 Türkçe

### Proje Özeti
Bu proje, ikinci el araba satış fiyatlarını (`selling_price`) tahmin etmek amacıyla geliştirilmiş uçtan uca bir Makine Öğrenmesi ve Derin Öğrenme pipeline'ıdır (`Machine-Learning-Practices/car-price-prediction`). Scikit-Learn ile kurulan **Çoklu Lineer Regresyon** ve **Polinomal Regresyon** temel modellerini, GPU (`CUDA`) üzerinde ölçeklenmiş girdi ve hedeflerle eğitilen **PyTorch Yapay Sinir Ağı (ANN / MLP)** (`main.py`) modeliyle karşılaştırır.

- **Veri Seti:** [Kaggle Car Details from Car Dekho Veri Seti](https://www.kaggle.com/datasets/akshaydattatraykhare/car-details-dataset)
- **ANN Mimarisi:** `Linear(41, 64) -> ReLU -> Linear(64, 32) -> ReLU -> Linear(32, 1)`
- **ANN Eğitim Ayarları:** `nn.MSELoss()`, `torch.optim.Adam(lr=0.001)`, `batch_size=64`, `epochs=250`

### Mühendislik Kararları ve Karşılaşılan Zorluklar
1. **Yüksek Kardinalite ve Ezberleme (Overfitting) Önleme (`name` Özellik Mühendisliği):**
  - Ham `name` sütununda yüzlerce farklı ve spesifik araba modeli bulunuyordu. Doğrudan One-Hot Encoding (`get_dummies`) yapmak 1.500'den fazla sütun üretilmesine ve modelin genel eğilimleri öğrenmek yerine araba isimlerini ezberlemesine (overfitting) yol açıyordu.
  - **Çözüm:** Metin manipülasyonu yapılarak ismin sadece ilk kelimesi (`str.split().str[0]`, ana marka: *Maruti*, *Hyundai*, *Honda* vb.) alındı ve toplam `41` özellikli (`input_dim=41`) temiz bir girdi uzayı oluşturuldu.
2. **Polinom Regresyonda `MemoryError` (Bellek Patlaması) Çözümü:**
  - Başlangıçta Polinom Regresyon döngüsü `range(2, 5)` olarak kurulmuştu; ham model isimlerinin yarattığı sütun sayısı polinom dönüşümüyle birleştiğinde 7 GiB'dan fazla RAM isteyerek `MemoryError` hatasına yol açmıştı.
  - **Çözüm:** `name` sütununun markaya indirgenmesi ve polinom derece aralığının `range(2, 3)` (2. derece) olarak sınırlandırılmasıyla bellek sorunu çözüldü.
3. **Çoklu Doğrusallık (Multicollinearity) Önlemi:**
  - One-Hot Encoding işleminde `pd.get_dummies(..., drop_first=True)` kullanılarak kukla değişken tuzağından kaçınıldı.
4. **PyTorch İçin Girdi (`X`) ve Hedef (`y`) Ölçekleme (`StandardScaler`):**
  - `selling_price` değerleri geniş bir sayısal aralığa yayıldığı için ölçeklenmemiş hedefler yapay sinir ağı eğitiminde kayıp değerlerinin büyümesine yol açıyordu.
  - **Çözüm:** Veri sızıntısını önlemek için `train_test_split` (`test_size=0.2`, `random_state=42`) sonrasında `X` ve `y` ayrı `StandardScaler` nesneleriyle ölçeklendi; test aşamasında `y_scaler.inverse_transform(...)` ile tahminler gerçek fiyat birimine geri çevrilerek gerçek ölçekte `MSE` ve `RMSE` hesaplandı.

### Eğitim Kaybı Grafiği
![Training Loss Curve](training_loss.png)

<details>
<summary><b>Terminal Çıktısı (Eğitim ve Test Logları)</b></summary>

```text
cuda
the training is starting
dataset is loading
eksik veri var mı ? False
NeuralNetwork(
  (layer1): Linear(in_features=41, out_features=64, bias=True)
  (relu): ReLU()
  (layer2): Linear(in_features=64, out_features=32, bias=True)
  (layer3): Linear(in_features=32, out_features=1, bias=True)
)
epch: 1/250, loss = 0.723 
epch: 2/250, loss = 0.329 
epch: 3/250, loss = 0.250 
...
epch: 247/250, loss = 0.080 
epch: 248/250, loss = 0.078 
epch: 249/250, loss = 0.083 
epch: 250/250, loss = 0.081 
Test Ortalama Hatası (Ölçekli MSE): 0.2345
Gerçek Fiyat Test MSE:  81150771200.00
Gerçek Fiyat Test RMSE: 284869.75
```
</details>

### Deneysel Sonuçlar
- **Eksik Değer Kontrolü:** `False` (Veri setinde eksik veri bulunmamaktadır)

| Model | Dizin | Test RMSE (Gerçek Fiyat) | Test MSE (Gerçek Fiyat) | Notlar |
| :--- | :--- | :---: | :---: | :--- |
| **PyTorch ANN (`ReLU` + Ayrı `StandardScaler`)** | `car-price-prediction/ann` | **284.869,75** | **81.150.771.200,00** | Son Eğitim Kaybı (Ölçekli MSE): `~0.081`, Test Ölçekli MSE: `0.2345` |
| **Çoklu Lineer Regresyon** | [`Machine-Learning-Practices/car-price-prediction`](https://github.com/mali21ezgin/Machine-Learning-Practices/tree/main/car-price-prediction) | 390.871,48 | 152.780.514.424,72 | Doğrusal hiperdüzlem temel modeli |
| **Polinomal Regresyon (2. Derece)** | [`Machine-Learning-Practices/car-price-prediction`](https://github.com/mali21ezgin/Machine-Learning-Practices/tree/main/car-price-prediction) | 480.538,71 | — | En İyi Derece: `2` |

**Sonuç:** PyTorch ANN modeli (`RMSE: 284.869,75`), araç özellikleri ve marka değişkenleri arasındaki doğrusal olmayan ilişkileri daha iyi yakalayarak hem Çoklu Lineer Regresyondan hem de 2. derece Polinomal Regresyondan daha düşük hata oranına ulaşmıştır.