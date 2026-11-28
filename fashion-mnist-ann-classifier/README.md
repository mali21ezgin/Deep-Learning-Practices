# 👕 FashionMNIST Classification with PyTorch MLP

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

A Multi-Layer Perceptron (MLP) image classification pipeline built with **PyTorch** on the **FashionMNIST** dataset (`28x28` grayscale apparel images across 10 classes). It includes dataset loading and normalization, sample visualization, a three-layer neural network (`784 -> 128 -> 64 -> 10` with `ReLU`), mini-batch training with `Adam` and `CrossEntropyLoss`, loss curve plotting, and test set accuracy evaluation.

### 🖼 Sample Dataset Visualization
![Sample Dataset Images](./images/dataset_images.png)

### 💻 Terminal Output
```text
cuda
torch.Size([1, 28, 28])
Epochs 1/10, loss : 0.517
Epochs 2/10, loss : 0.381
Epochs 3/10, loss : 0.341
Epochs 4/10, loss : 0.316
Epochs 5/10, loss : 0.295
Epochs 6/10, loss : 0.282
Epochs 7/10, loss : 0.269
Epochs 8/10, loss : 0.258
Epochs 9/10, loss : 0.247
Epochs 10/10, loss : 0.238
Test accuracy: 88.230%
```

### 📉 Training Loss Curve
![Training Loss Curve](./images/training_loss.png)

### 🛠 Tech Stack & Configuration
- **Framework & Libraries:** Python, PyTorch (`torch`, `torchvision`, `torch.nn`), Matplotlib, `os` (`KMP_DUPLICATE_LIB_OK="TRUE"`)
- **Dataset & Preprocessing:** FashionMNIST (`./data2`), `batch_size=64`, `transforms.ToTensor()`, `transforms.Normalize((0.5), (0.5))`
- **Model Architecture:** `Flatten` (`28*28`) → `Linear(784, 128)` → `ReLU` → `Linear(128, 64)` → `ReLU` → `Linear(64, 10)`
- **Training & Evaluation:** `cuda` (when available), `Adam(lr=0.001)`, `CrossEntropyLoss()`, `10` epochs (`avg_loss` dropping from `0.517` to `0.238`), `88.230%` test accuracy

---

## <a id="türkçe"></a>🇹🇷 Türkçe

**FashionMNIST** veri seti (`28x28` boyutunda, 10 sınıflı gri tonlamalı giyim görselleri) üzerinde **PyTorch** ile geliştirilmiş Çok Katmanlı Algılayıcı (MLP) görüntü sınıflandırma projesi. Veri yükleme ve normalizasyonu, örnek görselleştirme, üç katmanlı yapay sinir ağı (`784 -> 128 -> 64 -> 10`, `ReLU` aktivasyonlu), `Adam` ve `CrossEntropyLoss` ile mini-batch eğitim, kayıp grafiği çizimi ve test doğruluğu ölçümünü içerir.

### 🖼 Örnek Veri Görselleri
![Örnek Veri Görselleri](./images/dataset_images.png)

### 💻 Terminal Çıktısı
```text
cuda
torch.Size([1, 28, 28])
Epochs 1/10, loss : 0.517
Epochs 2/10, loss : 0.381
Epochs 3/10, loss : 0.341
Epochs 4/10, loss : 0.316
Epochs 5/10, loss : 0.295
Epochs 6/10, loss : 0.282
Epochs 7/10, loss : 0.269
Epochs 8/10, loss : 0.258
Epochs 9/10, loss : 0.247
Epochs 10/10, loss : 0.238
Test accuracy: 88.230%
```

### 📉 Eğitim Kayıp Grafiği
![Eğitim Kayıp Grafiği](./images/training_loss.png)

### 🛠 Teknoloji Yığını ve Yapılandırma
- **Kütüphaneler:** Python, PyTorch (`torch`, `torchvision`, `torch.nn`), Matplotlib, `os` (`KMP_DUPLICATE_LIB_OK="TRUE"`)
- **Veri Seti ve Ön İşleme:** FashionMNIST (`./data2`), `batch_size=64`, `transforms.ToTensor()`, `transforms.Normalize((0.5), (0.5))`
- **Model Mimarisi:** `Flatten` (`28*28`) → `Linear(784, 128)` → `ReLU` → `Linear(128, 64)` → `ReLU` → `Linear(64, 10)`
- **Eğitim ve Değerlendirme:** `cuda` (uygunsa), `Adam(lr=0.001)`, `CrossEntropyLoss()`, `10` epoch (`avg_loss` `0.517`'den `0.238`'e düşüş), `%88.230` test doğruluğu