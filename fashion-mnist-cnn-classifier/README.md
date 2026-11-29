# 👕 FashionMNIST Classification with PyTorch CNN

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

A Convolutional Neural Network (CNN) image classification pipeline built with **PyTorch** on the **FashionMNIST** dataset (`28x28` grayscale apparel images across 10 classes). It includes dataset loading and channel-wise normalization, sample batch visualization, a two-block convolutional network (`1 -> 32 -> 64` channels with `MaxPool2d`, `ReLU`, `Dropout(0.2)`, and `64*7*7 -> 128 -> 10` fully connected layers), mini-batch training with `Adam` and `CrossEntropyLoss`, loss curve plotting, and test set accuracy evaluation.

### 📁 Project Directory
`Deep-Learning-Practices/fashion-mnist-cnn-classifier/`

### 🖼 Sample Dataset Visualization
![Sample Dataset Images](./images/dataset_2.png)

### 💻 Terminal Output
```text
cuda
torch.Size([1, 28, 28])
Epochs 1/10, loss : 0.471
Epochs 2/10, loss : 0.303
Epochs 3/10, loss : 0.254
Epochs 4/10, loss : 0.220
Epochs 5/10, loss : 0.198
Epochs 6/10, loss : 0.177
Epochs 7/10, loss : 0.157
Epochs 8/10, loss : 0.142
Epochs 9/10, loss : 0.125
Epochs 10/10, loss : 0.115
Test accuracy: 92.130%
```

### 📉 Training Loss Curve
![Training Loss Curve](./images/training_loss_2.png)

### 📊 Comparison with Previous ANN / MLP Baseline
Compared to the earlier three-layer MLP/ANN project in [`../fashion-mnist-ann-classifier`](../fashion-mnist-ann-classifier) (`784 -> 128 -> 64 -> 10` with `ReLU`, `Adam(lr=0.001)`, `10` epochs, `88.230%` test accuracy, and `avg_loss` decreasing from `0.517` to `0.238`), this CNN preserves 2D spatial structure via `Conv2d` and `MaxPool2d` layers and adds `Dropout(0.2)` before the final classification layer, reducing final training loss from `0.238` to `0.115` and improving test accuracy by `+3.900` percentage points (`88.230%` → `92.130%`).

| Metric / Feature | ANN / MLP (`fashion-mnist-ann-classifier`) | CNN (`fashion-mnist-cnn-classifier`) |
| :--- | :--- | :--- |
| **Architecture** | `Flatten` → `784 -> 128 -> 64 -> 10` (`ReLU`) | `Conv2d(1,32)` → `Pool` → `Conv2d(32,64)` → `Pool` → `128 -> 10` (`Dropout(0.2)`) |
| **Epoch 1 Loss** | `0.517` | `0.471` |
| **Epoch 10 Loss** | `0.238` | `0.115` |
| **Test Accuracy** | `88.230%` | `92.130%` |

### 🛠 Tech Stack & Configuration
- **Framework & Libraries:** Python, PyTorch (`torch`, `torchvision`, `torch.nn`), Matplotlib
- **Dataset & Preprocessing:** FashionMNIST (`./data`), `batch_size=64`, `transforms.ToTensor()`, `transforms.Normalize((0.5,), (0.5,))`
- **Model Architecture:** `Conv2d(1, 32, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` → `Conv2d(32, 64, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` → `Flatten` → `Linear(64*7*7, 128)` → `ReLU` → `Dropout(0.2)` → `Linear(128, 10)`
- **Training & Evaluation:** `cuda`, `Adam(lr=0.001)`, `CrossEntropyLoss()`, `10` epochs (`avg_loss` dropping from `0.471` to `0.115`), `92.130%` test accuracy

---

## <a id="türkçe"></a>🇹🇷 Türkçe

**FashionMNIST** veri seti (`28x28` boyutunda, 10 sınıflı gri tonlamalı giyim görselleri) üzerinde **PyTorch** ile geliştirilmiş Evrişimli Sinir Ağı (CNN) görüntü sınıflandırma projesi. Veri yükleme ve tek kanal normalizasyonu, örnek batch görselleştirme, iki evrişim bloğuna sahip CNN mimarisi (`1 -> 32 -> 64` kanal, `MaxPool2d`, `ReLU`, `Dropout(0.2)` ve `64*7*7 -> 128 -> 10` tam bağlı katmanlar), `Adam` ve `CrossEntropyLoss` ile mini-batch eğitim, kayıp grafiği çizimi ve test doğruluğu ölçümünü içerir.

### 📁 Proje Dizini
`Deep-Learning-Practices/fashion-mnist-cnn-classifier/`

### 🖼 Örnek Veri Görselleri
![Örnek Veri Görselleri](./images/dataset_2.png)

### 💻 Terminal Çıktısı
```text
cuda
torch.Size([1, 28, 28])
Epochs 1/10, loss : 0.471
Epochs 2/10, loss : 0.303
Epochs 3/10, loss : 0.254
Epochs 4/10, loss : 0.220
Epochs 5/10, loss : 0.198
Epochs 6/10, loss : 0.177
Epochs 7/10, loss : 0.157
Epochs 8/10, loss : 0.142
Epochs 9/10, loss : 0.125
Epochs 10/10, loss : 0.115
Test accuracy: 92.130%
```

### 📉 Eğitim Kayıp Grafiği
![Eğitim Kayıp Grafiği](./images/training_loss_2.png)

### 📊 Önceki ANN / MLP Modeliyle Karşılaştırma
[`../fashion-mnist-ann-classifier`](../fashion-mnist-ann-classifier) dizinindeki önceki üç katmanlı MLP/ANN modeline (`784 -> 128 -> 64 -> 10`, `ReLU`, `Adam(lr=0.001)`, `10` epoch, `%88.230` test doğruluğu ve `0.517`'den `0.238`'e inen `avg_loss`) kıyasla bu CNN modeli `Conv2d` ve `MaxPool2d` katmanlarıyla iki boyutlu uzamsal yapıyı korur ve çıkış katmanı öncesinde `Dropout(0.2)` kullanır; böylece 10. epoch kaybı `0.238`'den `0.115`'e iner ve test doğruluğu `+3.900` puan artarak `%92.130` seviyesine çıkar.

| Metrik / Özellik | ANN / MLP (`fashion-mnist-ann-classifier`) | CNN (`fashion-mnist-cnn-classifier`) |
| :--- | :--- | :--- |
| **Mimari** | `Flatten` → `784 -> 128 -> 64 -> 10` (`ReLU`) | `Conv2d(1,32)` → `Pool` → `Conv2d(32,64)` → `Pool` → `128 -> 10` (`Dropout(0.2)`) |
| **1. Epoch Kaybı** | `0.517` | `0.471` |
| **10. Epoch Kaybı** | `0.238` | `0.115` |
| **Test Doğruluğu** | `%88.230` | `%92.130` |

### 🛠 Teknoloji Yığını ve Yapılandırma
- **Kütüphaneler:** Python, PyTorch (`torch`, `torchvision`, `torch.nn`), Matplotlib
- **Veri Seti ve Ön İşleme:** FashionMNIST (`./data`), `batch_size=64`, `transforms.ToTensor()`, `transforms.Normalize((0.5,), (0.5,))`
- **Model Mimarisi:** `Conv2d(1, 32, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` → `Conv2d(32, 64, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` → `Flatten` → `Linear(64*7*7, 128)` → `ReLU` → `Dropout(0.2)` → `Linear(128, 10)`
- **Eğitim ve Değerlendirme:** `cuda`, `Adam(lr=0.001)`, `CrossEntropyLoss()`, `10` epoch (`avg_loss` `0.471`'den `0.115`'e düşüş), `%92.130` test doğruluğu