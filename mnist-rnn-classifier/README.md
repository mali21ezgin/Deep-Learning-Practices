# 🔢 MNIST Classification with PyTorch RNN

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

A Recurrent Neural Network (RNN) image classification pipeline built with **PyTorch** on the **MNIST** dataset (`28x28` grayscale handwritten digit images across 10 classes). Each image is reshaped into a pixel-by-pixel sequence of length `784` (`(batch, 784, 1)`), processed through an `nn.RNN` layer followed by three fully connected layers (`12544 -> 128 -> 64 -> 10` with `ReLU`), trained with `Adam` and `CrossEntropyLoss`, and evaluated on both test and training splits.

### 🖼 Sample Dataset Visualization
![Sample Dataset Images](./images/dataset_images.png)

### 💻 Terminal Output
```text
cuda
Epoch1/10, loss: 0.336
Epoch2/10, loss: 0.131
Epoch3/10, loss: 0.098
Epoch4/10, loss: 0.082
Epoch5/10, loss: 0.071
Epoch6/10, loss: 0.061
Epoch7/10, loss: 0.053
Epoch8/10, loss: 0.049
Epoch9/10, loss: 0.042
Epoch10/10, loss: 0.037
Test accuracy: 97.580%
Train accuracy: 99.002%
```

### 📉 Training Loss Curve
![Training Loss Curve](./images/training_loss.png)

### 🛠 Tech Stack & Configuration
- **Framework & Libraries:** Python, PyTorch (`torch`, `torchvision`, `torch.nn`, `torch.optim`), Matplotlib, `os` (`KMP_DUPLICATE_LIB_OK="TRUE"`)
- **Dataset & Preprocessing:** MNIST (`./data`), `batch_size=64`, `transforms.ToTensor()`, `transforms.Normalize((0.5), (0.5))`, reshaped to `(batch_size, 784, 1)`
- **Model Architecture:** `RNN(input_size=1, hidden_size=16, num_layers=1, batch_first=True)` → `Flatten` (`28*28*16 = 12544`) → `Linear(12544, 128)` → `ReLU` → `Linear(128, 64)` → `ReLU` → `Linear(64, 10)`
- **Training & Evaluation:** `cuda` (when available), `Adam(lr=0.001)`, `CrossEntropyLoss()`, `10` epochs (`avg_loss` dropping from `0.336` to `0.037`), `97.580%` test accuracy, `99.002%` train accuracy

---

## <a id="türkçe"></a>🇹🇷 Türkçe

**MNIST** veri seti (`28x28` boyutunda, 10 sınıflı gri tonlamalı el yazısı rakam görselleri) üzerinde **PyTorch** ile geliştirilmiş Tekrarlayan Sinir Ağı (RNN) görüntü sınıflandırma projesi. Her görüntü `784` uzunluğunda piksel dizisine (`(batch, 784, 1)`) dönüştürülerek `nn.RNN` katmanından ve ardından üç tam bağlantılı katmandan (`12544 -> 128 -> 64 -> 10`, `ReLU` aktivasyonlu) geçirilir; `Adam` ve `CrossEntropyLoss` ile eğitilir ve hem test hem eğitim setleri üzerinde doğruluk ölçümü yapılır.

### 🖼 Örnek Veri Görselleri
![Örnek Veri Görselleri](./images/dataset_images.png)

### 💻 Terminal Çıktısı
```text
cuda
Epoch1/10, loss: 0.336
Epoch2/10, loss: 0.131
Epoch3/10, loss: 0.098
Epoch4/10, loss: 0.082
Epoch5/10, loss: 0.071
Epoch6/10, loss: 0.061
Epoch7/10, loss: 0.053
Epoch8/10, loss: 0.049
Epoch9/10, loss: 0.042
Epoch10/10, loss: 0.037
Test accuracy: 97.580%
Train accuracy: 99.002%
```

### 📉 Eğitim Kayıp Grafiği
![Eğitim Kayıp Grafiği](./images/training_loss.png)

### 🛠 Teknoloji Yığını ve Yapılandırma
- **Kütüphaneler:** Python, PyTorch (`torch`, `torchvision`, `torch.nn`, `torch.optim`), Matplotlib, `os` (`KMP_DUPLICATE_LIB_OK="TRUE"`)
- **Veri Seti ve Ön İşleme:** MNIST (`./data`), `batch_size=64`, `transforms.ToTensor()`, `transforms.Normalize((0.5), (0.5))`, `(batch_size, 784, 1)` boyutlandırma
- **Model Mimarisi:** `RNN(input_size=1, hidden_size=16, num_layers=1, batch_first=True)` → `Flatten` (`28*28*16 = 12544`) → `Linear(12544, 128)` → `ReLU` → `Linear(128, 64)` → `ReLU` → `Linear(64, 10)`
- **Eğitim ve Değerlendirme:** `cuda` (uygunsa), `Adam(lr=0.001)`, `CrossEntropyLoss()`, `10` epoch (`avg_loss` `0.336`'dan `0.037`'ye düşüş), `%97.580` test doğruluğu, `%99.002` eğitim doğruluğu