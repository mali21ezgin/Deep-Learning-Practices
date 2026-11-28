# 🧠 Deep Learning Practices with PyTorch

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

This repository contains structured deep learning exercises, neural network implementations, and end-to-end model training/evaluation pipelines built with Python and PyTorch.

### 📂 Repository Structure

- **[`fashion-mnist-ann-classifier/`](./fashion-mnist-ann-classifier/)**: Clothing and apparel classification across 10 categories (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`) on the FashionMNIST dataset (`28x28` grayscale images) using a Multi-Layer Perceptron (`nn.Module` with `Flatten`, `Linear`, and `ReLU` layers), including tensor normalization (`transforms.Normalize`), mini-batch loading (`DataLoader`), `CrossEntropyLoss`, `Adam` optimization, class-mapped sample visualization, GPU/CPU device management (`cuda` / `cpu`), training loss curve visualization with `matplotlib`, and test set accuracy evaluation (`88.230%`).

### 🛠 Tech Stack & Tools
- **Programming Language:** Python 3
- **Deep Learning Framework:** PyTorch (`torch`, `torchvision`)
- **Data Visualization:** Matplotlib (`matplotlib.pyplot`)
- **Hardware Acceleration:** CUDA (NVIDIA GPU) / CPU
- **Version Control:** Git, GitHub, GitHub Desktop

---

## <a id="türkçe"></a>🇹🇷 Türkçe

Bu repo, Python ve PyTorch kullanılarak geliştirilmiş yapılandırılmış derin öğrenme egzersizleri, yapay sinir ağı uygulamaları ve uçtan uca model eğitim/değerlendirme akışlarını içermektedir.

### 📂 Depo Yapısı

- **[`fashion-mnist-ann-classifier/`](./fashion-mnist-ann-classifier/)**: FashionMNIST veri seti (`28x28` gri tonlamalı görseller) üzerinde 10 farklı giyim kategorisi (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`) sınıflandırması için geliştirilen Çok Katmanlı Algılayıcı (`Flatten`, `Linear` ve `ReLU` katmanlarından oluşan `nn.Module`) uygulaması; tensör normalizasyonu (`transforms.Normalize`), mini-batch veri yükleme (`DataLoader`), `CrossEntropyLoss` kayıp fonksiyonu, `Adam` optimizasyonu, sınıf etiketleriyle örnek görselleştirme, GPU/CPU cihaz yönetimi (`cuda` / `cpu`), `matplotlib` ile eğitim kayıp grafiği çizimi ve test seti doğruluk ölçümünü (`%88.230`) kapsar.

### 🛠 Teknoloji Yığını ve Araçlar
- **Programlama Dili:** Python 3
- **Derin Öğrenme Kütüphanesi:** PyTorch (`torch`, `torchvision`)
- **Veri Görselleştirme:** Matplotlib (`matplotlib.pyplot`)
- **Donanım Hızlandırma:** CUDA (NVIDIA GPU) / CPU
- **Versiyon Kontrolü:** Git, GitHub, GitHub Desktop