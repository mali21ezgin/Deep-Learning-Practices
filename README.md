# 🧠 Deep Learning Practices with PyTorch

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

This repository contains structured deep learning exercises, neural network implementations, and end-to-end model training/evaluation pipelines built with Python and PyTorch.

### 📂 Repository Structure

- **[`fashion-mnist-ann-classifier/`](./fashion-mnist-ann-classifier/)**: Clothing and apparel classification across 10 categories (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`) on the FashionMNIST dataset (`28x28` grayscale images) using a Multi-Layer Perceptron (`nn.Module` with `Flatten`, `Linear`, and `ReLU` layers), including tensor normalization (`transforms.Normalize`), mini-batch loading (`DataLoader`), `CrossEntropyLoss`, `Adam` optimization, class-mapped sample visualization, GPU/CPU device management (`cuda` / `cpu`), training loss curve visualization with `matplotlib`, and test set accuracy evaluation (`88.230%`).
- **[`fashion-mnist-cnn-classifier/`](./fashion-mnist-cnn-classifier/)**: Convolutional Neural Network (CNN) classification pipeline on the 10-class FashionMNIST image dataset (`28x28` grayscale) with PyTorch (`nn.Module`), mini-batch loading, and evaluation.
- **[`car-price-predection-ann/`](./car-price-predection-ann/)**: End-to-end PyTorch MLP regression pipeline (`41 -> 64 -> 32 -> 1` with `ReLU`) predicting used car selling prices (`selling_price`) on the Car Details dataset, featuring brand extraction from `name`, separate `StandardScaler` instances for `X` and `y`, `DataLoader` batching, training loss visualization, and real-price `RMSE`/`MSE` evaluation via `inverse_transform`.
- **[`mnist-rnn-classifier/`](./mnist-rnn-classifier/)**: Handwritten digit classification (`0`–`9`) on the MNIST dataset (`28x28` grayscale images reshaped into `784x1` sequences) using a Recurrent Neural Network (`nn.RNN(1, 16, 1, batch_first=True)` followed by `Flatten` and `Linear` layers `12544 -> 128 -> 64 -> 10` with `ReLU`), featuring tensor normalization (`transforms.Normalize`), mini-batch loading (`DataLoader`), `CrossEntropyLoss`, `Adam` optimization, sample visualization, CUDA/CPU device handling, training loss curve plotting with `matplotlib`, and accuracy evaluation (`97.580%` test, `99.002%` train).

### 🛠 Tech Stack & Tools
- **Programming Language:** Python 3
- **Deep Learning Framework:** PyTorch (`torch`, `torchvision`)
- **Data Visualization:** Matplotlib (`matplotlib.pyplot`)
- **Data Processing & Scaling:** NumPy, Pandas, Scikit-Learn (`StandardScaler`)
- **Hardware Acceleration:** CUDA (NVIDIA GPU) / CPU
- **Version Control:** Git, GitHub, GitHub Desktop

---

## <a id="türkçe"></a>🇹🇷 Türkçe

Bu repo, Python ve PyTorch kullanılarak geliştirilmiş yapılandırılmış derin öğrenme egzersizleri, yapay sinir ağı uygulamaları ve uçtan uca model eğitim/değerlendirme akışlarını içermektedir.

### 📂 Depo Yapısı

- **[`fashion-mnist-ann-classifier/`](./fashion-mnist-ann-classifier/)**: FashionMNIST veri seti (`28x28` gri tonlamalı görseller) üzerinde 10 farklı giyim kategorisi (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`) sınıflandırması için geliştirilen Çok Katmanlı Algılayıcı (`Flatten`, `Linear` ve `ReLU` katmanlarından oluşan `nn.Module`) uygulaması; tensör normalizasyonu (`transforms.Normalize`), mini-batch veri yükleme (`DataLoader`), `CrossEntropyLoss` kayıp fonksiyonu, `Adam` optimizasyonu, sınıf etiketleriyle örnek görselleştirme, GPU/CPU cihaz yönetimi (`cuda` / `cpu`), `matplotlib` ile eğitim kayıp grafiği çizimi ve test seti doğruluk ölçümünü (`%88.230`) kapsar.
- **[`fashion-mnist-cnn-classifier/`](./fashion-mnist-cnn-classifier/)**: 10 sınıflı FashionMNIST görüntü veri seti (`28x28` gri tonlamalı) üzerinde Evrişimli Sinir Ağı (CNN) ile sınıflandırma, eğitim ve değerlendirme boru hattı.
- **[`car-price-predection-ann/`](./car-price-predection-ann/)**: Car Details veri setinde ikinci el araç satış fiyatlarını (`selling_price`) tahmin eden uçtan uca PyTorch MLP regresyon boru hattı (`41 -> 64 -> 32 -> 1`, `ReLU`); `name` sütunundan marka çıkarımı, `X` ve `y` için ayrı `StandardScaler` kullanımı, `DataLoader` ile mini-batch eğitimi, kayıp grafiği ve `inverse_transform` ile gerçek fiyat cinsinden `RMSE`/`MSE` değerlendirmesini içerir.
- **[`mnist-rnn-classifier/`](./mnist-rnn-classifier/)**: MNIST veri seti (`784x1` boyutlu sıralı dizilere dönüştürülen `28x28` gri tonlamalı el yazısı rakam görselleri) üzerinde Tekrarlayan Sinir Ağı (`nn.RNN(1, 16, 1, batch_first=True)` ardından `Flatten` ve `ReLU` aktivasyonlu `12544 -> 128 -> 64 -> 10` tam bağlantılı katmanlar) ile 10 sınıflı (`0`–`9`) rakam sınıflandırma uygulaması; tensör normalizasyonu (`transforms.Normalize`), mini-batch veri yükleme (`DataLoader`), `CrossEntropyLoss` kayıp fonksiyonu, `Adam` optimizasyonu, örnek görselleştirme, CUDA/CPU cihaz yönetimi, `matplotlib` ile eğitim kayıp grafiği ve doğruluk ölçümünü (`%97.580` test, `%99.002` eğitim) içerir.

### 🛠 Teknoloji Yığını ve Araçlar
- **Programlama Dili:** Python 3
- **Derin Öğrenme Kütüphanesi:** PyTorch (`torch`, `torchvision`)
- **Veri İşleme ve Ölçekleme:** NumPy, Pandas, Scikit-Learn (`StandardScaler`)
- **Veri Görselleştirme:** Matplotlib (`matplotlib.pyplot`)
- **Donanım Hızlandırma:** CUDA (NVIDIA GPU) / CPU
- **Versiyon Kontrolü:** Git, GitHub, GitHub Desktop