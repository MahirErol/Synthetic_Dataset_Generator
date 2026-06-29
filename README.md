# Datasetten Bağımsız Sentetik Veri Artırımı ile Derin Öğrenme Performansının Artırılması

Bu proje, farklı görüntü sınıflandırma datasetleri için **otomatize sentetik veri artırımı** uygulayarak derin öğrenme modeli performansını artırmayı amaçlayan akademik bir çalışmadır.

## Proje Özeti

Proje, kullanıcı tarafından sağlanan herhangi bir görüntü sınıflandırma datasetini otomatik olarak analiz eder, sınıfları tespit eder, görsel sayılarını dengelemek için sentetik veri artırımı uygular ve orijinal dataset ile artırılmış dataset üzerinde eğitilen modellerin performanslarını karşılaştırır.

## Özellikler

- **Otomatik Dataset Analizi**: Dataset yapısını (train/val/test) otomatik tespit eder
- **Esnek Dataset Formatı**: Üç farklı dataset yapısını destekler:
  - `dataset/train/class1/`, `dataset/val/class1/`, `dataset/test/class1/`
  - `dataset/class1/`, `dataset/class2/` (otomatik train/val/test bölünmesi)
  - `dataset/images/` + `dataset/annotations/*.xml` (Pascal VOC, otomatik classification dönüşümü)
- **Akıllı Veri Artırımı**: Albumentations kütüphanesi ile profesyonel augmentation
- **Augmentation Modları**:
  - `generalization`: Her sınıfı kendi içinde çoğaltır (dengeli veri için de çeşitlilik)
  - `balanced`: Küçük sınıfları daha agresif artırarak dengelemeye odaklanır
- **Online Augmentation**: Augmented model eğitiminde gerçek zamanlı dönüşümler (`none/light/strong`)
- **Sadece Train Seti Artırımı**: Val ve test setlerine augmentation uygulanmaz
- **Kapsamlı Metrikler**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- **Görsel Raporlama**: Eğitim grafikleri ve karşılaştırma görselleri
- **PyTorch Tabanlı**: Modern CNN mimarisi

## Kurulum

### Gereksinimler

- Python 3.8+
- CUDA (opsiyonel, GPU hızlandırması için)

### Adım 1: Projeyi İndirme

```bash
# Proje klasörüne gidin
cd Sentetik_Dataset
```

### Adım 2: Sanal Ortam Oluşturma (Önerilir)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Adım 3: Bağımlılıkları Yükleme

```bash
pip install -r requirements.txt
```

## Kullanım

### Temel Kullanım

```bash
python main.py --dataset_path "C:/Users/kullanici/dataset" --target_count 700
```

### Tüm Parametreler

```bash
python main.py \
  --dataset_path "./my_dataset" \
  --augmentation_multiplier 2.0 \
  --epochs 20 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --random_seed 42
```

### Parametre Açıklamaları

| Parametre | Tip | Varsayılan | Açıklama |
|-----------|-----|------------|----------|
| `--dataset_path` | str | - | Dataset klasörünün yolu (**gerekli**) |
| `--augmentation_multiplier` | float | 2.0 | Train setinde her sınıf için görsel sayısını bu çarpanla artırır (2.0 = 2x) |
| `--augmentation_mode` | str | generalization | Offline sentetik artırma modu (`generalization` / `balanced`) |
| `--online_aug_mode` | str | light | Augmented model eğitimi için online augmentation seviyesi (`none/light/strong`) |
| `--target_count` | int | 500 | Her sınıf için hedef görsel sayısı |
| `--epochs` | int | 10 | Eğitim epoch sayısı |
| `--batch_size` | int | 32 | Batch boyutu |
| `--learning_rate` | float | 0.001 | Öğrenme oranı |
| `--random_seed` | int | 42 | Rastgelelik seed değeri |
| `--skip_augmentation` | flag | False | Veri artırımını atla |
| `--skip_original_training` | flag | False | Orijinal model eğitimini atla |

## Dataset Formatı

### Format 1: Önceden Bölünmüş Dataset

```
dataset/
├── train/
│   ├── class1/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── class2/
│       ├── img1.jpg
│       └── img2.jpg
├── val/
│   ├── class1/
│   └── class2/
└── test/
    ├── class1/
    └── class2/
```

### Format 2: Düz Dataset (Otomatik Bölünme)

```
dataset/
├── class1/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── img3.jpg
└── class2/
    ├── img1.jpg
    └── img2.jpg
```

**Düz formatta**: Sistem otomatik olarak `train:val:test = 70:15:15` oranında bölme yapar.

### Format 3: Pascal VOC Dataset (Otomatik Dönüşüm)

```
dataset/
├── images/
│   ├── img1.jpg
│   └── img2.jpg
└── annotations/
    ├── img1.xml
    └── img2.xml
```

**VOC formatta**: Sistem bounding box'ları crop ederek sınıf klasörleri üretir, ardından otomatik `train:val:test = 70:15:15` bölmesi yapar.

## Desteklenen Görsel Formatları

- `.jpg`, `.jpeg`
- `.png`
- `.bmp`
- `.webp`

## Uygulanan Augmentation Teknikleri

Proje, **offline** aşamada Albumentations ile, **online** eğitim aşamasında torchvision ile augmentation uygular.

### Offline (sentetik veri üretimi)

1. **HorizontalFlip** - Yatay çevirme (p=0.5)
2. **Rotate** - ±30 derece döndürme
3. **RandomBrightnessContrast** - Parlaklık ve kontrast ayarı
4. **Blur** - Gauss bulanıklığı
5. **GaussNoise** - Gauss gürültüsü
6. **ShiftScaleRotate** - Öteleme, ölçekleme, döndürme
7. **RandomResizedCrop** - Rastgele kırpma ve yeniden boyutlandırma

### Online (eğitim sırasında)

- `light`: HorizontalFlip, hafif rotation, ColorJitter
- `strong`: RandomResizedCrop, rotation, daha güçlü ColorJitter

## Çıktılar

Proje çalıştırıldıktan sonra aşağıdaki çıktılar oluşturulur:

### 1. Artırılmış Dataset
```
output/augmented_dataset/
├── train/
│   ├── class1/          # Hedef sayıya tamamlanmış
│   └── class2/
├── val/                  # Orijinal haliyle kopyalanmış
│   ├── class1/
│   └── class2/
└── test/                 # Orijinal haliyle kopyalanmış
    ├── class1/
    └── class2/
```

### 2. Eğitim Grafikleri
```
results/plots/
├── model_original_accuracy.png
├── model_original_loss.png
├── model_original_confusion_matrix.png
├── model_augmented_accuracy.png
├── model_augmented_loss.png
├── model_augmented_confusion_matrix.png
└── model_comparison.png
```

### 3. JSON Sonuçları
```
results/results.json      # Tüm metrikler ve karşılaştırmalar
```

### 4. Model Dosyaları
```
model_original_best.pth     # En iyi orijinal model
model_augmented_best.pth    # En iyi artırılmış model
```

## Proje Yapısı

```
project/
├── main.py                 # Ana çalıştırma dosyası
├── config.py              # Yapılandırma ayarları
├── requirements.txt       # Python bağımlılıkları
├── README.md             # Bu dosya
├── src/                  # Kaynak kodları
│   ├── __init__.py
│   ├── dataset_analyzer.py    # Dataset analizi
│   ├── dataset_splitter.py    # Dataset bölme
│   ├── augmenter.py          # Veri artırma
│   ├── model.py              # CNN modeli
│   ├── train.py              # Eğitim süreci
│   ├── evaluate.py           # Değerlendirme
│   └── utils.py              # Yardımcı fonksiyonlar
├── output/               # Çıktı klasörü
└── results/              # Sonuçlar ve grafikler
```

## Akademik Kullanım

Bu proje akademik bitirme/projeler için tasarlanmıştır:

- ✅ **Modüler yapı**: Her aşama ayrı dosyada, kod okunabilir
- ✅ **Detaylı yorumlar**: Her fonksiyon ve sınıf dokümante edilmiş
- ✅ **Tekrarlanabilir sonuçlar**: Sabit seed değerleri
- ✅ **Kapsamlı raporlama**: JSON ve görsel çıktılar
- ✅ **Karşılaştırma**: Orijinal vs Artırılmış dataset analizi

## Hata Kontrolleri

Proje aşağıdaki hata durumlarını kontrol eder:

- ❌ Dataset klasörü bulunamazsa
- ❌ Desteklenmeyen görsel formatları atlanır
- ❌ Boş sınıf klasörleri uyarı verir
- ⚠️ Hedef sayı mevcut sayıdan küçükse o sınıf değiştirilmez
- ⚠️ Val veya test klasörü yoksa val seti kullanılır

## Örnek Çıktı

```
======================================================================
  MODEL KARŞILAŞTIRMA SONUÇLARI
======================================================================

Metrik                   Orijinal      Artırılmış        İyileşme
----------------------------------------------------------------------
Accuracy                    0.7825          0.8934         +0.1109 (+14.2%)
Precision                   0.7912          0.8876         +0.0964 (+12.2%)
Recall                      0.7825          0.8934         +0.1109 (+14.2%)
F1 Score                    0.7863          0.8901         +0.1038 (+13.2%)
----------------------------------------------------------------------

[BAŞARILI] Tüm sonuçlar kaydedildi: results/results.json
```

## Sorun Giderme

### CUDA Hatası
```
RuntimeError: CUDA out of memory
```
**Çözüm**: Batch size'ı düşürün: `--batch_size 16`

### Dataset Bulunamadı
```
[HATA] Belirtilen dataset yolu bulunamadı
```
**Çözüm**: `--dataset_path` parametresinin doğru olduğundan emin olun

### Memory Error
```
MemoryError: Unable to allocate array
```
**Çözüm**: Daha küçük batch size kullanın veya epoch sayısını azaltın

## İletişim ve Katkı

Bu proje akademik amaçlı geliştirilmiştir. Değişiklik ve iyileştirmeler için kod yapısı modüler olarak tasarlanmıştır.

## Lisans

Bu proje akademik kullanım için açık kaynak olarak sunulmuştur.

---

**Geliştirici Notu**: Bu proje, derin öğrenme ve veri artırma konularında akademik çalışmalar için kapsamlı bir başlangıç noktası sunmaktadır.
