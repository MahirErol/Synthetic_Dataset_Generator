# -*- coding: utf-8 -*-
"""
Proje Yapılandırma Ayarları

Bu modül, projenin tüm sabit değerlerini ve yapılandırma ayarlarını içerir.
Dataset yolları, augmentation parametreleri, model hiperparametreleri vb.
"""

import os

# =============================================================================
# DESTEKLENEN GÖRSEL UZANTILARI
# =============================================================================
SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# =============================================================================
# DATASET YAPILARI
# =============================================================================
# Standart train/val/test bölünmesi oranları (yüzde olarak)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Dataset alt klasörleri
DATASET_SPLITS = ['train', 'val', 'test']

# =============================================================================
# AUGMENTATION AYARLARI
# =============================================================================
# Augmentation sonrası kaydedilecek görsel formatı ve kalitesi
OUTPUT_IMAGE_FORMAT = '.jpg'
OUTPUT_IMAGE_QUALITY = 95

# =============================================================================
# ÇIKTI KLASÖR YAPILARI
# =============================================================================
# Ana çıktı klasörü
OUTPUT_BASE_DIR = 'output'

# Artırılmış dataset kayıt yolu
AUGMENTED_DATASET_DIR = os.path.join(OUTPUT_BASE_DIR, 'augmented_dataset')

# Sonuçların kaydedileceği klasör
RESULTS_DIR = 'results'

# Eğitim grafiklerinin kaydedileceği klasör
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

# =============================================================================
# MODEL AYARLARI
# =============================================================================
# Görsel boyutları (model girişi için)
IMAGE_SIZE = (224, 224)

# Renk kanalı sayısı (RGB)
CHANNELS = 3

# Varsayılan hiperparametreler
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 0.001

# =============================================================================
# EĞİTİM AYARLARI
# =============================================================================
# Erken durdurma (early stopping) sabrı
EARLY_STOPPING_PATIENCE = 10

# Model kaydetme formatı
MODEL_SAVE_FORMAT = '.pth'

# Orijinal model dosya adı
ORIGINAL_MODEL_NAME = 'model_original'

# Artırılmış model dosya adı
AUGMENTED_MODEL_NAME = 'model_augmented'

# =============================================================================
# DEĞERLENDİRME METRİKLERİ
# =============================================================================
METRICS = ['accuracy', 'precision', 'recall', 'f1_score']

# =============================================================================
# RASTGELELİK AYARLARI
# =============================================================================
# Tekrarlanabilirlik için seed değeri
RANDOM_SEED = 42
