# -*- coding: utf-8 -*-
"""
Dataset Bölme Modülü

Bu modül, düz yapıdaki datasetleri (bölünmemiş) train/val/test 
olarak böler. Eğer dataset zaten bölünmüşse, mevcut bölünmeyi korur.
"""

import os
import shutil
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from utils import print_info, print_warning, print_success, create_directory, is_image_file
from config import TRAIN_RATIO, VAL_RATIO, TEST_RATIO, DATASET_SPLITS


class DatasetSplitter:
    """
    Dataset bölme işlemleri için ana sınıf.
    
    Düz yapıdaki (bölünmemiş) datasetleri otomatik olarak
    train/val/test bölümlerine ayırır.
    """
    
    def __init__(self, dataset_path: str, output_path: str, 
                 train_ratio: float = TRAIN_RATIO,
                 val_ratio: float = VAL_RATIO,
                 test_ratio: float = TEST_RATIO,
                 random_seed: int = 42):
        """
        DatasetSplitter sınıfını başlatır.
        
        Args:
            dataset_path: Kaynak dataset yolu
            output_path: Bölünmüş datasetin kaydedileceği yol
            train_ratio: Train seti oranı (0-1 arası)
            val_ratio: Validation seti oranı (0-1 arası)
            test_ratio: Test seti oranı (0-1 arası)
            random_seed: Rastgelelik için seed değeri
        """
        self.dataset_path = os.path.abspath(dataset_path)
        self.output_path = os.path.abspath(output_path)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        
        # Oranların toplamı 1 olmalı
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Train + Val + Test oranları toplamı 1 olmalı"
        
        random.seed(random_seed)
        
        # Bölünme sonuçları
        self.split_results = defaultdict(lambda: defaultdict(list))
    
    def split(self, class_names: List[str]) -> str:
        """
        Dataset'i train/val/test olarak böler.
        
        Args:
            class_names: Dataset'teki sınıf isimleri listesi
            
        Returns:
            Bölünmüş datasetin yolu
        """
        print_info("Dataset train/val/test olarak bölünüyor...")
        
        # Çıktı klasörünü oluştur
        create_directory(self.output_path)
        
        # Her sınıf için bölünme yap
        for class_name in class_names:
            self._split_class(class_name)
        
        # Bölünme sonuçlarını yazdır
        self._print_split_summary()
        
        print_success(f"Dataset bölme tamamlandı: {self.output_path}")
        return self.output_path
    
    def _split_class(self, class_name: str) -> None:
        """
        Tek bir sınıfın görüntülerini train/val/test olarak böler.
        
        Args:
            class_name: İşlem yapılacak sınıf adı
        """
        # Sınıf klasöründeki tüm görsel dosyalarını al
        class_path = os.path.join(self.dataset_path, class_name)
        image_files = [f for f in os.listdir(class_path) if is_image_file(f)]
        
        # Rastgele karıştır
        random.shuffle(image_files)
        
        # Bölünme noktalarını hesapla
        n_total = len(image_files)
        n_train = int(n_total * self.train_ratio)
        n_val = int(n_total * self.val_ratio)
        # Kalanı test'e ver (yuvarlama hatalarını önlemek için)
        # n_test = n_total - n_train - n_val
        
        # Böl
        train_files = image_files[:n_train]
        val_files = image_files[n_train:n_train + n_val]
        test_files = image_files[n_train + n_val:]
        
        # Sonuçları kaydet
        self.split_results[class_name]['train'] = train_files
        self.split_results[class_name]['val'] = val_files
        self.split_results[class_name]['test'] = test_files
        
        # Dosyaları kopyala
        for split_name, files in [('train', train_files), 
                                   ('val', val_files), 
                                   ('test', test_files)]:
            # Hedef klasörü oluştur
            split_class_dir = os.path.join(self.output_path, split_name, class_name)
            create_directory(split_class_dir)
            
            # Dosyaları kopyala
            for filename in files:
                src = os.path.join(class_path, filename)
                dst = os.path.join(split_class_dir, filename)
                shutil.copy2(src, dst)
    
    def _print_split_summary(self) -> None:
        """
        Bölünme sonuçlarını özet olarak yazdırır.
        """
        print("\n" + "-" * 60)
        print("  BÖLÜNME ÖZETİ")
        print("-" * 60)
        
        total_train = 0
        total_val = 0
        total_test = 0
        
        for class_name in self.split_results.keys():
            n_train = len(self.split_results[class_name]['train'])
            n_val = len(self.split_results[class_name]['val'])
            n_test = len(self.split_results[class_name]['test'])
            total = n_train + n_val + n_test
            
            total_train += n_train
            total_val += n_val
            total_test += n_test
            
            print(f"  {class_name:15s} | Train: {n_train:4d} | Val: {n_val:4d} | "
                  f"Test: {n_test:4d} | Toplam: {total:4d}")
        
        grand_total = total_train + total_val + total_test
        print("-" * 60)
        print(f"  {'TOPLAM':15s} | Train: {total_train:4d} | Val: {total_val:4d} | "
              f"Test: {total_test:4d} | Toplam: {grand_total:4d}")
        print("-" * 60 + "\n")
    
    def get_split_counts(self) -> Dict[str, Dict[str, int]]:
        """
        Her sınıf ve bölünme için görsel sayılarını döndürür.
        
        Returns:
            {sınıf: {bölünme: sayı}} şeklinde iç içe sözlük
        """
        counts = {}
        for class_name, splits in self.split_results.items():
            counts[class_name] = {
                'train': len(splits['train']),
                'val': len(splits['val']),
                'test': len(splits['test'])
            }
        return counts


def prepare_dataset(dataset_path: str, output_base_dir: str, 
                   analyzer, random_seed: int = 42) -> str:
    """
    Dataset'i hazırlayan yardımcı fonksiyon.
    
    Eğer dataset zaten bölünmüşse, doğrudan orijinal yolu döndürür.
    Eğer düz yapıdaysa, bölüp yeni yolu döndürür.
    
    Args:
        dataset_path: Orijinal dataset yolu
        output_base_dir: Bölünmüş datasetin kaydedileceği ana klasör
        analyzer: DatasetAnalyzer instance (analiz sonuçları için)
        random_seed: Rastgelelik için seed
        
    Returns:
        İşlenmiş dataset yolu (bölünmüş veya orijinal)
    """
    if analyzer.has_train_val_test:
        print_info("Dataset zaten train/val/test bölünmüş, mevcut yapı kullanılıyor.")
        return dataset_path
    
    # Düz yapı - bölme yapılması gerekiyor
    print_info("Dataset düz yapıda, otomatik bölme yapılıyor...")
    
    split_output_path = os.path.join(output_base_dir, 'split_dataset')
    
    splitter = DatasetSplitter(
        dataset_path=dataset_path,
        output_path=split_output_path,
        random_seed=random_seed
    )
    
    return splitter.split(analyzer.classes)
