# -*- coding: utf-8 -*-
"""
Dataset Analiz Modülü

Bu modül, verilen dataset klasörünü analiz eder.
Sınıf isimlerini tespit eder, her sınıftaki görsel sayısını sayar
ve dataset yapısını (train/val/test var mı yok mu) belirler.
"""

import os
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import xml.etree.ElementTree as ET

from utils import print_info, print_warning, is_image_file


class DatasetAnalyzer:
    """
    Dataset analizi için ana sınıf.
    
    Bu sınıf, verilen dataset yolunu tarar, sınıfları tespit eder
    ve her sınıftaki görsel sayılarını analiz eder.
    """
    
    def __init__(self, dataset_path: str):
        """
        DatasetAnalyzer sınıfını başlatır.
        
        Args:
            dataset_path: Analiz edilecek dataset klasörünün yolu
        """
        self.dataset_path = os.path.abspath(dataset_path)
        self.classes: List[str] = []
        self.class_counts: Dict[str, Dict[str, int]] = {}
        self.structure: str = "unknown"  # 'split', 'flat' veya 'voc'
        self.has_train_val_test: bool = False
        
    def analyze(self) -> Dict:
        """
        Dataset'i analiz eder ve sonuçları döndürür.
        
        Returns:
            Analiz sonuçlarını içeren sözlük
            {
                'classes': sınıf isimleri listesi,
                'structure': dataset yapısı ('split' veya 'flat'),
                'class_counts': her sınıf ve bölünmedeki görsel sayıları,
                'total_images': toplam görsel sayısı
            }
        """
        print_info(f"Dataset analiz ediliyor: {self.dataset_path}")
        
        # Dataset yapısını belirle (train/val/test var mı?)
        self._detect_structure()
        
        # Sınıfları ve görsel sayılarını tespit et
        if self.structure == 'voc':
            self._analyze_voc_structure()
        elif self.has_train_val_test:
            self._analyze_split_structure()
        else:
            self._analyze_flat_structure()
        
        # Sonuçları derle
        results = {
            'classes': self.classes,
            'structure': self.structure,
            'class_counts': self.class_counts,
            'total_images': self._calculate_total_images()
        }
        
        return results
    
    def _detect_structure(self) -> None:
        """
        Dataset klasör yapısını tespit eder.
        train/val/test alt klasörleri var mı kontrol eder.
        """
        # Olası bölünme klasörlerini kontrol et
        possible_splits = ['train', 'val', 'validation', 'test']
        found_splits = []
        
        for split in possible_splits:
            split_path = os.path.join(self.dataset_path, split)
            if os.path.isdir(split_path):
                found_splits.append(split)
        
        # Pascal VOC formatı kontrolü (images + annotations + xml dosyaları)
        images_dir = os.path.join(self.dataset_path, 'images')
        annotations_dir = os.path.join(self.dataset_path, 'annotations')
        has_voc_xml = False
        if os.path.isdir(annotations_dir):
            for file_name in os.listdir(annotations_dir):
                if file_name.lower().endswith('.xml'):
                    has_voc_xml = True
                    break
        
        if os.path.isdir(images_dir) and os.path.isdir(annotations_dir) and has_voc_xml:
            self.has_train_val_test = False
            self.structure = 'voc'
            print_info("Dataset yapısı: Pascal VOC (images + annotations)")
        # Eğer train klasörü varsa, bu split yapısıdır
        elif 'train' in found_splits:
            self.has_train_val_test = True
            self.structure = 'split'
            print_info(f"Dataset yapısı: Train/Val/Test bölünmüş yapı ({found_splits})")
        else:
            self.has_train_val_test = False
            self.structure = 'flat'
            print_info("Dataset yapısı: Düz yapı (bölünme yok, sadece sınıf klasörleri)")
    
    def _analyze_split_structure(self) -> None:
        """
        Train/val/test bölünmüş yapısını analiz eder.
        train klasöründeki sınıfları ve her bölünmedeki görsel sayılarını sayar.
        """
        # Train klasöründeki sınıfları tespit et (ana sınıf listesi)
        train_path = os.path.join(self.dataset_path, 'train')
        if not os.path.exists(train_path):
            print_warning("Train klasörü bulunamadı!")
            return
        
        # Sadece klasör olanları al (sınıf isimleri)
        self.classes = sorted([d for d in os.listdir(train_path) 
                               if os.path.isdir(os.path.join(train_path, d))])
        
        print_info(f"Tespit edilen sınıf sayısı: {len(self.classes)}")
        
        # Her sınıf için görsel sayılarını say
        for class_name in self.classes:
            self.class_counts[class_name] = {}
            
            # Her bölünme (train, val, test) için say
            for split in ['train', 'val', 'validation', 'test']:
                split_path = os.path.join(self.dataset_path, split, class_name)
                if os.path.exists(split_path):
                    count = self._count_images_in_folder(split_path)
                    self.class_counts[class_name][split] = count
    
    def _analyze_flat_structure(self) -> None:
        """
        Düz yapıyı (bölünme olmadan) analiz eder.
        Sadece sınıf klasörlerini bulur ve görsel sayılarını sayar.
        """
        # Doğrudan alt klasörleri sınıf olarak al
        self.classes = sorted([d for d in os.listdir(self.dataset_path) 
                               if os.path.isdir(os.path.join(self.dataset_path, d))])
        
        print_info(f"Tespit edilen sınıf sayısı: {len(self.classes)}")
        
        # Her sınıf için görsel sayısını say
        for class_name in self.classes:
            class_path = os.path.join(self.dataset_path, class_name)
            count = self._count_images_in_folder(class_path)
            # Düz yapıda tüm görüntüler 'all' anahtarı altında
            self.class_counts[class_name] = {'all': count}
    
    def _analyze_voc_structure(self) -> None:
        """
        Pascal VOC yapısını analiz eder.
        XML annotation dosyalarından sınıf dağılımını çıkarır.
        """
        annotations_path = os.path.join(self.dataset_path, 'annotations')
        class_counter = defaultdict(int)
        
        for file_name in os.listdir(annotations_path):
            if not file_name.lower().endswith('.xml'):
                continue
            xml_path = os.path.join(annotations_path, file_name)
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                for obj in root.findall('object'):
                    name_el = obj.find('name')
                    if name_el is None or not name_el.text:
                        continue
                    class_name = name_el.text.strip()
                    if class_name:
                        class_counter[class_name] += 1
            except Exception:
                continue
        
        self.classes = sorted(class_counter.keys())
        print_info(f"Tespit edilen sınıf sayısı: {len(self.classes)}")
        
        for class_name in self.classes:
            self.class_counts[class_name] = {'all': class_counter[class_name]}
    
    def _count_images_in_folder(self, folder_path: str) -> int:
        """
        Belirtilen klasördeki görsel sayısını döndürür.
        
        Args:
            folder_path: Sayım yapılacak klasör
            
        Returns:
            Görsel sayısı
        """
        if not os.path.exists(folder_path):
            return 0
        
        count = 0
        for filename in os.listdir(folder_path):
            if is_image_file(filename):
                count += 1
        
        return count
    
    def _calculate_total_images(self) -> int:
        """
        Dataset'teki toplam görsel sayısını hesaplar.
        
        Returns:
            Toplam görsel sayısı
        """
        total = 0
        for class_name, splits in self.class_counts.items():
            total += sum(splits.values())
        return total
    
    def print_summary(self) -> None:
        """
        Analiz sonuçlarını terminalde özet olarak yazdırır.
        """
        print("\n" + "-" * 70)
        print("  DATASET ÖZETİ")
        print("-" * 70)
        
        print(f"Dataset yolu: {self.dataset_path}")
        print(f"Yapı: {self.structure}")
        print(f"Sınıf sayısı: {len(self.classes)}")
        print(f"Toplam görsel: {self._calculate_total_images()}")
        print()
        
        # Her sınıf için detaylı bilgi
        print("Sınıf Dağılımı:")
        print("-" * 40)
        
        for class_name in self.classes:
            counts = self.class_counts[class_name]
            if self.has_train_val_test:
                train_count = counts.get('train', 0)
                val_count = counts.get('val', counts.get('validation', 0))
                test_count = counts.get('test', 0)
                total = train_count + val_count + test_count
                print(f"  {class_name:20s} | Toplam: {total:4d} | "
                      f"Train: {train_count:4d} | Val: {val_count:4d} | Test: {test_count:4d}")
            else:
                total = counts.get('all', 0)
                print(f"  {class_name:20s} | Toplam: {total:4d}")
        
        print("-" * 70 + "\n")
    
    def get_train_counts(self) -> Dict[str, int]:
        """
        Her sınıf için train setindeki görsel sayısını döndürür.
        
        Returns:
            {sınıf_adı: train_görsel_sayısı} şeklinde sözlük
        """
        train_counts = {}
        for class_name in self.classes:
            if self.has_train_val_test:
                train_counts[class_name] = self.class_counts[class_name].get('train', 0)
            else:
                # Düz yapıdaysa, otomatik bölünme yapılacak
                # Bu durumda tüm görüntüler train olarak kabul edilir
                train_counts[class_name] = self.class_counts[class_name].get('all', 0)
        return train_counts


def analyze_dataset(dataset_path: str) -> Tuple[DatasetAnalyzer, Dict]:
    """
    Dataset'i analiz eden yardımcı fonksiyon.
    
    Args:
        dataset_path: Analiz edilecek dataset yolu
        
    Returns:
        (DatasetAnalyzer instance, analiz sonuçları) tuple'ı
    """
    analyzer = DatasetAnalyzer(dataset_path)
    results = analyzer.analyze()
    analyzer.print_summary()
    return analyzer, results
