# -*- coding: utf-8 -*-
"""
Sentetik Veri Artırma Modülü

Bu modül, Albumentations kütüphanesi kullanarak görüntüleri
çeşitli augmentation teknikleriyle artırır.
Sadece train setindeki görüntüleri artırır.
"""

import os
import cv2
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import shutil

# Albumentations import
import albumentations as A
from albumentations.core.composition import OneOf

from utils import (print_info, print_warning, print_success, create_directory, 
                   is_image_file, get_unique_filename)
from config import (OUTPUT_IMAGE_FORMAT, OUTPUT_IMAGE_QUALITY, AUGMENTED_DATASET_DIR,
                    SUPPORTED_EXTENSIONS)


class ImageAugmenter:
    """
    Görüntü artırma işlemleri için ana sınıf.
    
    Albumentations kullanarak görüntülere çeşitli augmentation
    işlemleri uygular ve hedef sayıya ulaşana kadar yeni görüntüler üretir.
    """
    
    def __init__(
        self,
        target_count: int = None,
        multiplier: float = None,
        mode: str = "generalization",
        random_seed: int = 42
    ):
        """
        ImageAugmenter sınıfını başlatır.
        
        Args:
            target_count: Her sınıf için sabit hedef görsel sayısı
            multiplier: Her sınıf için mevcut train sayısına uygulanacak çarpan (örn: 2.0 -> 2x)
            mode: Artırma modu ('generalization' veya 'balanced')
            random_seed: Rastgelelik için seed değeri
        """
        self.target_count = target_count
        self.multiplier = multiplier
        self.mode = mode
        self.random_seed = random_seed
        self.max_train_count = 0
        
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        # Augmentation pipeline'ı oluştur
        self.transform = self._create_transform_pipeline()
        
        # İstatistikler
        self.augmentation_stats = defaultdict(int)
    
    def _create_transform_pipeline(self) -> A.Compose:
        """
        Albumentations augmentation pipeline'ı oluşturur.
        
        İstenen augmentation teknikleri:
        - HorizontalFlip
        - Rotate
        - RandomBrightnessContrast
        - Blur
        - GaussNoise
        - ShiftScaleRotate
        
        Not: Boyutlandırma eğitim aşamasında yapılır; offline artırma orijinal
        çözünürlüğü korur.
        
        Returns:
            Albumentations Compose nesnesi
        """
        transform = A.Compose([
            # 1. Yatay çevirme (Horizontal Flip)
            A.HorizontalFlip(p=0.5),
            
            # 2. Hafif döndürme (Rotate)
            A.Rotate(limit=15, p=0.4, border_mode=cv2.BORDER_REFLECT_101),
            
            # 3. Parlaklık ve kontrast ayarı
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.4
            ),
            
            # 4. Bulanıklık (Blur) veya Gauss Noise - ikisinden biri
            OneOf([
                A.Blur(blur_limit=3, p=1.0),
                A.GaussNoise(p=1.0),
            ], p=0.2),
            
            # 5. Öteleme, ölçekleme ve döndürme (Shift-Scale-Rotate)
            A.ShiftScaleRotate(
                shift_limit=0.08,
                scale_limit=0.08,
                rotate_limit=10,
                p=0.4,
                border_mode=cv2.BORDER_REFLECT_101
            ),
        ])
        
        return transform
    
    def augment_dataset(self, dataset_path: str, output_path: str,
                       class_names: List[str], train_counts: Dict[str, int]) -> str:
        """
        Dataset'teki train görüntülerini artırır.
        
        Args:
            dataset_path: Kaynak dataset yolu (bölünmüş yapı)
            output_path: Artırılmış datasetin kaydedileceği yol
            class_names: Sınıf isimleri listesi
            train_counts: Her sınıf için mevcut train görsel sayıları
            
        Returns:
            Artırılmış dataset yolu
        """
        print_info(f"Veri artırma başlatılıyor...")
        if self.multiplier is not None:
            if self.mode == "balanced":
                print_info(f"Hedef: Sınıfları dengele + {self.multiplier}x ölçek")
            else:
                print_info(f"Hedef: Her sınıf için {self.multiplier}x artış")
        else:
            print_info(f"Hedef: Her sınıf için {self.target_count} görsel")
        print_info(f"Kaynak: {dataset_path}")
        print_info(f"Hedef: {output_path}")
        
        # Çıktı klasörünü oluştur
        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        create_directory(output_path)
        self.max_train_count = max(train_counts.values()) if train_counts else 0
        
        # Eksik val klasörü kontrolü - train'den val oluştur
        val_exists = os.path.exists(os.path.join(dataset_path, 'val'))
        test_exists = os.path.exists(os.path.join(dataset_path, 'test'))
        
        if not val_exists and test_exists:
            print_warning("Val klasörü bulunamadı, val için test klasörü kullanılacak")
        elif not val_exists and not test_exists:
            print_warning("Val ve test klasörleri bulunamadı, train'den %20 val ayırılacak")
        
        # Her bölüm için (train, val, test)
        splits_to_process = ['train', 'val', 'test']
        
        for split in splits_to_process:
            split_input = os.path.join(dataset_path, split)
            split_output = os.path.join(output_path, split)
            
            if not os.path.exists(split_input):
                # Val yoksa ve test varsa, test kullan
                if split == 'val' and test_exists:
                    split_input = os.path.join(dataset_path, 'test')
                    print_info(f"Val için test klasörü kullanılıyor")
                else:
                    print_warning(f"{split} klasörü bulunamadı, atlanıyor...")
                    continue
            
            create_directory(split_output)
            
            # Her sınıf için işlem yap
            for class_name in class_names:
                class_input = os.path.join(split_input, class_name)
                class_output = os.path.join(split_output, class_name)
                
                # Sınıf klasörü yoksa oluştur
                if not os.path.exists(class_input):
                    if split == 'train':
                        # Train için sınıf klasörü şart
                        print_warning(f"  {class_name} train klasörü bulunamadı, atlanıyor...")
                        continue
                    else:
                        # Val/test için boş klasör oluştur
                        create_directory(class_output)
                        continue
                
                create_directory(class_output)
                
                if split == 'train':
                    class_target = self._get_target_for_class(class_name, train_counts.get(class_name, 0))
                    # Sadece train setini artır
                    self._augment_class_train(
                        class_input, class_output, class_name, 
                        train_counts.get(class_name, 0),
                        class_target
                    )
                else:
                    # Val ve test setlerini olduğu gibi kopyala
                    self._copy_class_as_is(class_input, class_output, class_name)
        
        # İstatistikleri yazdır
        self._print_augmentation_summary(class_names, train_counts)
        
        print_success(f"Veri artırma tamamlandı: {output_path}")
        return output_path
    
    def _get_target_for_class(self, class_name: str, current_count: int) -> int:
        """
        Bir sınıf için hedef görsel sayısını belirler.
        """
        if self.multiplier is not None:
            if self.mode == "balanced":
                # Dengesiz veri için küçük sınıfları büyüterek dengele, sonra ölçekle.
                balanced_target = max(current_count, self.max_train_count)
                return max(current_count, int(round(balanced_target * self.multiplier)))
            return max(current_count, int(round(current_count * self.multiplier)))
        return self.target_count

    def _augment_class_train(self, input_dir: str, output_dir: str,
                             class_name: str, current_count: int, target_count: int) -> None:
        """
        Bir sınıfın train görüntülerini hedef sayıya tamamlayacak şekilde artırır.

        Args:
            input_dir: Giriş klasörü (orijinal train görüntüleri)
            output_dir: Çıkış klasörü (artırılmış görüntüler)
            class_name: Sınıf adı
            current_count: Mevcut görsel sayısı
        """
        # Mevcut görsel dosyalarını al
        all_files = os.listdir(input_dir)
        image_files = [f for f in all_files if is_image_file(f)]

        print_info(f"    {class_name}: {len(image_files)} görsel bulundu (toplam {len(all_files)} dosya)")
        
        if current_count >= target_count:
            # Hedef sayıya zaten ulaşılmış veya aşılmış
            print_info(f"  {class_name}: Mevcut {current_count} >= Hedef {target_count}")
            print_info(f"    Orijinal görüntüler kopyalanıyor, augmentation yapılmıyor.")
            
            # Sadece kopyala
            for filename in image_files:
                src = os.path.join(input_dir, filename)
                dst = os.path.join(output_dir, filename)
                shutil.copy2(src, dst)
            return
        
        # Kaç yeni görsel üretilecek
        needed = target_count - current_count
        print_info(f"  {class_name}: {current_count} -> {target_count} "
                   f"({needed} yeni görsel üretilecek)")
        
        # Önce tüm orijinal görüntüleri kopyala
        for filename in image_files:
            src = os.path.join(input_dir, filename)
            dst = os.path.join(output_dir, filename)
            shutil.copy2(src, dst)
        
        # Yeni görüntüler üret
        images_created = 0
        iteration = 0
        max_iterations = needed * 3  # Sonsuz döngüden kaçınmak için
        
        while images_created < needed and iteration < max_iterations:
            # Rastgele bir kaynak görsel seç
            source_file = random.choice(image_files)
            source_path = os.path.join(input_dir, source_file)
            
            # Görseli oku
            image = cv2.imread(source_path)
            if image is None:
                print_warning(f"    Görsel okunamadı: {source_file}")
                iteration += 1
                continue
            
            # BGR'den RGB'ye dönüştür (Albumentations için)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Augmentation uygula
            augmented = self.transform(image=image)
            aug_image = augmented['image']
            
            # RGB'den BGR'ye geri dönüştür (OpenCV için)
            aug_image = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
            
            # Benzersiz isim oluştur
            base_name = f"aug_{class_name}_{images_created:05d}"
            output_path = get_unique_filename(output_dir, base_name, OUTPUT_IMAGE_FORMAT)
            
            # Kaydet
            cv2.imwrite(output_path, aug_image, 
                       [cv2.IMWRITE_JPEG_QUALITY, OUTPUT_IMAGE_QUALITY])
            
            images_created += 1
            self.augmentation_stats[class_name] += 1
            iteration += 1
        
        if images_created < needed:
            print_warning(f"    {class_name}: Sadece {images_created}/{needed} "
                         f"görsel üretilebildi")
    
    def _copy_class_as_is(self, input_dir: str, output_dir: str, 
                          class_name: str) -> None:
        """
        Bir sınıfın görüntülerini olduğu gibi kopyalar (augmentation yok).
        Val ve test setleri için kullanılır.
        
        Args:
            input_dir: Giriş klasörü
            output_dir: Çıkış klasörü
            class_name: Sınıf adı
        """
        if not os.path.exists(input_dir):
            return
        
        image_files = [f for f in os.listdir(input_dir) if is_image_file(f)]
        
        for filename in image_files:
            src = os.path.join(input_dir, filename)
            dst = os.path.join(output_dir, filename)
            shutil.copy2(src, dst)
    
    def _print_augmentation_summary(self, class_names: List[str], 
                                    train_counts: Dict[str, int]) -> None:
        """
        Artırma işlemi sonuçlarını özet olarak yazdırır.
        """
        print("\n" + "-" * 70)
        print("  VERİ ARTIRMA ÖZETİ")
        print("-" * 70)
        
        total_original = 0
        total_new = 0
        
        for class_name in class_names:
            original = train_counts.get(class_name, 0)
            new = self.augmentation_stats[class_name]
            target = self._get_target_for_class(class_name, original)
            final = original if original >= target else target
            
            total_original += original
            total_new += new
            
            if new > 0:
                print(f"  {class_name:20s} | Orijinal: {original:4d} | "
                      f"Yeni: {new:4d} | Son: {final:4d}")
            else:
                print(f"  {class_name:20s} | Orijinal: {original:4d} | "
                      f"Değişiklik yok (hedef zaten var)")
        
        print("-" * 70)
        print(f"  {'TOPLAM':20s} | Orijinal: {total_original:4d} | "
              f"Yeni: {total_new:4d}")
        print("-" * 70 + "\n")


def augment_dataset(dataset_path: str, output_path: str,
                   class_names: List[str], train_counts: Dict[str, int],
                   target_count: int = None, multiplier: float = None,
                   mode: str = "generalization",
                   random_seed: int = 42) -> str:
    """
    Dataset artırma işlemini çalıştıran yardımcı fonksiyon.
    
    Args:
        dataset_path: Kaynak dataset yolu
        output_path: Çıkış yolu
        class_names: Sınıf isimleri
        train_counts: Train görsel sayıları
        target_count: Sabit hedef görsel sayısı
        multiplier: Çarpan tabanlı artırma oranı (örn: 2.0 -> 2x)
        mode: Artırma modu ('generalization' veya 'balanced')
        random_seed: Rastgelelik seed'i
        
    Returns:
        Artırılmış dataset yolu
    """
    augmenter = ImageAugmenter(
        target_count=target_count,
        multiplier=multiplier,
        mode=mode,
        random_seed=random_seed
    )
    return augmenter.augment_dataset(dataset_path, output_path, class_names, train_counts)
