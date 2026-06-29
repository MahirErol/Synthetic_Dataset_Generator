# -*- coding: utf-8 -*-
"""
Model Eğitim Modülü

Bu modül, CNN modelinin eğitim sürecini yönetir.
PyTorch DataLoader ve optimizasyon fonksiyonlarını kullanır.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from utils import print_info, print_success, print_warning, print_error, print_section
from model import create_model, count_parameters, get_device
from config import (IMAGE_SIZE, DEFAULT_LEARNING_RATE, DEFAULT_EPOCHS, 
                    DEFAULT_BATCH_SIZE, EARLY_STOPPING_PATIENCE, MODEL_SAVE_FORMAT,
                    ORIGINAL_MODEL_NAME, AUGMENTED_MODEL_NAME)


class ImageDataset(Dataset):
    """
    Özel Dataset Sınıfı
    
    PyTorch'un Dataset sınıfından türeyen, klasör yapısından
    görüntüleri yükleyen özel dataset sınıfı.
    """
    
    def __init__(self, root_dir: str, transform=None):
        """
        ImageDataset sınıfını başlatır.
        
        Args:
            root_dir: Dataset kök klasörü (train/val/test)
            transform: Uygulanacak görüntü dönüşümleri
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
        self._load_samples()
    
    def _load_samples(self):
        """
        Dataset klasöründen örnekleri yükler.
        """
        # Sınıf klasörlerini bul
        classes = sorted([d for d in os.listdir(self.root_dir) 
                         if os.path.isdir(os.path.join(self.root_dir, d))])
        
        # Sınıf indeksleri oluştur
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        # Sınıf sayımları için
        class_counts = {cls: 0 for cls in classes}
        
        # Tüm örnekleri topla
        for class_name in classes:
            class_dir = os.path.join(self.root_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                    filepath = os.path.join(class_dir, filename)
                    self.samples.append((filepath, class_idx))
                    class_counts[class_name] += 1
        
        # Sınıf ağırlıklarını hesapla (imbalanced dataset için)
        self.class_weights = None
        if len(classes) > 1:
            counts = [class_counts[cls] for cls in classes]
            total = sum(counts)
            if total > 0:
                # Ters frekans ağırlığı: n_samples / (n_classes * count)
                weights = [total / (len(classes) * c) if c > 0 else 1.0 for c in counts]
                self.class_weights = torch.tensor(weights, dtype=torch.float32)
                
                # Bilgi yazdır
                print_info(f"Sınıf dağılımı: {dict(zip(classes, counts))}")
                print_info(f"Sınıf ağırlıkları (imbalanced düzeltme): {dict(zip(classes, [f'{w:.2f}' for w in weights]))}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        
        # Görüntüyü aç
        image = Image.open(filepath).convert('RGB')
        
        # Dönüşümleri uygula
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_num_classes(self):
        return len(self.class_to_idx)


def get_transforms(is_training: bool = True, augmentation_mode: str = 'none') -> transforms.Compose:
    """
    Görüntü dönüşümlerini oluşturur.
    
    Args:
        is_training: Eğitim için mi (augmentation uygula) yoksa test için mi
        
    Returns:
        transforms.Compose nesnesi
    """
    if is_training:
        if augmentation_mode == 'light':
            return transforms.Compose([
                transforms.Resize(IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        if augmentation_mode == 'strong':
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        return transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])


class ModelTrainer:
    """
    Model eğitimi için ana sınıf.
    """
    
    def __init__(self, dataset_path: str, model_name: str,
                 epochs: int = DEFAULT_EPOCHS,
                 batch_size: int = DEFAULT_BATCH_SIZE,
                 learning_rate: float = DEFAULT_LEARNING_RATE,
                 train_augmentation_mode: str = 'none',
                 device: Optional[torch.device] = None):
        """
        ModelTrainer sınıfını başlatır.
        
        Args:
            dataset_path: Dataset yolu (train/val/test içermeli)
            model_name: Model adı (kaydetme için)
            epochs: Eğitim epoch sayısı
            batch_size: Batch boyutu
            learning_rate: Öğrenme oranı
            device: Kullanılacak cihaz (None ise otomatik seçilir)
        """
        self.dataset_path = dataset_path
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.train_augmentation_mode = train_augmentation_mode
        self.device = device if device else get_device()
        
        # Dataset'leri yükle
        self.train_loader, self.val_loader, self.num_classes, class_weights = self._load_datasets()
        
        # Model oluştur
        self.model = create_model(num_classes=self.num_classes).to(self.device)
        
        # Optimizasyon - sınıf ağırlıkları ile (imbalanced dataset düzeltmesi)
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            print_info(f"Imbalanced dataset düzeltmesi aktif - sınıf ağırlıkları kullanılıyor")
        else:
            self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        # Cosine Annealing scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        
        # Eğitim geçmişi
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        # En iyi model takibi
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        
        # Model parametre sayısı
        print_info(f"Model parametre sayısı: {count_parameters(self.model):,}")
    
    def _load_datasets(self) -> Tuple[DataLoader, DataLoader, int, torch.Tensor]:
        """
        Dataset'leri yükler ve DataLoader'ları oluşturur.
        
        Returns:
            (train_loader, val_loader, num_classes, class_weights) tuple'ı
        """
        train_dir = os.path.join(self.dataset_path, 'train')
        val_dir = os.path.join(self.dataset_path, 'val')
        test_dir = os.path.join(self.dataset_path, 'test')
        
        # Val klasörü yoksa test klasörünü kullan
        if not os.path.exists(val_dir):
            if os.path.exists(test_dir):
                print_warning(f"Val klasörü bulunamadı, test klasörü kullanılıyor: {test_dir}")
                val_dir = test_dir
            else:
                print_error(f"Ne val ne test klasörü bulunamadı!")
                raise FileNotFoundError(f"Validation/Test klasörü bulunamadı: {self.dataset_path}")
        
        # Dataset'leri oluştur
        train_dataset = ImageDataset(
            train_dir,
            transform=get_transforms(is_training=True, augmentation_mode=self.train_augmentation_mode)
        )
        val_dataset = ImageDataset(val_dir, transform=get_transforms(is_training=False))
        
        num_classes = train_dataset.get_num_classes()
        print_info(f"Sınıf sayısı: {num_classes}")
        print_info(f"Train örnek sayısı: {len(train_dataset)}")
        print_info(f"Validation örnek sayısı: {len(val_dataset)}")
        print_info(f"Eğitim augmentation modu: {self.train_augmentation_mode}")
        
        # DataLoader'ları oluştur
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # Windows'ta sorun çıkarmaması için
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        # Sınıf ağırlıklarını al (imbalanced dataset düzeltmesi için)
        class_weights = train_dataset.class_weights
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        
        return train_loader, val_loader, num_classes, class_weights
    
    def train(self) -> Dict:
        """
        Modeli eğitir.
        
        Returns:
            Eğitim geçmişi sözlüğü
        """
        print_section(f"MODEL EĞİTİMİ: {self.model_name}")
        print_info(f"Epoch: {self.epochs}, Batch Size: {self.batch_size}, LR: {self.learning_rate}")
        
        start_time = time.time()
        
        for epoch in range(self.epochs):
            # Eğitim aşaması
            train_loss, train_acc = self._train_epoch()
            
            # Doğrulama aşaması
            val_loss, val_acc = self._validate_epoch()
            
            # Geçmişe kaydet
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Öğrenme oranı scheduler'ını güncelle (CosineAnnealing)
            self.scheduler.step(epoch)
            
            # İlerlemeyi yazdır
            print(f"Epoch [{epoch+1:3d}/{self.epochs:3d}] | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
            # En iyi modeli kaydet
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc = val_acc
                self.epochs_without_improvement = 0
                self._save_checkpoint(is_best=True)
            else:
                self.epochs_without_improvement += 1
            
            # Erken durdurma kontrolü
            if self.epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print_warning(f"Erken durdurma: {epoch+1}. epoch'ta durduruldu")
                break
        
        elapsed_time = time.time() - start_time
        print_success(f"Eğitim tamamlandı! Süre: {elapsed_time:.2f} saniye")
        print_info(f"En iyi validation accuracy: {self.best_val_acc:.4f}")
        
        # En iyi modeli yükle
        self._load_best_model()
        
        return self.history
    
    def _train_epoch(self) -> Tuple[float, float]:
        """
        Bir epoch boyunca eğitim yapar.
        
        Returns:
            (ortalama_loss, accuracy) tuple'ı
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Gradyanları sıfırla
            self.optimizer.zero_grad()
            
            # İleri yayılım
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Geri yayılım
            loss.backward()
            self.optimizer.step()
            
            # İstatistikler
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        avg_loss = running_loss / len(self.train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _validate_epoch(self) -> Tuple[float, float]:
        """
        Bir epoch boyunca doğrulama yapar.
        
        Returns:
            (ortalama_loss, accuracy) tuple'ı
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # İleri yayılım
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # İstatistikler
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = running_loss / len(self.val_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _save_checkpoint(self, is_best: bool = False) -> None:
        """
        Model checkpoint'ini kaydeder.
        
        Args:
            is_best: En iyi model mi
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }
        
        # Son checkpoint'i kaydet
        checkpoint_path = f"{self.model_name}_checkpoint.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # En iyi modeli kaydet
        if is_best:
            best_path = f"{self.model_name}_best.pth"
            torch.save(checkpoint, best_path)
    
    def _load_best_model(self) -> None:
        """
        En iyi modeli yükler.
        """
        best_path = f"{self.model_name}_best.pth"
        if os.path.exists(best_path):
            checkpoint = torch.load(best_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
    
    def save_model(self, output_dir: str) -> str:
        """
        Modeli belirtilen klasöre kaydeder.
        
        Args:
            output_dir: Kayıt klasörü
            
        Returns:
            Kaydedilen dosya yolu
        """
        os.makedirs(output_dir, exist_ok=True)
        model_path = os.path.join(output_dir, f"{self.model_name}.pth")
        torch.save(self.model.state_dict(), model_path)
        print_success(f"Model kaydedildi: {model_path}")
        return model_path
    
    def load_model(self, model_path: str) -> None:
        """
        Modeli belirtilen yoldan yükler.
        
        Args:
            model_path: Model dosya yolu
        """
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        print_info(f"Model yüklendi: {model_path}")


def train_model(dataset_path: str, model_name: str,
                epochs: int = DEFAULT_EPOCHS,
                batch_size: int = DEFAULT_BATCH_SIZE,
                learning_rate: float = DEFAULT_LEARNING_RATE,
                train_augmentation_mode: str = 'none',
                device: Optional[torch.device] = None) -> Tuple[nn.Module, Dict]:
    """
    Model eğitimini çalıştıran yardımcı fonksiyon.
    
    Args:
        dataset_path: Dataset yolu
        model_name: Model adı
        epochs: Epoch sayısı
        batch_size: Batch boyutu
        learning_rate: Öğrenme oranı
        train_augmentation_mode: Eğitimde uygulanacak online augmentation modu
        device: Kullanılacak cihaz
        
    Returns:
        (model, history) tuple'ı
    """
    trainer = ModelTrainer(
        dataset_path=dataset_path,
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        train_augmentation_mode=train_augmentation_mode,
        device=device
    )
    
    history = trainer.train()
    
    return trainer.model, history
