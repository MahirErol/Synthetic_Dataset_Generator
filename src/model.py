# -*- coding: utf-8 -*-
"""
CNN Model Modülü

Bu modül, görüntü sınıflandırma için basit ama etkili bir CNN modeli tanımlar.
PyTorch kullanılarak implemente edilmiştir.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from config import IMAGE_SIZE, CHANNELS


class SimpleCNN(nn.Module):
    """
    Basit CNN Modeli
    
    3 konvolüsyon bloğu + global average pooling + fully connected katmanlardan oluşan
    görüntü sınıflandırma modeli. Overfitting'i azaltmak için dropout kullanır.
    """
    
    def __init__(self, num_classes: int, input_channels: int = CHANNELS):
        """
        SimpleCNN modelini başlatır.
        
        Args:
            num_classes: Sınıf sayısı (çıkış boyutu)
            input_channels: Giriş kanal sayısı (RGB=3, Grayscale=1)
        """
        super(SimpleCNN, self).__init__()
        
        # Konvolüsyon Bloğu 1 - Daha fazla filtre
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 224 -> 112
            nn.Dropout2d(0.3)
        )
        
        # Konvolüsyon Bloğu 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 112 -> 56
            nn.Dropout2d(0.3)
        )
        
        # Konvolüsyon Bloğu 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 56 -> 28
            nn.Dropout2d(0.4)
        )
        
        # Konvolüsyon Bloğu 4 - Ekstra katman
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28 -> 14
            nn.Dropout2d(0.4)
        )
        
        # Konvolüsyon Bloğu 5 - Ekstra
        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14 -> 7
            nn.Dropout2d(0.5)
        )
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully Connected Katmanlar - Daha geniş
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Ağırlıkları başlat
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Model ağırlıklarını He initialization ile başlatır.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        İleri yayılım (forward pass).
        
        Args:
            x: Giriş tensörü (batch, channels, height, width)
            
        Returns:
            Sınıf skorları (batch, num_classes)
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.global_avg_pool(x)
        x = self.fc(x)
        return x


class LightweightCNN(nn.Module):
    """
    Hafif CNN Modeli
    
    Daha az parametreyle daha hızlı eğitim için hafif bir alternatif.
    Daha küçük datasetler veya hızlı prototipleme için uygundur.
    """
    
    def __init__(self, num_classes: int, input_channels: int = CHANNELS):
        """
        LightweightCNN modelini başlatır.
        
        Args:
            num_classes: Sınıf sayısı
            input_channels: Giriş kanal sayısı
        """
        super(LightweightCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Blok 1
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 224 -> 112
            
            # Blok 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112 -> 56
            
            # Blok 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56 -> 28
            
            # Blok 4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))  # 28 -> 4
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        """
        İleri yayılım.
        
        Args:
            x: Giriş tensörü
            
        Returns:
            Sınıf skorları
        """
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_model(num_classes: int, model_type: str = 'simple') -> nn.Module:
    """
    Model oluşturan fabrika fonksiyonu.
    
    Args:
        num_classes: Sınıf sayısı
        model_type: Model tipi ('simple' veya 'lightweight')
        
    Returns:
        Oluşturulan model
    """
    if model_type == 'simple':
        return SimpleCNN(num_classes=num_classes)
    elif model_type == 'lightweight':
        return LightweightCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Bilinmeyen model tipi: {model_type}")


def count_parameters(model: nn.Module) -> int:
    """
    Modeldeki toplam eğitilebilir parametre sayısını döndürür.
    
    Args:
        model: PyTorch modeli
        
    Returns:
        Parametre sayısı
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """
    Kullanılabilir cihazı (GPU veya CPU) döndürür.
    
    Returns:
        torch.device nesnesi
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"[BİLGİ] GPU kullanılıyor: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("[BİLGİ] CPU kullanılıyor")
    
    return device
