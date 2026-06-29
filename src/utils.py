# -*- coding: utf-8 -*-
"""
Yardımcı Fonksiyonlar Modülü

Bu modül, proje genelinde kullanılan ortak yardımcı fonksiyonları içerir.
Klasör oluşturma, loglama, dosya işlemleri vb. işlevler burada tanımlanır.
"""

import os
import json
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional


def create_directory(path: str) -> None:
    """
    Belirtilen yolda klasör oluşturur.
    Klasör zaten varsa hata vermez.
    
    Args:
        path: Oluşturulacak klasörün yolu
    """
    os.makedirs(path, exist_ok=True)


def ensure_output_directories() -> None:
    """
    Proje için gerekli tüm çıktı klasörlerini oluşturur.
    """
    from config import OUTPUT_BASE_DIR, AUGMENTED_DATASET_DIR, RESULTS_DIR, PLOTS_DIR
    
    create_directory(OUTPUT_BASE_DIR)
    create_directory(AUGMENTED_DATASET_DIR)
    create_directory(RESULTS_DIR)
    create_directory(PLOTS_DIR)


def validate_dataset_path(dataset_path: str) -> bool:
    """
    Dataset yolunun geçerli olup olmadığını kontrol eder.
    
    Args:
        dataset_path: Kontrol edilecek dataset yolu
        
    Returns:
        bool: Yol geçerli ise True, değilse False
    """
    if not os.path.exists(dataset_path):
        print(f"[HATA] Belirtilen dataset yolu bulunamadı: {dataset_path}")
        return False
    
    if not os.path.isdir(dataset_path):
        print(f"[HATA] Belirtilen yol bir klasör değil: {dataset_path}")
        return False
    
    return True


def is_image_file(filename: str) -> bool:
    """
    Dosyanın desteklenen bir görsel dosyası olup olmadığını kontrol eder.
    
    Args:
        filename: Kontrol edilecek dosya adı
        
    Returns:
        bool: Dosya desteklenen görsel formatındaysa True
    """
    from config import SUPPORTED_EXTENSIONS
    return filename.lower().endswith(SUPPORTED_EXTENSIONS)


def set_random_seeds(seed: int = 42) -> None:
    """
    Tekrarlanabilir sonuçlar için rastgelelik seed'lerini ayarlar.
    
    Args:
        seed: Kullanılacak seed değeri
    """
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch seed'leri (eğer yüklüyse)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Veriyi JSON formatında dosyaya kaydeder.
    
    Args:
        data: Kaydedilecek veri sözlüğü
        filepath: Kayıt yolu
    """
    # Klasörün var olduğundan emin ol
    create_directory(os.path.dirname(filepath))
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    print(f"[BİLGİ] Sonuçlar kaydedildi: {filepath}")


def load_json(filepath: str) -> Dict[str, Any]:
    """
    JSON dosyasından veri yükler.
    
    Args:
        filepath: JSON dosyasının yolu
        
    Returns:
        Yüklenen veri sözlüğü
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_metrics_table(metrics: Dict[str, Any], title: str = "") -> str:
    """
    Metrikleri tablo formatında düzenler.
    
    Args:
        metrics: Gösterilecek metrikler
        title: Tablo başlığı
        
    Returns:
        Formatlanmış tablo metni
    """
    try:
        from tabulate import tabulate
        
        if isinstance(metrics, dict):
            table_data = [[key, f"{value:.4f}" if isinstance(value, float) else value] 
                         for key, value in metrics.items()]
            return tabulate(table_data, headers=['Metrik', 'Değer'], tablefmt='grid')
        else:
            return str(metrics)
    except ImportError:
        # tabulate yoksa basit format kullan
        lines = [f"{title}"] if title else []
        for key, value in metrics.items():
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.4f}")
            else:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)


def print_section(title: str) -> None:
    """
    Terminalde bölüm başlığı yazdırır.
    
    Args:
        title: Bölüm başlığı
    """
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


def print_info(message: str) -> None:
    """
    Bilgi mesajı yazdırır.
    
    Args:
        message: Mesaj metni
    """
    print(f"[BİLGİ] {message}")


def print_warning(message: str) -> None:
    """
    Uyarı mesajı yazdırır.
    
    Args:
        message: Mesaj metni
    """
    print(f"[UYARI] {message}")


def print_error(message: str) -> None:
    """
    Hata mesajı yazdırır.
    
    Args:
        message: Mesaj metni
    """
    print(f"[HATA] {message}")


def print_success(message: str) -> None:
    """
    Başarı mesajı yazdırır.
    
    Args:
        message: Mesaj metni
    """
    print(f"[BAŞARILI] {message}")


def get_unique_filename(directory: str, base_name: str, extension: str) -> str:
    """
    Belirtilen klasörde benzersiz dosya adı oluşturur.
    Aynı isimde dosya varsa, sonuna sayı ekler.
    
    Args:
        directory: Dosyanın oluşturulacağı klasör
        base_name: Temel dosya adı (uzantısız)
        extension: Dosya uzantısı (örn: '.jpg')
        
    Returns:
        Benzersiz dosya yolu
    """
    counter = 0
    while True:
        if counter == 0:
            filename = f"{base_name}{extension}"
        else:
            filename = f"{base_name}_{counter}{extension}"
        
        full_path = os.path.join(directory, filename)
        if not os.path.exists(full_path):
            return full_path
        
        counter += 1
        # Güvenlik limiti
        if counter > 100000:
            raise RuntimeError("Çok fazla deneme - benzersiz dosya adı oluşturulamıyor")


def count_files_in_directory(directory: str) -> int:
    """
    Belirtilen klasördeki toplam dosya sayısını döndürür.
    
    Args:
        directory: Sayım yapılacak klasör
        
    Returns:
        Dosya sayısı
    """
    if not os.path.exists(directory):
        return 0
    
    return len([f for f in os.listdir(directory) 
                if os.path.isfile(os.path.join(directory, f))])
