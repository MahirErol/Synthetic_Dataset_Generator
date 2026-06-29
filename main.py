#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║   "Datasetten Bağımsız Sentetik Veri Artırımı ile                        ║
║    Derin Öğrenme Performansının Artırılması"                             ║
║                                                                           ║
║   Ana Çalıştırma Dosyası (main.py)                                        ║
║                                                                           ║
║   Bu proje, farklı görüntü sınıflandırma datasetleri için otomatik        ║
║   sentetik veri artırımı uygulayarak derin öğrenme modeli performansını   ║
║   artırmayı amaçlamaktadır.                                               ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝

Kullanım:
    python main.py --dataset_path "C:/Users/kullanici/dataset" --target_count 700 --epochs 10 --batch_size 32

Parametreler:
    --dataset_path: Dataset klasörünün yolu (gerekli)
    --target_count: Her sınıf için hedef görsel sayısı (varsayılan: 500)
    --epochs: Eğitim epoch sayısı (varsayılan: 10)
    --batch_size: Batch boyutu (varsayılan: 32)
    --learning_rate: Öğrenme oranı (varsayılan: 0.001)
    --random_seed: Rastgelelik seed'i (varsayılan: 42)
"""

import os
import sys
import argparse
import torch

# src klasörünü Python path'ine ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Proje modülleri
from config import (
    DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE, 
    RANDOM_SEED, AUGMENTED_DATASET_DIR, OUTPUT_BASE_DIR, RESULTS_DIR
)
from utils import (
    print_section, print_info, print_success, print_error, print_warning,
    validate_dataset_path, ensure_output_directories, set_random_seeds
)
from dataset_analyzer import DatasetAnalyzer
from dataset_splitter import prepare_dataset
from augmenter import augment_dataset
from voc_converter import convert_voc_to_classification
from train import train_model, ModelTrainer
from evaluate import (
    evaluate_model, plot_training_history, compare_models, save_results
)


def parse_arguments():
    """
    Komut satırı argümanlarını ayrıştırır.
    
    Returns:
        argparse.Namespace: Ayrıştırılmış argümanlar
    """
    parser = argparse.ArgumentParser(
        description='Sentetik Veri Artırımı ile Derin Öğrenme Performans Artırımı',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnek Kullanımlar:
  # Temel kullanım:
  python main.py --dataset_path "./my_dataset" --target_count 700
  
  # Tüm parametreler:
  python main.py --dataset_path "./my_dataset" --target_count 700 --epochs 20 --batch_size 16
  
  # Farklı dataset formatı:
  python main.py --dataset_path "C:/Users/x/Desktop/dataset" --target_count 500
        """
    )
    
    # Gerekli parametreler
    parser.add_argument(
        '--dataset_path',
        type=str,
        required=True,
        help='Dataset klasörünün tam yolu (gerekli)'
    )
    
    # Opsiyonel parametreler
    parser.add_argument(
        '--target_count',
        type=int,
        default=500,
        help='Her sınıf için hedef görsel sayısı (varsayılan: 500)'
    )
    
    parser.add_argument(
        '--augmentation_multiplier',
        type=float,
        default=2.0,
        help='Sınıf bazında train görsel sayısını bu çarpanla artırır (varsayılan: 2.0)'
    )
    
    parser.add_argument(
        '--augmentation_mode',
        type=str,
        default='generalization',
        choices=['generalization', 'balanced'],
        help='Offline artırma modu: generalization veya balanced'
    )
    
    parser.add_argument(
        '--online_aug_mode',
        type=str,
        default='light',
        choices=['none', 'light', 'strong'],
        help='Augmented model eğitiminde online augmentation seviyesi'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=DEFAULT_EPOCHS,
        help=f'Eğitim epoch sayısı (varsayılan: {DEFAULT_EPOCHS})'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f'Batch boyutu (varsayılan: {DEFAULT_BATCH_SIZE})'
    )
    
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f'Öğrenme oranı (varsayılan: {DEFAULT_LEARNING_RATE})'
    )
    
    parser.add_argument(
        '--random_seed',
        type=int,
        default=RANDOM_SEED,
        help=f'Rastgelelik seed değeri (varsayılan: {RANDOM_SEED})'
    )
    
    parser.add_argument(
        '--skip_augmentation',
        action='store_true',
        help='Veri artırımı adımını atla (sadece değerlendirme)'
    )
    
    parser.add_argument(
        '--skip_original_training',
        action='store_true',
        help='Orijinal dataset ile eğitimi atla'
    )
    
    return parser.parse_args()


def main():
    """
    Ana program akışı.
    """
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 1: Başlangıç ve Yapılandırma
    # ═══════════════════════════════════════════════════════════════════════
    print_section("PROJE BAŞLATILIYOR")
    print("Datasetten Bağımsız Sentetik Veri Artırımı")
    print("ile Derin Öğrenme Performansının Artırılması")
    print()
    
    # Argümanları ayrıştır
    args = parse_arguments()
    
    # Çıktı klasörlerini oluştur
    ensure_output_directories()
    
    # Rastgelelik seed'ini ayarla
    set_random_seeds(args.random_seed)
    
    # Cihazı belirle
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Parametreleri yazdır
    print("Yapılandırma:")
    print(f"  Dataset Yolu: {args.dataset_path}")
    print(f"  Artırma Çarpanı: {args.augmentation_multiplier}x")
    print(f"  Artırma Modu: {args.augmentation_mode}")
    print(f"  Online Aug Modu: {args.online_aug_mode}")
    print(f"  Sabit Hedef Sayı: {args.target_count} (çarpan kullanılmazsa)")
    print(f"  Epoch: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.learning_rate}")
    print(f"  Cihaz: {device}")
    print()
    
    # Dataset yolunu doğrula
    if not validate_dataset_path(args.dataset_path):
        print_error("Dataset yolu geçersiz! Program sonlandırılıyor.")
        sys.exit(1)
    
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 2: Dataset Analizi
    # ═══════════════════════════════════════════════════════════════════════
    print_section("AŞAMA 1: DATASET ANALİZİ")
    
    analyzer = DatasetAnalyzer(args.dataset_path)
    analysis_results = analyzer.analyze()
    analyzer.print_summary()
    
    class_names = analysis_results['classes']
    
    if len(class_names) == 0:
        print_error("Hiç sınıf tespit edilemedi! Program sonlandırılıyor.")
        sys.exit(1)
    
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 3: Dataset Bölme (gerekirse)
    # ═══════════════════════════════════════════════════════════════════════
    print_section("AŞAMA 2: DATASET HAZIRLAMA")
    
    if analysis_results['structure'] == 'voc':
        print_info("Pascal VOC formatı tespit edildi. Classification formatına dönüştürülüyor...")
        prepared_dataset_path = convert_voc_to_classification(
            dataset_path=args.dataset_path,
            output_base_dir=OUTPUT_BASE_DIR,
            random_seed=args.random_seed
        )
    else:
        prepared_dataset_path = prepare_dataset(
            dataset_path=args.dataset_path,
            output_base_dir=OUTPUT_BASE_DIR,
            analyzer=analyzer,
            random_seed=args.random_seed
        )
    
    print_info(f"Çalışma dataseti: {prepared_dataset_path}")
    
    # Hazırlanmış datasetten train sınıf isimleri/sayılarını yeniden hesapla
    train_dir = os.path.join(prepared_dataset_path, 'train')
    class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    train_counts = {}
    for class_name in class_names:
        class_dir = os.path.join(train_dir, class_name)
        train_counts[class_name] = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))])
    
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 4: Sentetik Veri Artırımı
    # ═══════════════════════════════════════════════════════════════════════
    if not args.skip_augmentation:
        print_section("AŞAMA 3: SENTETİK VERİ ARTIRIMI")
        
        # Artırma işlemi yapılacak mı kontrol et
        if args.augmentation_multiplier is not None and args.augmentation_multiplier > 1.0:
            needs_augmentation = any(count > 0 for count in train_counts.values())
        else:
            needs_augmentation = any(count < args.target_count for count in train_counts.values())
        
        if needs_augmentation:
            augmented_dataset_path = augment_dataset(
                dataset_path=prepared_dataset_path,
                output_path=AUGMENTED_DATASET_DIR,
                class_names=class_names,
                train_counts=train_counts,
                target_count=args.target_count,
                multiplier=args.augmentation_multiplier,
                mode=args.augmentation_mode,
                random_seed=args.random_seed
            )
            print_success(f"Artırılmış dataset oluşturuldu: {augmented_dataset_path}")
            
            # Doğrulama: Artırılmış dataset yapısını kontrol et
            print_info("Artırılmış dataset yapısı kontrol ediliyor...")
            for split in ['train', 'val', 'test']:
                split_dir = os.path.join(augmented_dataset_path, split)
                if os.path.exists(split_dir):
                    for class_name in class_names:
                        class_dir = os.path.join(split_dir, class_name)
                        if os.path.exists(class_dir):
                            count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))])
                            print_info(f"  {split}/{class_name}: {count} görsel")
        else:
            print_info("Tüm sınıflar hedef sayıya ulaşmış, augmentation gerekli değil.")
            # Orijinal dataseti kopyala
            import shutil
            if os.path.exists(AUGMENTED_DATASET_DIR):
                shutil.rmtree(AUGMENTED_DATASET_DIR)
            shutil.copytree(prepared_dataset_path, AUGMENTED_DATASET_DIR)
            augmented_dataset_path = AUGMENTED_DATASET_DIR
    else:
        print_warning("Veri artırımı atlandı (--skip_augmentation)")
        augmented_dataset_path = prepared_dataset_path
    
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 5: Model 1 - Orijinal Dataset ile Eğitim
    # ═══════════════════════════════════════════════════════════════════════
    original_metrics = None
    original_history = None
    original_model = None
    
    if not args.skip_original_training:
        print_section("AŞAMA 4: MODEL 1 EĞİTİMİ (ORİJİNAL DATASET)")
        
        print_info("Orijinal dataset üzerinde model eğitiliyor...")
        original_model, original_history = train_model(
            dataset_path=prepared_dataset_path,
            model_name='model_original',
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            train_augmentation_mode='none',
            device=device
        )
        
        # Eğitim grafiklerini kaydet
        plot_training_history(original_history, 'model_original')
        
        # Modeli değerlendir
        original_metrics = evaluate_model(
            model=original_model,
            dataset_path=prepared_dataset_path,
            model_name='model_original',
            device=device
        )
    else:
        print_warning("Orijinal model eğitimi atlandı (--skip_original_training)")
    
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 6: Model 2 - Artırılmış Dataset ile Eğitim
    # ═══════════════════════════════════════════════════════════════════════
    print_section("AŞAMA 5: MODEL 2 EĞİTİMİ (ARTIRILMIŞ DATASET)")
    
    print_info(f"Artırılmış dataset üzerinde model eğitiliyor (online aug: {args.online_aug_mode})...")
    augmented_model, augmented_history = train_model(
        dataset_path=augmented_dataset_path,
        model_name='model_augmented',
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        train_augmentation_mode=args.online_aug_mode,
        device=device
    )
    
    # Eğitim grafiklerini kaydet
    plot_training_history(augmented_history, 'model_augmented')
    
    # Modeli değerlendir
    augmented_metrics = evaluate_model(
        model=augmented_model,
        dataset_path=augmented_dataset_path,
        model_name='model_augmented',
        device=device
    )
    
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 7: Sonuçların Karşılaştırılması
    # ═══════════════════════════════════════════════════════════════════════
    print_section("AŞAMA 6: SONUÇ KARŞILAŞTIRMASI")
    
    if original_metrics is not None:
        # Karşılaştırma grafiği
        compare_models(original_metrics, augmented_metrics)
        
        # Sonuçları tablo olarak yazdır
        print("\n" + "=" * 70)
        print("  MODEL KARŞILAŞTIRMA SONUÇLARI")
        print("=" * 70)
        print()
        print(f"{'Metrik':<20} {'Orijinal':>15} {'Artırılmış':>15} {'İyileşme':>15}")
        print("-" * 70)
        
        metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score']
        for metric in metrics_to_compare:
            orig_val = original_metrics[metric]
            aug_val = augmented_metrics[metric]
            improvement = aug_val - orig_val
            improvement_pct = (improvement / orig_val) * 100 if orig_val > 0 else 0
            
            print(f"{metric.replace('_', ' ').title():<20} "
                  f"{orig_val:>15.4f} {aug_val:>15.4f} "
                  f"{improvement:>+14.4f} ({improvement_pct:+.1f}%)")
        
        print("-" * 70)
        print()
        
        # Sonuçları JSON'a kaydet
        results_path = save_results(
            original_metrics=original_metrics,
            augmented_metrics=augmented_metrics,
            original_history=original_history,
            augmented_history=augmented_history,
            output_path=os.path.join(RESULTS_DIR, 'results.json')
        )
        
        print_success(f"Tüm sonuçlar kaydedildi: {results_path}")
    else:
        # Sadece artırılmış model sonuçlarını göster
        print("\nArtırılmış Model Sonuçları:")
        print(f"  Accuracy:  {augmented_metrics['accuracy']:.4f}")
        print(f"  Precision: {augmented_metrics['precision']:.4f}")
        print(f"  Recall:    {augmented_metrics['recall']:.4f}")
        print(f"  F1-Score:  {augmented_metrics['f1_score']:.4f}")
        
        # Sonuçları kaydet
        results = {
            'augmented_dataset': {
                'metrics': {
                    'accuracy': augmented_metrics['accuracy'],
                    'precision': augmented_metrics['precision'],
                    'recall': augmented_metrics['recall'],
                    'f1_score': augmented_metrics['f1_score'],
                    'confusion_matrix': augmented_metrics['confusion_matrix']
                },
                'training_history': augmented_history
            }
        }
        
        from utils import save_json
        results_path = os.path.join(RESULTS_DIR, 'results.json')
        save_json(results, results_path)
    
    # ═══════════════════════════════════════════════════════════════════════
    # ADIM 8: Tamamlama
    # ═══════════════════════════════════════════════════════════════════════
    print_section("PROJE TAMAMLANDI")
    
    print("Çıktı Dosyaları:")
    print(f"  - Artırılmış Dataset: {AUGMENTED_DATASET_DIR}/")
    print(f"  - Eğitim Grafikleri:  {RESULTS_DIR}/plots/")
    print(f"  - Sonuçlar (JSON):    {results_path}")
    print(f"  - Model Dosyaları:    *.pth")
    print()
    print_success("Tüm işlemler başarıyla tamamlandı!")
    print()


if __name__ == '__main__':
    main()
