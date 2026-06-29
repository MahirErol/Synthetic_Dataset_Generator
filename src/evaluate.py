# -*- coding: utf-8 -*-
"""
Model Değerlendirme Modülü

Bu modül, eğitilmiş modelleri test seti üzerinde değerlendirir.
Accuracy, Precision, Recall, F1-Score ve Confusion Matrix hesaplar.
"""

import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import json

from train import ImageDataset, get_transforms, get_device
from utils import (print_section, print_info, print_success, save_json,
                   create_directory, format_metrics_table)
from config import (RESULTS_DIR, PLOTS_DIR, DEFAULT_BATCH_SIZE, METRICS)


class ModelEvaluator:
    """
    Model değerlendirmesi için ana sınıf.
    """
    
    def __init__(self, model: torch.nn.Module, dataset_path: str,
                 model_name: str, device: Optional[torch.device] = None):
        """
        ModelEvaluator sınıfını başlatır.
        
        Args:
            model: Değerlendirilecek PyTorch modeli
            dataset_path: Test dataset yolu
            model_name: Model adı (raporlama için)
            device: Kullanılacak cihaz
        """
        self.model = model
        self.dataset_path = dataset_path
        self.model_name = model_name
        self.device = device if device else get_device()
        
        # Modeli cihaza taşı ve eval moduna al
        self.model.to(self.device)
        self.model.eval()
        
        # Test dataset'ini yükle
        self.test_loader, self.class_names = self._load_test_dataset()
        
        # Tahminler ve gerçek etiketler
        self.all_predictions = []
        self.all_labels = []
    
    def _load_test_dataset(self) -> Tuple[DataLoader, List[str]]:
        """
        Test dataset'ini yükler.
        
        Returns:
            (test_loader, class_names) tuple'ı
        """
        test_dir = os.path.join(self.dataset_path, 'test')
        
        if not os.path.exists(test_dir):
            # Test klasörü yoksa val klasörünü kullan
            test_dir = os.path.join(self.dataset_path, 'val')
            print_info("Test klasörü bulunamadı, validation seti kullanılıyor.")
        
        # Dataset oluştur
        test_dataset = ImageDataset(test_dir, transform=get_transforms(is_training=False))
        
        # Sınıf isimlerini al
        class_names = [test_dataset.idx_to_class[i] 
                      for i in range(len(test_dataset.idx_to_class))]
        
        # DataLoader oluştur
        test_loader = DataLoader(
            test_dataset,
            batch_size=DEFAULT_BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )
        
        print_info(f"Test örnek sayısı: {len(test_dataset)}")
        
        return test_loader, class_names
    
    def evaluate(self) -> Dict:
        """
        Modeli test seti üzerinde değerlendirir.
        
        Returns:
            Değerlendirme metrikleri sözlüğü
        """
        print_section(f"MODEL DEĞERLENDİRMESİ: {self.model_name}")
        
        # Tahminleri topla
        self._collect_predictions()
        
        # Metrikleri hesapla
        metrics = self._calculate_metrics()
        
        # Sonuçları yazdır
        self._print_results(metrics)
        
        return metrics
    
    def _collect_predictions(self) -> None:
        """
        Test seti üzerinde tahminler toplar.
        """
        self.all_predictions = []
        self.all_labels = []
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Tahmin yap
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                # CPU'ya taşı ve listeye ekle
                self.all_predictions.extend(predicted.cpu().numpy())
                self.all_labels.extend(labels.cpu().numpy())
        
        self.all_predictions = np.array(self.all_predictions)
        self.all_labels = np.array(self.all_labels)
    
    def _calculate_metrics(self) -> Dict:
        """
        Değerlendirme metriklerini hesaplar.
        
        Returns:
            Metrikler sözlüğü
        """
        metrics = {}
        
        # Temel metrikler
        metrics['accuracy'] = accuracy_score(self.all_labels, self.all_predictions)
        metrics['precision'] = precision_score(self.all_labels, self.all_predictions, 
                                               average='weighted', zero_division=0)
        metrics['recall'] = recall_score(self.all_labels, self.all_predictions,
                                         average='weighted', zero_division=0)
        metrics['f1_score'] = f1_score(self.all_labels, self.all_predictions,
                                       average='weighted', zero_division=0)
        
        # Confusion matrix
        label_ids = list(range(len(self.class_names)))
        cm = confusion_matrix(self.all_labels, self.all_predictions, labels=label_ids)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Sınıf başına metrikler
        class_report = classification_report(
            self.all_labels, self.all_predictions,
            labels=label_ids,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        metrics['per_class_metrics'] = class_report
        
        return metrics
    
    def _print_results(self, metrics: Dict) -> None:
        """
        Değerlendirme sonuçlarını terminalde yazdırır.
        """
        print("\n" + "-" * 50)
        print("  DEĞERLENDİRME SONUÇLARI")
        print("-" * 50)
        
        # Ana metrikler
        main_metrics = {
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score']
        }
        
        print(format_metrics_table(main_metrics, "Ana Metrikler"))
        print()
        
        print_success(f"Değerlendirme tamamlandı - Accuracy: {metrics['accuracy']:.4f}")
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None) -> str:
        """
        Confusion matrix görselleştirir ve kaydeder.
        
        Args:
            save_path: Kayıt yolu (None ise otomatik oluştur)
            
        Returns:
            Kaydedilen dosya yolu
        """
        if save_path is None:
            save_path = os.path.join(PLOTS_DIR, f"{self.model_name}_confusion_matrix.png")
        
        create_directory(os.path.dirname(save_path))
        
        # Confusion matrix'i numpy array'e çevir
        cm = np.array(self._calculate_metrics()['confusion_matrix'])
        
        # Figure oluştur
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(f'Confusion Matrix - {self.model_name}')
        plt.xlabel('Tahmin Edilen')
        plt.ylabel('Gerçek')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print_info(f"Confusion matrix kaydedildi: {save_path}")
        return save_path


def plot_training_history(history: Dict, model_name: str, save_dir: str = PLOTS_DIR) -> Tuple[str, str]:
    """
    Eğitim geçmişini görselleştirir.
    
    Args:
        history: Eğitim geçmişi sözlüğü
        model_name: Model adı
        save_dir: Grafiklerin kaydedileceği klasör
        
    Returns:
        (accuracy_plot_path, loss_plot_path) tuple'ı
    """
    create_directory(save_dir)
    
    # Accuracy grafiği
    acc_path = os.path.join(save_dir, f"{model_name}_accuracy.png")
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    plt.plot(history['val_acc'], label='Validation Accuracy', linewidth=2)
    plt.title(f'Accuracy - {model_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(acc_path, dpi=150)
    plt.close()
    
    # Loss grafiği
    loss_path = os.path.join(save_dir, f"{model_name}_loss.png")
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title(f'Loss - {model_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(loss_path, dpi=150)
    plt.close()
    
    print_info(f"Eğitim grafikleri kaydedildi: {save_dir}")
    return acc_path, loss_path


def compare_models(results_original: Dict, results_augmented: Dict,
                   save_path: str = None) -> str:
    """
    İki modelin sonuçlarını karşılaştırır ve görselleştirir.
    
    Args:
        results_original: Orijinal model sonuçları
        results_augmented: Artırılmış model sonuçları
        save_path: Karşılaştırma grafiği kayıt yolu
        
    Returns:
        Kaydedilen dosya yolu
    """
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, 'model_comparison.png')
    
    create_directory(os.path.dirname(save_path))
    
    # Karşılaştırılacak metrikler
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    original_values = [results_original[m] for m in metrics]
    augmented_values = [results_augmented[m] for m in metrics]
    
    # Bar plot oluştur
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, original_values, width, label='Orijinal Dataset', 
                   color='skyblue', edgecolor='navy', linewidth=1.5)
    bars2 = ax.bar(x + width/2, augmented_values, width, label='Artırılmış Dataset',
                   color='lightcoral', edgecolor='darkred', linewidth=1.5)
    
    # Değerleri barların üzerine yaz
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Skor', fontsize=12)
    ax.set_title('Orijinal vs Artırılmış Dataset Model Karşılaştırması', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', '-').title() for m in metrics], fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print_info(f"Model karşılaştırma grafiği kaydedildi: {save_path}")
    return save_path


def evaluate_model(model: torch.nn.Module, dataset_path: str, model_name: str,
                   device: Optional[torch.device] = None) -> Dict:
    """
    Model değerlendirmesini çalıştıran yardımcı fonksiyon.
    
    Args:
        model: Değerlendirilecek model
        dataset_path: Dataset yolu
        model_name: Model adı
        device: Kullanılacak cihaz
        
    Returns:
        Değerlendirme metrikleri
    """
    evaluator = ModelEvaluator(model, dataset_path, model_name, device)
    metrics = evaluator.evaluate()
    evaluator.plot_confusion_matrix()
    
    return metrics


def save_results(original_metrics: Dict, augmented_metrics: Dict,
                 original_history: Dict, augmented_history: Dict,
                 output_path: str = None) -> str:
    """
    Tüm sonuçları JSON dosyasına kaydeder.
    
    Args:
        original_metrics: Orijinal model metrikleri
        augmented_metrics: Artırılmış model metrikleri
        original_history: Orijinal model eğitim geçmişi
        augmented_history: Artırılmış model eğitim geçmişi
        output_path: Kayıt yolu
        
    Returns:
        Kaydedilen dosya yolu
    """
    if output_path is None:
        output_path = os.path.join(RESULTS_DIR, 'results.json')
    
    # Sonuçları derle
    results = {
        'original_dataset': {
            'metrics': {
                'accuracy': original_metrics['accuracy'],
                'precision': original_metrics['precision'],
                'recall': original_metrics['recall'],
                'f1_score': original_metrics['f1_score'],
                'confusion_matrix': original_metrics['confusion_matrix']
            },
            'training_history': original_history
        },
        'augmented_dataset': {
            'metrics': {
                'accuracy': augmented_metrics['accuracy'],
                'precision': augmented_metrics['precision'],
                'recall': augmented_metrics['recall'],
                'f1_score': augmented_metrics['f1_score'],
                'confusion_matrix': augmented_metrics['confusion_matrix']
            },
            'training_history': augmented_history
        },
        'comparison': {
            'accuracy_improvement': augmented_metrics['accuracy'] - original_metrics['accuracy'],
            'precision_improvement': augmented_metrics['precision'] - original_metrics['precision'],
            'recall_improvement': augmented_metrics['recall'] - original_metrics['recall'],
            'f1_improvement': augmented_metrics['f1_score'] - original_metrics['f1_score']
        }
    }
    
    save_json(results, output_path)
    return output_path
