# -*- coding: utf-8 -*-
"""
Pascal VOC -> Classification Dönüştürücü

Bu modül, Pascal VOC formatındaki detection datasetini
classification formatına dönüştürür.
"""

import os
import cv2
import shutil
import xml.etree.ElementTree as ET
from typing import Dict, List

from utils import print_info, print_warning, print_success, create_directory
from dataset_splitter import DatasetSplitter


def _safe_int(text: str, default: int = 0) -> int:
    try:
        return int(float(text))
    except Exception:
        return default


def convert_voc_to_classification(
    dataset_path: str,
    output_base_dir: str,
    random_seed: int = 42
) -> str:
    """
    Pascal VOC datasetini classification train/val/test formatına dönüştürür.

    Args:
        dataset_path: VOC dataset kök yolu (images/, annotations/)
        output_base_dir: Çıktı ana dizini
        random_seed: Split için seed

    Returns:
        train/val/test yapısına sahip classification dataset yolu
    """
    images_dir = os.path.join(dataset_path, "images")
    annotations_dir = os.path.join(dataset_path, "annotations")
    
    flat_output_dir = os.path.join(output_base_dir, "voc_classification_flat")
    split_output_dir = os.path.join(output_base_dir, "voc_split_dataset")
    
    if os.path.exists(flat_output_dir):
        shutil.rmtree(flat_output_dir)
    if os.path.exists(split_output_dir):
        shutil.rmtree(split_output_dir)
    
    create_directory(flat_output_dir)
    
    print_info("Pascal VOC dataset classification formatına dönüştürülüyor...")
    
    class_counts: Dict[str, int] = {}
    xml_files = [f for f in os.listdir(annotations_dir) if f.lower().endswith(".xml")]
    
    for xml_name in xml_files:
        xml_path = os.path.join(annotations_dir, xml_name)
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except Exception:
            print_warning(f"XML okunamadı, atlanıyor: {xml_name}")
            continue
        
        filename_el = root.find("filename")
        if filename_el is None or not filename_el.text:
            continue
        
        image_name = filename_el.text.strip()
        image_path = os.path.join(images_dir, image_name)
        if not os.path.exists(image_path):
            image_stem = os.path.splitext(xml_name)[0]
            for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                candidate = os.path.join(images_dir, image_stem + ext)
                if os.path.exists(candidate):
                    image_path = candidate
                    break
        
        if not os.path.exists(image_path):
            print_warning(f"Karşılık gelen görsel yok, atlanıyor: {xml_name}")
            continue
        
        image = cv2.imread(image_path)
        if image is None:
            print_warning(f"Görsel okunamadı, atlanıyor: {image_path}")
            continue
        
        h, w = image.shape[:2]
        object_index = 0
        
        for obj in root.findall("object"):
            name_el = obj.find("name")
            box_el = obj.find("bndbox")
            if name_el is None or box_el is None or not name_el.text:
                continue
            
            class_name = name_el.text.strip()
            if not class_name:
                continue
            
            xmin = _safe_int(box_el.findtext("xmin", "0"), 0)
            ymin = _safe_int(box_el.findtext("ymin", "0"), 0)
            xmax = _safe_int(box_el.findtext("xmax", "0"), 0)
            ymax = _safe_int(box_el.findtext("ymax", "0"), 0)
            
            xmin = max(0, min(xmin, w - 1))
            xmax = max(0, min(xmax, w))
            ymin = max(0, min(ymin, h - 1))
            ymax = max(0, min(ymax, h))
            
            if xmax <= xmin or ymax <= ymin:
                continue
            
            crop = image[ymin:ymax, xmin:xmax]
            if crop.size == 0:
                continue
            
            class_dir = os.path.join(flat_output_dir, class_name)
            create_directory(class_dir)
            
            image_stem = os.path.splitext(os.path.basename(image_path))[0]
            output_name = f"{image_stem}_obj_{object_index:03d}.jpg"
            output_path = os.path.join(class_dir, output_name)
            cv2.imwrite(output_path, crop)
            
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            object_index += 1
    
    class_names = sorted(class_counts.keys())
    if not class_names:
        raise RuntimeError("VOC datasetten sınıflandırma örneği üretilemedi.")
    
    print_info(f"VOC dönüşümü tamamlandı. Sınıf sayısı: {len(class_names)}")
    
    splitter = DatasetSplitter(
        dataset_path=flat_output_dir,
        output_path=split_output_dir,
        random_seed=random_seed
    )
    splitter.split(class_names)
    
    print_success(f"VOC classification dataseti hazır: {split_output_dir}")
    return split_output_dir
