import fitz  # PyMuPDF
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pdfplumber
import logging
from pathlib import Path
import json
from datetime import datetime
from PIL import Image  # Add this import for Image processing
import sys
import re
import difflib
import string
from fastapi import APIRouter, FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
import tempfile
from collections import Counter
import pandas as pd
from typing import List, Dict
import os

sys.path.append('/home/kraftors/Desktop/Mohak/oxane-extractor-synopsis/layout-parser/PaddleOCR')  # Adjust to your actual repo path

from ppstructure.predict_system import StructureSystem as PPStructure
from paddleocr import PaddleOCR

# ----------- FINE-TUNED DETECTRON2 INTEGRATION ----------- #

class HeaderDetector:
    """Specialized header detection using fine-tuned model."""
    
    def __init__(self, 
                 model_path="/home/kraftors/Desktop/Mohak/oxane-extractor-synopsis/final_header_model/model_final.pth",
                 config_path: str = "/home/kraftors/Desktop/Mohak/oxane-extractor-synopsis/final_header_model/config.yaml",
                 device: str = "cuda",
                 confidence_threshold: float = 0.8):
        """Initialize the header detector."""
        self.model_path = model_path
        self.config_path = config_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.class_names = ["header"]  # Specialized for header detection
        self.predictor = None
        self._load_model()
    
    def _load_model(self):
        """Load the fine-tuned header detection model."""
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from detectron2 import model_zoo
            import os
            
            cfg = get_cfg()
            
            # Check if custom config file exists
            if os.path.exists(self.config_path):
                print(f"Loading custom header config from: {self.config_path}")
                cfg.merge_from_file(self.config_path)
            else:
                print("Using default COCO config for header detection")
                cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
            
            cfg.MODEL.WEIGHTS = self.model_path
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.confidence_threshold
            cfg.MODEL.DEVICE = self.device
            cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(self.class_names)
            
            self.predictor = DefaultPredictor(cfg)
            print(f"Header detection model loaded: {self.model_path}")
            
        except Exception as e:
            print(f"Failed to load header model: {e}")
            raise
    
    def detect_headers(self, image: np.ndarray) -> List[Dict]:
        """Detect headers in the image."""
        try:
            outputs = self.predictor(image)
            instances = outputs["instances"].to("cpu")
            boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.numpy()
            classes = instances.pred_classes.numpy()
            
            headers = []
            
            for box, score, class_id in zip(boxes, scores, classes):
                if score >= self.confidence_threshold:
                    x1, y1, x2, y2 = box
                    
                    header = {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "confidence": float(score),
                        "class_id": int(class_id),
                        "class_name": "header"
                    }
                    headers.append(header)
            
            print(f"Header detector found {len(headers)} headers")
            return headers
            
        except Exception as e:
            print(f"Header detection error: {e}")
            return []

class ColumnDetector:
    """Specialized column detection using fine-tuned model."""
    
    def __init__(self, 
                 model_path: str = "/home/kraftors/Desktop/Mohak/oxane-extractor-synopsis/final_column_model/model_final.pth",
                 config_path: str = "/home/kraftors/Desktop/Mohak/oxane-extractor-synopsis/final_column_model/config.yaml",
                 device: str = "cuda",
                 confidence_threshold: float = 0.8):
        """Initialize the column detector."""
        self.model_path = model_path
        self.config_path = config_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.class_names = ["column"]  # Specialized for column detection
        self.predictor = None
        self._load_model()
    
    def _load_model(self):
        """Load the fine-tuned column detection model."""
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from detectron2 import model_zoo
            import os
            
            cfg = get_cfg()
            
            # Check if custom config file exists
            if os.path.exists(self.config_path):
                print(f"Loading custom column config from: {self.config_path}")
                cfg.merge_from_file(self.config_path)
            else:
                print("Using default COCO config for column detection")
                cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
            
            cfg.MODEL.WEIGHTS = self.model_path
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.confidence_threshold
            cfg.MODEL.DEVICE = self.device
            cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(self.class_names)
            
            self.predictor = DefaultPredictor(cfg)
            print(f"Column detection model loaded: {self.model_path}")
            
        except Exception as e:
            print(f"Failed to load column model: {e}")
            raise
    
    def detect_columns(self, image: np.ndarray) -> List[Dict]:
        """Detect columns in the image."""
        try:
            outputs = self.predictor(image)
            instances = outputs["instances"].to("cpu")
            boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.numpy()
            classes = instances.pred_classes.numpy()
            
            columns = []
            
            for box, score, class_id in zip(boxes, scores, classes):
                if score >= self.confidence_threshold:
                    x1, y1, x2, y2 = box
                    
                    column = {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "confidence": float(score),
                        "class_id": int(class_id),
                        "class_name": "column"
                    }
                    columns.append(column)
            
           #Sort columns by X-coordinate (left to right)
            columns.sort(key=lambda col: col["bbox"][0])  # Sort by x1 coordinate
            
            print(f"Column detector found {len(columns)} columns")
            print(f"Column order (left to right):")
            for i, col in enumerate(columns):
                x1, y1, x2, y2 = col["bbox"]
                print(f"  Column {i+1}: x1={x1}, x2={x2}, confidence={col['confidence']:.3f}")
            
            return columns
            
        except Exception as e:
            print(f"Column detection error: {e}")
            return []

class TableDetector:
    """Specialized table detection using fine-tuned model."""
    
    def __init__(self, 
                 model_path: str = "/home/kraftors/Desktop/Mohak/oxane-extractor-synopsis/final_Table_model/model_final.pth",
                 config_path: str = "/home/kraftors/Desktop/Mohak/oxane-extractor-synopsis/final_Table_model/config.yaml",
                 device: str = "cuda",
                 confidence_threshold: float = 0.5):
        """Initialize the table detector."""
        self.model_path = model_path
        self.config_path = config_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.class_names = ["table"]  # Specialized for table detection
        self.predictor = None
        self._load_model()
    
    def _load_model(self):
        """Load the fine-tuned table detection model."""
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from detectron2 import model_zoo
            import os
            
            cfg = get_cfg()
            
            # Check if custom config file exists
            if os.path.exists(self.config_path):
                print(f"Loading custom table config from: {self.config_path}")
                cfg.merge_from_file(self.config_path)
            else:
                print("Using default COCO config for table detection")
                cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
            
            cfg.MODEL.WEIGHTS = self.model_path
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.confidence_threshold
            cfg.MODEL.DEVICE = self.device
            cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(self.class_names)
            
            self.predictor = DefaultPredictor(cfg)
            print(f"Table detection model loaded: {self.model_path}")
            
        except Exception as e:
            print(f"Failed to load table model: {e}")
            raise
    
    def detect_tables(self, image: np.ndarray) -> List[Dict]:
        """Detect tables in the image."""
        try:
            outputs = self.predictor(image)
            instances = outputs["instances"].to("cpu")
            boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.numpy()
            classes = instances.pred_classes.numpy()
            
            tables = []
            
            for box, score, class_id in zip(boxes, scores, classes):
                if score >= self.confidence_threshold:
                    x1, y1, x2, y2 = box
                    
                    table = {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "confidence": float(score),
                        "class_id": int(class_id),
                        "class_name": "table"
                    }
                    tables.append(table)
            
            # Sort tables by Y-coordinate (top to bottom) and then by X-coordinate (left to right)
            tables.sort(key=lambda tab: (tab["bbox"][1], tab["bbox"][0]))
            
            print(f"Table detector found {len(tables)} tables")
            print(f"Table order (top to bottom, left to right):")
            for i, tab in enumerate(tables):
                x1, y1, x2, y2 = tab["bbox"]
                print(f"  Table {i+1}: x1={x1}, y1={y1}, x2={x2}, y2={y2}, confidence={tab['confidence']:.3f}")
            
            return tables
            
        except Exception as e:
            print(f"Table detection error: {e}")
            return []

# Global detectors
header_detector = None
column_detector = None
table_detector = None

def initialize_header_detector():
    """Initialize the specialized header detector."""
    global header_detector
    try:
        header_detector = HeaderDetector()
        return header_detector
    except Exception as e:
        print(f"Failed to initialize header detector: {e}")
        return None

def initialize_column_detector():
    """Initialize the specialized column detector."""
    global column_detector
    try:
        column_detector = ColumnDetector()
        return column_detector
    except Exception as e:
        print(f"Failed to initialize column detector: {e}")
        return None

def initialize_table_detector():
    """Initialize the specialized table detector."""
    global table_detector
    try:
        table_detector = TableDetector()
        return table_detector
    except Exception as e:
        print(f"Failed to initialize table detector: {e}")
        return None

def initialize_all_detectors():
    """Initialize all detectors."""
    print("🔧 Initializing all detectors...")
    
    # Initialize header detector
    header_det = initialize_header_detector()
    if header_det:
        print("✅ Header detector initialized")
    else:
        print("❌ Header detector failed to initialize")
    
    # Initialize column detector
    column_det = initialize_column_detector()
    if column_det:
        print("✅ Column detector initialized")
    else:
        print("❌ Column detector failed to initialize")
    
    # Initialize table detector
    table_det = initialize_table_detector()
    if table_det:
        print("✅ Table detector initialized")
    else:
        print("❌ Table detector failed to initialize")
    print(f"🔍 Final return values: table_det={table_det}, header_det={header_det}, column_det={column_det}")
    return table_det, header_det, column_det  # Return table_det, header_det, column_det




# ----------- STEP 1: PDF Ingestion ----------- #
def is_page_blank(page):
    """Check if a page is blank using PyMuPDF."""
    text = page.get_text().strip()
    return len(text) == 0

def verify_metadata(metadata):
    """Verify if the metadata looks correct."""
    print("\nVerification Results:")
    print("-" * 50)

    # Check page count
    print(f"1. Total Pages: {metadata['page_count']}")

    # Check dimensions
    standard_sizes = {
        "A4": (595.276, 841.89),
        "US Letter": (612.0, 792.0),
        "US Legal": (612.0, 1008.0)
    }

    # Get dimensions of first page
    first_page = metadata['pages'][0]
    width, height = first_page['width'], first_page['height']

    print(f"2. Page Dimensions: {width} x {height}")
    print("   Standard sizes:")
    for size_name, (std_width, std_height) in standard_sizes.items():
        if abs(width - std_width) < 1 and abs(height - std_height) < 1:
            print(f"   ✓ Matches {size_name} size")

    # Check blank pages
    blank_pages = [p['page_number'] for p in metadata['pages'] if p['is_blank']]
    if blank_pages:
        print(f"3. Blank Pages Found: {blank_pages}")
    else:
        print("3. No Blank Pages Found")

    # Check rotations
    rotated_pages = [p['page_number'] for p in metadata['pages'] if p['rotation'] != 0]
    if rotated_pages:
        print(f"4. Rotated Pages Found: {rotated_pages}")
        for page in rotated_pages:
            rotation = next(p['rotation'] for p in metadata['pages'] if p['page_number'] == page)
            print(f"   - Page {page}: {rotation} degrees")
    else:
        print("4. No Rotated Pages Found")

    print("-" * 50)

def extract_metadata(pdf_path, page_number=None):
    """Extract metadata using PyMuPDF."""
    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)

        if page_number is not None:
            if page_number < 1 or page_number > total_pages:
                print(f"Invalid page number. PDF has {total_pages} pages.")
                return None
            page_range = [page_number - 1]  # Convert to 0-based index
        else:
            page_range = range(total_pages)

        metadata = {
            "page_count": total_pages,
            "pages": []
        }

        for page_num in page_range:
            page = doc[page_num]
            page_info = {
                "page_number": page_num + 1,
                "width": round(page.rect.width, 3),
                "height": round(page.rect.height, 3),
                "rotation": page.rotation,
                "is_blank": is_page_blank(page)
            }
            metadata["pages"].append(page_info)

        doc.close()
        return metadata
    except Exception as e:
        print(f"Error processing PDF: {str(e)}")
        return None

# ----------- STEP 2: Layout Detection (Fine-tuned Models Only) ----------- #
# Note: This pipeline now uses ONLY fine-tuned Detectron2 models for table, header, and column detection
# LayoutParser has been completely replaced with specialized models for better accuracy
def convert_pdf_to_image(pdf_path, page_number, dpi=200):
    """Convert PDF page to image."""
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_number)
    pix = page.get_pixmap(dpi=dpi)  # Use high DPI for better detection
    image = cv2.cvtColor(np.array(Image.frombytes("RGB", [pix.width, pix.height], pix.samples)), 
                        cv2.COLOR_RGB2BGR)
    doc.close()
    # cv2.imwrite("debug_pdf_image.png", image)
    # print("Saved debug_pdf_image.png")
    return image

def detect_layout(image, header_confidence_threshold=0.7, column_confidence_threshold=0.7, 
                 table_confidence_threshold=0.5, show_confidence_scores=False):
    """
    Detect layout blocks using fine-tuned table detector, header detector, and column detector.
    
    Args:
        image: Input image
        header_confidence_threshold: Minimum confidence for header detection (default: 0.7)
        column_confidence_threshold: Minimum confidence for column detection (default: 0.7)
        table_confidence_threshold: Minimum confidence for table detection (default: 0.5)
        show_confidence_scores: Whether to show confidence scores on visualization (default: False)
    """
    # Convert image to RGB for processing
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Step 1: Initialize all detectors
    print("🔧 Initializing fine-tuned detectors...")
    table_detector = None
    header_detector = None
    column_detector = None
    
    try:
        # Initialize table detector
        table_detector = initialize_table_detector()
        if table_detector:
            print("✅ Table detector initialized successfully")
        else:
            print("⚠️ Table detector initialization failed")
        
        # Initialize header detector
        header_detector = initialize_header_detector()
        if header_detector:
            print("✅ Header detector initialized successfully")
        else:
            print("⚠️ Header detector initialization failed")
        
        # Initialize column detector
        column_detector = initialize_column_detector()
        if column_detector:
            print("✅ Column detector initialized successfully")
        else:
            print("⚠️ Column detector initialization failed")
            
    except Exception as e:
        print(f"⚠️ Detector initialization error: {e}")
    
    # Step 2: Detect tables using fine-tuned model instead of LayoutParser
    fine_tuned_tables = []
    if table_detector:
        print("🔍 Detecting tables with fine-tuned model...")
        fine_tuned_tables = table_detector.detect_tables(image)
        print(f"📋 Fine-tuned table detector found {len(fine_tuned_tables)} tables")
    else:
        print("⚠️ Table detector not available, no tables will be detected")
    
    # Step 3: Detect headers and columns
    header_detections = []
    column_detections = []
    
    if header_detector:
        print("🔍 Detecting headers with fine-tuned model...")
        header_detections = header_detector.detect_headers(image)
        print(f"📋 Header detector found {len(header_detections)} headers")
    else:
        print("⚠️ Header detector not available")
    
    if column_detector:
        print("🔍 Detecting columns with fine-tuned model...")
        column_detections = column_detector.detect_columns(image)
        print(f"📊 Column detector found {len(column_detections)} columns")
    else:
        print("⚠️ Column detector not available")
    
    # Step 4: Create enhanced blocks from fine-tuned detections
    enhanced_blocks = []
    
    # Process fine-tuned table detections
    for table_idx, table_detection in enumerate(fine_tuned_tables):
        print(f"🔍 Processing fine-tuned table {table_idx + 1}...")
        
        # Create a mock block for table detection
        # Create a simple mock block without layoutparser dependency
        table_block = type('MockBlock', (), {
            'type': 'Table',
            'block': type('MockRectangle', (), {
                'coordinates': table_detection['bbox']
            })(),
            'source': 'fine_tuned_table_detector',
            'confidence': table_detection['confidence'],
            'detection_source': 'fine_tuned_table_detector'
        })()
        
        # Add fine-tuned structure if available
        if column_detections or header_detections:
            table_block.fine_tuned_structure = {
                'columns': column_detections,
                'headers': header_detections,
                'table_bbox': table_detection['bbox'],
                'table_confidence': table_detection['confidence']
            }
            print(f"✅ Added fine_tuned_structure to table block with {len(column_detections)} columns and {len(header_detections)} headers")
        else:
            print(f"⚠️ No fine-tuned structure available for table block")
        
        enhanced_blocks.append(table_block)
        print(f"✅ Added fine-tuned table block {table_idx + 1} with confidence {table_detection['confidence']:.3f}")
    
    # Add header detections to blocks
    if header_detections:
        print(f" Adding {len(header_detections)} header detections to blocks")
        # MULTIPLE HEADERS: Process all detected headers instead of just the best one
        if len(header_detections) > 1:
            # Sort headers by confidence (highest first) for display purposes
            sorted_headers = sorted(header_detections, key=lambda h: h['confidence'], reverse=True)
            print(f" Multiple headers detected - processing all {len(header_detections)} headers:")
            for i, header in enumerate(sorted_headers):
                print(f" Header {i+1}: confidence={header['confidence']:.3f}, bbox={header['bbox']}")
        for header in header_detections:
            # FIX: Expand header bbox to capture more text (fixes OCR issues like "ssets" -> "Assets", "Z0Z3" -> "2023")
            bbox = header['bbox']
            x1, y1, x2, y2 = bbox
            # Add margins to expand bbox
            margin_x = 20  # pixels
            margin_y = 15  # pixels
            expanded_bbox = [
                max(0, x1 - margin_x),  # x1 with left margin
                max(0, y1 - margin_y),  # y1 with top margin
                x2 + margin_x,          # x2 with right margin
                y2 + margin_y           # y2 with bottom margin
            ]
            # Create a mock block for header detection with expanded bbox
            from layoutparser import Rectangle
            header_block = type('MockBlock', (), {
                'type': 'Header',
                'block': Rectangle(*expanded_bbox),
                'source': 'header_detector',
                'confidence': header['confidence']
            })()
            enhanced_blocks.append(header_block)
    # Add column detections to blocks
    if column_detections:
        print(f"📊 Adding {len(column_detections)} column detections to blocks")
        
        for column in column_detections:
            bbox = column['bbox']
            x1, y1, x2, y2 = bbox
            
            # Add margins to expand bbox
            margin_x = 10  # pixels
            margin_y = 10  # pixels
            
            expanded_bbox = [
                max(0, x1 - margin_x),  # x1 with left margin
                max(0, y1 - margin_y),  # y1 with top margin  
                x2 + margin_x,          # x2 with right margin
                y2 + margin_y           # y2 with bottom margin
            ]
            
            # Create a mock block for column detection with expanded bbox
            column_block = type('MockBlock', (), {
                'type': 'Column',
                'block': type('MockRectangle', (), {
                    'coordinates': expanded_bbox
                })(),
                'source': 'column_detector',
                'confidence': column['confidence']
            })()
            enhanced_blocks.append(column_block)
    
    # Count different block types
    header_blocks = [b for b in enhanced_blocks if b.type == "Header"]
    column_blocks = [b for b in enhanced_blocks if b.type == "Column"]
    table_blocks = [b for b in enhanced_blocks if b.type == "Table"]
    other_blocks = [b for b in enhanced_blocks if b.type not in ["Header", "Column", "Table"]]
    
    print(f"   Final block breakdown:")
    print(f"     - Header blocks: {len(header_blocks)}")
    print(f"     - Column blocks: {len(column_blocks)}")
    print(f"     - Table blocks: {len(table_blocks)}")
    print(f"     - Other blocks: {len(other_blocks)}")
    
    # Step 6: Create visualization
    drawn_image = image_rgb.copy()

    # Draw detected blocks with different colors for different sources
    for block in enhanced_blocks:
        x1, y1, x2, y2 = map(int, block.block.coordinates)
        label = block.type
        
        # Color coding based on detection source
        if hasattr(block, 'source') and block.source == 'header_detector':
            color = (0, 255, 0)  # Green for Header Detector
            source_label = "HD"
        elif hasattr(block, 'source') and block.source == 'column_detector':
            color = (0, 0, 255)  # Blue for Column Detector
            source_label = "CD"
        elif hasattr(block, 'source') and block.source == 'fine_tuned_table_detector':
            color = (255, 165, 0)  # Orange for Fine-tuned Table Detector
            source_label = "FT"
        elif hasattr(block, 'detection_source'):
            if 'fine_tuned_table_detector' in block.detection_source:
                color = (255, 165, 0)  # Orange for Fine-tuned Table Detector
                source_label = "FT"
            else:
                color = (255, 0, 0)  # Default red
                source_label = "LP"
        else:
            color = (255, 0, 0)  # Default red
            source_label = "LP"
        
        cv2.rectangle(drawn_image, (x1, y1), (x2, y2), color=color, thickness=2)
        cv2.putText(drawn_image, f"{label} ({source_label})", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, color, 2, cv2.LINE_AA)

    return enhanced_blocks, drawn_image
    
def visualize_layout(image, blocks):
    """Visualize the detected layout blocks."""
    plt.figure(figsize=(12, 12))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Detected Layout Blocks (Table/Text/Title Only)")
    plt.show()

# ----------- STEP 3: OCR & Block Extraction (Updated for CPU) ----------- #
def initialize_ocr():
    """Initialize PaddleOCR with minimal configuration for CPU."""
    try:
        ocr = PaddleOCR(
            lang='en',
            use_angle_cls=True    
        )
        return ocr
    except Exception as e:
        print(f"Error initializing PaddleOCR: {str(e)}")
        raise



def ocr_table_in_chunks(block_image, ocr_engine, x1, y1, chunk_height=400):
    h, w = block_image.shape[:2]
    # cv2.imwrite("debug_full_table_block_image.png", block_image)
    # print("Full table block image saved as debug_full_table_block_image.png")
    # print("Full table block image height:", h, "width:", w)

    extracted_text = []
    overlap = 20  # 20 pixel overlap between chunks NEW CHANGE
    # for y_start in range(0, h, chunk_height):
    y_start = 0     #new change
    while y_start < h:#new change
        y_end = min(y_start + chunk_height, h)
        print(f"Chunk range: y_start={y_start}, y_end={y_end}")
        chunk = block_image[y_start:y_end, :]
        # chunk_filename = f"debug_table_chunk_{y_start}_{y_end}.png"
        # cv2.imwrite(chunk_filename, chunk)
        # print(f"Chunk image saved as {chunk_filename} (height: {chunk.shape[0]}, width: {chunk.shape[1]})")
        try:
            result = ocr_engine.ocr(chunk)
            # print(f"OCR raw result for chunk ({y_start}, {y_end}):", result)
            
            # Handle different PaddleOCR result formats
            if result and len(result) > 0:
                # New PaddleOCR format: result is a list of lists, each containing [bbox, (text, confidence)]
                if isinstance(result[0], list):
                    for line in result[0]:
                        if len(line) >= 2:
                            bbox = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                            text_info = line[1]
                            
                            if isinstance(text_info, tuple) and len(text_info) >= 2:
                                text = text_info[0]
                                score = text_info[1]
                                
                                if text and text.strip():
                                    # Convert bbox to list format
                                    points = [[p[0], p[1] + y_start] for p in bbox]
                                    adjusted_coords = [[p[0] + x1, p[1] + y_start + y1] for p in points]
                                    
                                    extracted_text.append({
                                        'text': text.strip(),
                                        'confidence': float(score),
                                        'coordinates': {
                                            'top_left': adjusted_coords[0],
                                            'top_right': adjusted_coords[1],
                                            'bottom_right': adjusted_coords[2],
                                            'bottom_left': adjusted_coords[3]
                                        }
                                    })
                                    print(f"[CHUNK OCR] Text: '{text.strip()}' | Confidence: {score:.3f}")
                
                # Legacy format (if still supported)
                elif isinstance(result[0], dict) and 'rec_texts' in result[0]:
                    texts = result[0]['rec_texts']
                    scores = result[0]['rec_scores']
                    polys = result[0]['rec_polys']
                    for text, score, poly in zip(texts, scores, polys):
                        if text.strip():
                            points = poly.tolist()
                            points = [[p[0], p[1] + y_start] for p in points]
                            adjusted_coords = [[p[0] + x1, p[1] + y_start + y1] for p in points]
                            extracted_text.append({
                                'text': text,
                                'confidence': float(score),
                                'coordinates': {
                                    'top_left': adjusted_coords[0],
                                    'top_right': adjusted_coords[1],
                                    'bottom_right': adjusted_coords[2],
                                    'bottom_left': adjusted_coords[3]
                                }
                            })
                            print(f"[CHUNK OCR] Text: '{text.strip()}' | Confidence: {score:.3f}")
        except Exception as e:
            print(f"Error processing table chunk: {e}")
            continue
        # Move to next chunk with overlap NEW CHANGE
        y_start = y_start + chunk_height - overlap
        if y_start >= h:
            break
    print(f"Total text items extracted from table (chunks): {len(extracted_text)})")
    return extracted_text

def ocr_column_in_chunks(block_image, ocr_engine, x1, y1, chunk_height=300):
    """
    Process column blocks with optimized chunking to handle memory issues.
    """
    h, w = block_image.shape[:2]
    print(f"Processing column block: height={h}, width={w}")
    
    extracted_text = []
    overlap = 30  # Larger overlap for columns to maintain continuity
    y_start = 0
    
    while y_start < h:
        y_end = min(y_start + chunk_height, h)
        #Add minimum chunk height validation
        if y_end - y_start < 5:  # Minimum 5 pixels required
            print(f"⚠️ Skipping invalid chunk: y_start={y_start}, y_end={y_end} (height too small)")
            break
        print(f"Column chunk range: y_start={y_start}, y_end={y_end}")
        chunk = block_image[y_start:y_end, :]
        
        try:
            result = ocr_engine.ocr(chunk)
            
            # Handle different PaddleOCR result formats
            if result and len(result) > 0:
                # New PaddleOCR format: result is a list of lists, each containing [bbox, (text, confidence)]
                if isinstance(result[0], list):
                    for line in result[0]:
                        if len(line) >= 2:
                            bbox = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                            text_info = line[1]
                            
                            if isinstance(text_info, tuple) and len(text_info) >= 2:
                                text = text_info[0]
                                score = text_info[1]
                                
                                if text and text.strip():
                                    # Filter out low confidence results and noise
                                    confidence_threshold = 0.6
                                    if score < confidence_threshold or len(text.strip()) < 1:
                                        continue
                                        
                                    # Check if text looks like noise (repeated characters, etc.)
                                    min_unique_chars = 2
                                    if len(set(text.strip())) < min_unique_chars and len(text.strip()) > 5:
                                        continue
                                    
                                    # Convert bbox to list format
                                    points = [[p[0], p[1] + y_start] for p in bbox]
                                    adjusted_coords = [[p[0] + x1, p[1] + y_start + y1] for p in points]
                                    
                                    # Check if this text might be duplicate from overlap
                                    is_duplicate = False
                                    duplicate_threshold_y = 5
                                    duplicate_threshold_x = 10
                                    
                                    for existing in extracted_text:
                                        if (abs(existing['coordinates']['top_left'][1] - adjusted_coords[0][1]) < duplicate_threshold_y and
                                            abs(existing['coordinates']['top_left'][0] - adjusted_coords[0][0]) < duplicate_threshold_x):
                                            # If coordinates are very close, keep the one with higher confidence
                                            if score > existing['confidence']:
                                                # Replace existing with this one
                                                existing['text'] = text
                                                existing['confidence'] = float(score)
                                                existing['coordinates'] = {
                                                    'top_left': adjusted_coords[0],
                                                    'top_right': adjusted_coords[1],
                                                    'bottom_right': adjusted_coords[2],
                                                    'bottom_left': adjusted_coords[3]
                                                }
                                            is_duplicate = True
                                            break
                                    
                                    if not is_duplicate:
                                        extracted_text.append({
                                            'text': text.strip(),
                                            'confidence': float(score),
                                            'coordinates': {
                                                'top_left': adjusted_coords[0],
                                                'top_right': adjusted_coords[1],
                                                'bottom_right': adjusted_coords[2],
                                                'bottom_left': adjusted_coords[3]
                                            }
                                        })
                                        print(f"[COLUMN OCR] Text: '{text.strip()}' | Confidence: {score:.3f}")
                
                # Legacy format (if still supported)
                elif isinstance(result[0], dict) and 'rec_texts' in result[0]:
                    texts = result[0]['rec_texts']
                    scores = result[0]['rec_scores']
                    polys = result[0]['rec_polys']
                    
                    for text, score, poly in zip(texts, scores, polys):
                        if text.strip():
                            # Filter out low confidence results and noise
                            confidence_threshold = 0.6
                            if score < confidence_threshold or len(text.strip()) < 1:
                                continue
                                
                            # Check if text looks like noise (repeated characters, etc.)
                            min_unique_chars = 2
                            if len(set(text.strip())) < min_unique_chars and len(text.strip()) > 5:
                                continue
                                
                            points = poly.tolist()
                            points = [[p[0], p[1] + y_start] for p in points]
                            adjusted_coords = [[p[0] + x1, p[1] + y_start + y1] for p in points]
                            
                            # Check if this text might be duplicate from overlap
                            is_duplicate = False
                            duplicate_threshold_y = 5
                            duplicate_threshold_x = 10
                            
                            for existing in extracted_text:
                                if (abs(existing['coordinates']['top_left'][1] - adjusted_coords[0][1]) < duplicate_threshold_y and
                                    abs(existing['coordinates']['top_left'][0] - adjusted_coords[0][0]) < duplicate_threshold_x):
                                    # If coordinates are very close, keep the one with higher confidence
                                    if score > existing['confidence']:
                                        # Replace existing with this one
                                        existing['text'] = text
                                        existing['confidence'] = float(score)
                                        existing['coordinates'] = {
                                            'top_left': adjusted_coords[0],
                                            'top_right': adjusted_coords[1],
                                            'bottom_right': adjusted_coords[2],
                                            'bottom_left': adjusted_coords[3]
                                        }
                                    is_duplicate = True
                                    break
                            
                            if not is_duplicate:
                                extracted_text.append({
                                    'text': text,
                                    'confidence': float(score),
                                    'coordinates': {
                                        'top_left': adjusted_coords[0],
                                        'top_right': adjusted_coords[1],
                                        'bottom_right': adjusted_coords[2],
                                        'bottom_left': adjusted_coords[3]
                                    }
                                })
                                print(f"[COLUMN OCR] Text: '{text.strip()}' | Confidence: {score:.3f}")
                            
        except Exception as e:
            print(f"Error processing column chunk: {e}")
            continue
        
        # Move to next chunk with overlap
        y_start = y_start + chunk_height - overlap
        if y_start >= h:
            break
    
    # Sort by Y coordinate to maintain vertical order
    extracted_text.sort(key=lambda x: x['coordinates']['top_left'][1])
    
    print(f"Total text items extracted from column (chunks): {len(extracted_text)}")
    return extracted_text

def extract_text_from_block(image, block, ocr_engine):
    """
    Extract text from a specific block using PaddleOCR
    Args:
        image: The full page image
        block: The layout block to process
        ocr_engine: Initialized PaddleOCR engine
    Returns:
        list: List of extracted text blocks with coordinates
    """
    try:
        height, width = image.shape[:2]
        # print("extract_text_from_block: height =", height, "width =", width)
        # cv2.imwrite("debug_fullpage_image.png", image)
        
        x1, y1, x2, y2 = map(int, block.block.coordinates)
        print(f"\nProcessing block at coordinates: ({x1}, {y1}, {x2}, {y2})")

        # Ensure coordinates are within image bounds
        if block.type == "Column":
            # For column blocks, respect the actual column boundaries
            x1 = max(0, min(x1, width-1))
            x2 = max(0, min(x2, width-1))
        else:
            # For other blocks (tables, headers), use full width
            x1 = 0
            x2 = width
            
        y1 = max(0, min(y1, height-1))
        y2 = max(0, min(y2, height-1))
        
        # Extract block image
        block_image = image[y1:y2, x1:x2]
        if block_image.size == 0:
            print("Warning: Empty block image")
            return []

        # Process based on block type
        if block.type == "Table":
            print("Processing table block with chunked OCR...")
            # cv2.imwrite(f"debug_table_block_{x1}_{y1}_{x2}_{y2}.png", block_image)
            # print(f"Saved table block image: debug_table_block_{x1}_{y1}_{x2}_{y2}.png")
            try:
                # Resize large images to prevent memory issues
                max_dim = 1000
                h, w = block_image.shape[:2]
                resized = False
                scale = 1.0
                # if max(h, w) > max_dim:
                #     scale = max_dim / max(h, w)
                #     block_image_resized = cv2.resize(block_image, (int(w * scale), int(h * scale)))
                #     print(f"Resized table image to {block_image_resized.shape[1]}x{block_image_resized.shape[0]} to avoid memory issues.")
                #     resized = True
                # else:
                block_image_resized = block_image

                # Use original table chunked OCR
                extracted_text = ocr_table_in_chunks(block_image_resized, ocr_engine, x1, y1, chunk_height=400)
                # If resized, scale coordinates back to original
                if resized and extracted_text:
                    inv_scale = 1.0 / scale
                    for item in extracted_text:
                        for key in item['coordinates']:
                            item['coordinates'][key][0] = int((item['coordinates'][key][0] - x1) * inv_scale + x1)
                            item['coordinates'][key][1] = int((item['coordinates'][key][1] - y1) * inv_scale + y1)
                return extracted_text
            except Exception as e:
                print(f"Error processing table: {e}")
                return []
                
        elif block.type == "Column":
            print("Processing column block with chunked OCR...")
            try:
                # Use column chunked OCR with actual column boundaries
                extracted_text = ocr_column_in_chunks(block_image, ocr_engine, x1, y1)
                return extracted_text
            except Exception as e:
                print(f"Error processing column: {e}")
                return []
                
        else:
            # For other blocks (Header, Text, etc.), use regular OCR
            print(f"Processing {block.type} block with regular OCR...")
            try:
                #Add memory check and resize for large Title blocks
                if block.type == "Title":
                    block_area = (x2 - x1) * (y2 - y1)
                    MAX_BLOCK_AREA = 1000000  # 1M pixels threshold
                    
                    if block_area > MAX_BLOCK_AREA:
                        print(f"⚠️ Large Title block detected ({block_area:,} pixels), resizing to prevent memory issues...")
                        # Calculate new dimensions (maintain aspect ratio)
                        aspect_ratio = (x2 - x1) / (y2 - y1)
                        new_height = int(np.sqrt(MAX_BLOCK_AREA / aspect_ratio))
                        new_width = int(new_height * aspect_ratio)
                        
                        # Resize block image
                        block_image = cv2.resize(block_image, (new_width, new_height))
                        print(f"✅ Resized Title block to {new_width}x{new_height} pixels")
                
                result = ocr_engine.ocr(block_image)
                extracted_text = []
                
                if result and len(result) > 0:
                    # New PaddleOCR format: result is a list of lists, each containing [bbox, (text, confidence)]
                    if isinstance(result[0], list):
                        print(f"Found {len(result[0])} text lines in block (new format)")
                        
                        for line in result[0]:
                            if len(line) >= 2:
                                bbox = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                                text_info = line[1]
                                
                                if isinstance(text_info, tuple) and len(text_info) >= 2:
                                    text = text_info[0]
                                    score = text_info[1]
                                    
                                    if text and text.strip():
                                        print(f"Extracted text: {text} (confidence: {score})")
                                        
                                        # Convert bbox to list format and adjust coordinates
                                        adjusted_coords = [[p[0] + x1, p[1] + y1] for p in bbox]
                                        
                                        extracted_text.append({
                                            'text': text.strip(),
                                            'confidence': float(score),
                                            'coordinates': {
                                                'top_left': adjusted_coords[0],
                                                'top_right': adjusted_coords[1],
                                                'bottom_right': adjusted_coords[2],
                                                'bottom_left': adjusted_coords[3]
                                            }
                                        })
                    
                    # Legacy format (if still supported)
                    elif isinstance(result[0], dict) and 'rec_texts' in result[0]:
                        texts = result[0]['rec_texts']
                        scores = result[0]['rec_scores']
                        polys = result[0]['rec_polys']
                        
                        print(f"Found {len(texts)} text lines in block (legacy format)")
                        
                        for text, score, poly in zip(texts, scores, polys):
                            if text.strip():
                                print(f"Extracted text: {text} (confidence: {score})")
                                
                                # Convert poly to list of points
                                points = poly.tolist()
                                
                                # Adjust coordinates relative to the block
                                adjusted_coords = [[p[0] + x1, p[1] + y1] for p in points]
                                
                                extracted_text.append({
                                    'text': text,
                                    'confidence': float(score),
                                    'coordinates': {
                                        'top_left': adjusted_coords[0],
                                        'top_right': adjusted_coords[1],
                                        'bottom_right': adjusted_coords[2],
                                        'bottom_left': adjusted_coords[3]
                                    }
                                })
                            
                print(f"Total text items extracted: {len(extracted_text)}")
                return extracted_text
            except Exception as e:
                print(f"Error in block OCR: {e}")
                return []
            
    except Exception as e:
        print(f"Error in extract_text_from_block: {e}")
        return []

def process_blocks_with_ocr(image, blocks, ocr_engine):
    """
    Process all detected blocks with OCR (without fine-tuned detector enhancements)
    Args:
        image: The full page image
        blocks: List of detected layout blocks
        ocr_engine: Initialized OCR engine
    Returns:
        dict: Dictionary containing OCR results for each block
    """
    results = {
        'blocks': [],
        'summary': {
            'total_blocks': 0,
            'table_blocks': 0,
            'header_blocks': 0,
            'column_blocks': 0,
            'total_tables_detected': 0,
            'total_headers_detected': 0,
            'total_columns_detected': 0
        }
    }
    
    for block_idx, block in enumerate(blocks):
        try:
            print(f"\n{'='*60}")
            print(f"Processing Block {block_idx + 1}: {block.type}")
            print(f"{'='*60}")
            
            # Basic block information
            block_result = {
                'block_index': block_idx + 1,
                'type': block.type,
                'coordinates': block.block.coordinates,
                'detection_source': getattr(block, 'detection_source', 'unknown'),
                'text_content': extract_text_from_block(image, block, ocr_engine)
            }
            
            # Process based on block type
            if block.type == "Table":
                results['summary']['table_blocks'] += 1
                print(f"📊 Processing TABLE block...")
                
                # Copy fine_tuned_structure if available
                if hasattr(block, 'fine_tuned_structure'):
                    block_result['fine_tuned_structure'] = block.fine_tuned_structure
                    print(f"✅ Fine-tuned structure found with {len(block.fine_tuned_structure.get('columns', []))} columns")
                else:
                    print(f"⚠️ No fine-tuned structure available for table block")
                
                # Add table summary
                block_result['table_summary'] = {
                        'total_headers': len(block_result.get('fine_tuned_structure', {}).get('headers', [])),
                        'total_columns': len(block_result.get('fine_tuned_structure', {}).get('columns', [])),
                        'has_fine_tuned_detections': hasattr(block, 'fine_tuned_structure'),
                        'detection_source': block_result['detection_source']
                    }
            
            elif block.type == "Header":
                results['summary']['header_blocks'] += 1
                print(f"📋 Processing HEADER block...")
                print(f"   Extracted {len(block_result['text_content'])} text items")
                
                # Add header confidence if available
                if hasattr(block, 'confidence'):
                    block_result['header_confidence'] = block.confidence
                    print(f"   Header confidence: {block.confidence:.3f}")
            
            elif block.type == "Column":
                results['summary']['column_blocks'] += 1
                print(f"📊 Processing COLUMN block...")
                print(f"   Extracted {len(block_result['text_content'])} text items")
                
                # Add column confidence if available
                if hasattr(block, 'confidence'):
                    block_result['column_confidence'] = block.confidence
                    print(f"   Column confidence: {block.confidence:.3f}")
            
            else:
                print(f"🔍 Processing {block.type} block...")
                print(f"   Extracted {len(block_result['text_content'])} text items")
            
            results['summary']['total_blocks'] += 1
            results['blocks'].append(block_result)
            
        except Exception as e:
            print(f"❌ Error processing block {block_idx + 1}: {e}")
            continue
    
    # Print final summary
    print(f"\n{'='*60}")
    print(f"PROCESSING SUMMARY")
    print("="*60)
    print(f"Total blocks processed: {results['summary']['total_blocks']}")
    print(f"  - Table blocks: {results['summary']['table_blocks']}")
    print(f"  - Header blocks: {results['summary']['header_blocks']}")
    print(f"  - Column blocks: {results['summary']['column_blocks']}")
    print(f"Fine-tuned detections: ENABLED")
    print(f"  - Tables detected: {results['summary']['total_tables_detected']}")
    print(f"  - Headers detected: {results['summary']['total_headers_detected']}")
    print(f"  - Columns detected: {results['summary']['total_columns_detected']}")
    print(f"{'='*60}")
    
    # 🔧 FIX: Sort column blocks by X-coordinate (left to right)WORKING
    column_blocks = [block for block in results['blocks'] if block['type'] == 'Column']
    if column_blocks:
        print(f"\n🔧 Sorting {len(column_blocks)} column blocks by X-coordinate...")
        column_blocks.sort(key=lambda block: block['coordinates'][0])  # Sort by x1 coordinate
        
        # Update the blocks list with sorted column blocks
        other_blocks = [block for block in results['blocks'] if block['type'] != 'Column']
        results['blocks'] = other_blocks + column_blocks
        
        print(f"Column block order after sorting:")
        for i, block in enumerate(column_blocks):
            x1, y1, x2, y2 = block['coordinates']
            print(f"  Column {i+1}: x1={x1}, x2={x2}")
    
    # STEP 3 DEBUG: OCR Results Check Working
    print(f"\n🔍 STEP 3 DEBUG: OCR Results Check")
    print(f"   Total OCR result blocks: {len(results['blocks'])}")
    ###WORKING
    header_ocr_blocks = [block for block in results['blocks'] if block['type'] == 'Header']
    table_ocr_blocks = [block for block in results['blocks'] if block['type'] == 'Table']
    column_ocr_blocks = [block for block in results['blocks'] if block['type'] == 'Column']
    other_ocr_blocks = [block for block in results['blocks'] if block['type'] not in ['Header', 'Table', 'Column']]
    
    print(f"   OCR blocks breakdown:")
    print(f"     - Header OCR blocks: {len(header_ocr_blocks)}")
    print(f"     - Table OCR blocks: {len(table_ocr_blocks)}") #WORKING
    print(f"     - Column OCR blocks: {len(column_ocr_blocks)}")
    print(f"     - Other OCR blocks: {len(other_ocr_blocks)}")
   
    
    # Check column OCR results
    if column_ocr_blocks:
        print(f"\n   Column OCR Results:")
        for i, column_block in enumerate(column_ocr_blocks):
            print(f"     Column {i+1}:")
            print(f"       - Coordinates: {column_block['coordinates']}")
            print(f"       - Detection source: {column_block['detection_source']}")
            print(f"       - Text items: {len(column_block['text_content'])}")
            
            if 'column_confidence' in column_block:
                print(f"       - Column confidence: {column_block['column_confidence']:.3f}")
            
            # Show extracted text
            for j, text_item in enumerate(column_block['text_content']):
                print(f"         Text {j+1}: '{text_item['text']}' (conf: {text_item['confidence']:.3f})")
    else:
        print(f"   ⚠️ No column OCR blocks found!")
    
    return results

def visualize_ocr_results(image, ocr_results):
    """
    Visualize OCR results on the image
    Args:
        image: The original image
        ocr_results: Dictionary containing OCR results
    """
    img = image.copy()
    plt.figure(figsize=(15, 15))

    for block in ocr_results['blocks']:
        coords = block['coordinates']
        x1, y1, x2, y2 = map(int, coords)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, block['type'], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        for text_item in block['text_content']:
            coords = text_item['coordinates']
            pts = np.array([
                coords['top_left'],
                coords['top_right'],
                coords['bottom_right'],
                coords['bottom_left']
            ], np.int32)
            cv2.polylines(img, [pts], True, (255, 0, 0), 2)

    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title("OCR Results with Text Lines")
    plt.show()



def group_text_items_into_rows(text_items, y_thresh=15):
    # Each row is a list of items
    rows = []
    for item in sorted(text_items, key=lambda x: x['coordinates']['top_left'][1]):
        y = item['coordinates']['top_left'][1]
        placed = False
        for row in rows:
            # Compare with the first item in the row
            if abs(row[0]['coordinates']['top_left'][1] - y) < y_thresh:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])
    # Sort items in each row by X
    for row in rows:
        row.sort(key=lambda x: x['coordinates']['top_left'][0])
    return rows


def match_columns_with_model_blocks(rows, target_column_count, model_column_blocks):
    """
    Match table columns with model-detected column blocks to create proper column structure.
    
    Args:
        rows: List of rows, where each row is a list of text items
        target_column_count: The target number of columns
        model_column_blocks: List of model-detected column blocks with bbox and confidence
    
    Returns:
        List of matched column definitions with positions and metadata
    """
    if not model_column_blocks:
        print("⚠️ No model column blocks available for matching")
        return None
    
    print(f"🔧 Matching {len(model_column_blocks)} model column blocks with target of {target_column_count} columns...")
    
    # Sort model columns by X position (left to right)
    sorted_columns = sorted(model_column_blocks, key=lambda x: x['bbox'][0])
    
    # Analyze column positions from rows that have the target column count
    target_rows = [row for row in rows if len(row) == target_column_count]
    
    if not target_rows:
        print(f"⚠️ No rows found with exactly {target_column_count} columns")
        return None
    
    print(f"Found {len(target_rows)} rows with exactly {target_column_count} columns")
    
    # Calculate average X positions for each column from target rows
    column_positions = [[] for _ in range(target_column_count)]
    
    for row_idx, row in enumerate(target_rows):
        for col_idx, item in enumerate(row):
            if isinstance(item, dict) and 'coordinates' in item:
                x_start = item['coordinates']['top_left'][0]
                x_end = item['coordinates']['top_right'][0]
                center_x = (x_start + x_end) / 2
                column_positions[col_idx].append({
                    'x_start': x_start,
                    'x_end': x_end,
                    'center_x': center_x,
                    'text': item.get('text', '')
                })
    
    # Create column definitions with average positions
    matched_columns = []
    for col_idx, positions in enumerate(column_positions):
        if not positions:
            print(f"⚠️ No position data for column {col_idx}")
            continue
        
        # Calculate averages
        avg_x_start = sum(pos['x_start'] for pos in positions) / len(positions)
        avg_x_end = sum(pos['x_end'] for pos in positions) / len(positions)
        avg_center = sum(pos['center_x'] for pos in positions) / len(positions)
        
        # Find the closest model column block
        best_model_match = None
        min_distance = float('inf')
        
        for model_col in sorted_columns:
            model_center_x = (model_col['bbox'][0] + model_col['bbox'][2]) / 2
            distance = abs(avg_center - model_center_x)
            
            if distance < min_distance:
                min_distance = distance
                best_model_match = model_col
        
        if best_model_match:
            matched_column = {
                'column_index': col_idx,
                'avg_x_position': avg_center,
                'x_start': avg_x_start,
                'x_end': avg_x_end,
                'model_bbox': best_model_match['bbox'],
                'model_confidence': best_model_match['confidence'],
                'distance_to_model': min_distance,
                'sample_count': len(positions)
            }
            matched_columns.append(matched_column)
            
            print(f"  Column {col_idx}: matched with model block (distance: {min_distance:.1f}, confidence: {best_model_match['confidence']:.3f})")
        else:
            print(f"  Column {col_idx}: no model block match found")
    
    # Sort by X position (left to right) to ensure proper column order
    matched_columns.sort(key=lambda x: x['x_start'])
    
    # Update column indices after sorting
    for i, col in enumerate(matched_columns):
        col['column_index'] = i
        print(f"  Final Column {i}: x_start={col['x_start']:.1f}, x_end={col['x_end']:.1f}, center={col['avg_x_position']:.1f}")
    
    print(f"✅ Successfully matched {len(matched_columns)} columns with model blocks")
    return matched_columns

def generate_context_in_desired_format(structured_table, column_headers, header_row_count=2, debug=False):
    """
    Generate context in the format:
    - 'Revenue + 3 Months Ending June 30 → 29,420' (term + header → value)
    - 'Revenue + Year-to-Date → 57,380' (term + header → value)
    
    Args:
        structured_table: List of rows where each row is a list of strings (new format)
        column_headers: List of column headers from header OCR (already perfect!)
        header_row_count: Number of header rows to skip
        debug: Whether to print debug information
    """
    context_lines = []
    
    print(f"\n📋 Generating context in desired format from structured table...")
    print(f"Header rows to skip: {header_row_count}")
    print(f"Total rows in table: {len(structured_table)}")
    print(f"Column headers: {len(column_headers)}")
    
    # Use the perfect headers from header OCR directly
    header_dates = [h['merged_header'] for h in column_headers]
    print(f"Using perfect headers from header OCR: {header_dates}")
    
    # Skip header rows and process data rows
    for row_idx in range(header_row_count + 1, len(structured_table)):
        row = structured_table[row_idx]
        
        if not row or len(row) == 0:
            continue
            
        # First column (index 0) is always the term
        term = row[0].strip() if row[0] else ""
        
        if not term or term in ["", "-", "--", "—"]:
            continue
            
        print(f"\n🔍 Processing row {row_idx + 1}: '{term}'")
        
        # Process each data column (skip first column as it's the term)
        for col_idx in range(1, len(row)):
            value = row[col_idx].strip() if row[col_idx] else ""
            
            if not value or value in ["", "-", "--", "—"]:
                continue
                
            # Get header from header OCR results
            header_array_idx = col_idx - 1
            if header_array_idx < len(header_dates):
                header = header_dates[header_array_idx]
                if header:  # Only create context if header is not empty
                    context_line = f"{term} + {header} → {value}"
                    context_lines.append(context_line)
                    print(f"   📅 {context_line}")
            else:
                # Fallback: use column index
                context_line = f"{term} + Column_{col_idx} → {value}"
                context_lines.append(context_line)
                print(f"   📊 {context_line}")
    
    print(f"\n✅ Generated {len(context_lines)} context lines")
    return context_lines
# --- END OF FILE ---
