import json
import logging
import math
import traceback
import PyPDF2
import camelot
import re
import os
import pytesseract
import pandas as pd
from rapidfuzz import fuzz
from typing import List, Dict, Optional, Tuple, Union
from collections import defaultdict, Counter
from pdf2image import convert_from_path
from PIL import Image
import pdfplumber
from pydantic import BaseModel, Field
from datetime import datetime
import pytz
import calendar
from paddleocr import PaddleOCR

# Add this cache dictionary near the top of your file (after imports)
model_result_cache = {}

def get_cached_model_result(context, main_term, raw_date, expected_scale):
    """
    Get model result from cache or call the model if not cached.
    """
    cache_key = (context, main_term, raw_date, expected_scale)
    if cache_key in model_result_cache:
        return model_result_cache[cache_key]
    result = oxane_extractor.extract_value(context, main_term, raw_date, expected_scale=expected_scale)
    model_result_cache[cache_key] = result
    return result

import fitz
import sys
from fastapi import HTTPException
from app.config.config import STATIC_DIR, term_synonyms
from app.monitoring.metrics import ExtractionMetrics
# from app.utils.learning import ExtractionLearner
from app.utils.response_formatter import format_response_v2
from app.utils.oxane_model_loader import get_oxane_model
from app.utils.rag_model_loader import get_sentence_model
from app.utils.oxane_extractor import oxane_extractor
from app.utils.rag_model_loader import get_rag_system
from app.utils.logging_manager import extraction_logger as logger
from paddleocr import PaddleOCR  # Add this for OCR functionality
import numpy as np  
import cv2
import torch
import gc
# Add these imports at the top of the file after the existing imports
import sys
import os

# Add the new pipeline path to sys.path so we can import from it
new_pipeline_path = os.path.join(os.path.dirname(__file__), '..', '..', 'layout-parser', 'PaddleOCR', 'integrated_code')
if new_pipeline_path not in sys.path:
    sys.path.append(new_pipeline_path)

# Import the new pipeline functions directly
try:
    from layout_layer import (
        initialize_all_detectors,
        detect_layout,
        process_blocks_with_ocr,
        convert_pdf_to_image,
        extract_metadata,
        initialize_ocr,
        verify_metadata,
        visualize_ocr_results,
        group_text_items_into_rows,
        match_columns_with_model_blocks,
        generate_context_in_desired_format,
    )
    NEW_PIPELINE_AVAILABLE = True
    print("Successfully imported new pipeline functions")
except ImportError as e:
    print(f"Warning: Could not import new pipeline functions: {e}")
    print(f"Make sure the newpipeline_final_13aug.py file is accessible at: {new_pipeline_path}")
    NEW_PIPELINE_AVAILABLE = False

# Get the Oxane model from the loader
oxane_model = get_oxane_model()



# Get the sentence model from the rag_model_loader
model = get_sentence_model()

logging.info(f"Loaded term synonyms: {term_synonyms}")

# Financial indicators for value extraction
financial_indicators = [
    r'\b(usd|eur|dollars?|euros?|jpy|yen)\b',
    r'\b(million|billion|thousand|m|b|k)\b',
    r'[\$€£¥]',
    r'\b(total|value|net|gross|revenue|income|profit|loss)\b'
]

# Add after the imports section
FRENCH_MONTHS = {
    # Full names
    'janvier': 'January',
    'février': 'February',
    'fevrier': 'February',
    'mars': 'March',
    'avril': 'April',
    'mai': 'May',
    'juin': 'June',
    'juillet': 'July',
    'août': 'August',
    'aout': 'August',
    'septembre': 'September',
    'octobre': 'October',
    'novembre': 'November',
    'décembre': 'December',
    'decembre': 'December',
    
    # Abbreviated forms
    'janv': 'Jan',
    'fév': 'Feb',
    'fev': 'Feb',
    'mar': 'Mar',
    'avr': 'Apr',
    'mai': 'May',
    'juin': 'Jun',
    'juil': 'Jul',
    'août': 'Aug',
    'aout': 'Aug',
    'sept': 'Sep',
    'oct': 'Oct',
    'nov': 'Nov',
    'déc': 'Dec',
    'dec': 'Dec',
    
    # Capitalized versions
    'Janvier': 'January',
    'Février': 'February',
    'Fevrier': 'February',
    'Mars': 'March',
    'Avril': 'April',
    'Mai': 'May',
    'Juin': 'June',
    'Juillet': 'July',
    'Août': 'August',
    'Aout': 'August',
    'Septembre': 'September',
    'Octobre': 'October',
    'Novembre': 'November',
    'Décembre': 'December',
    'Decembre': 'December'
}

# --------------------- Pydantic Models ---------------------

class BoundingRegion(BaseModel):
    pageNumber: int
    polygon: List[float] = Field(default=[200.47, 376.83, 228.74, 387.84])
    matchedTerm: str = Field(default="", description="The actual term matched in the document")

class FieldValue(BaseModel):
    type: str
    valueString: str
    finalValue: float = Field(default=0.0, description="Numeric value with applied decimal separator")
    content: str
    boundingRegions: List[BoundingRegion]
    confidence: float
    period: str = Field(default="", description="Period information (quarter/year)")
    date: Optional[str] = Field(default=None, description="Exact date extracted from the document")
    rawIdentifier: str = Field(default="", description="Raw identifier (million/billion) for the value")

class DocumentFields(BaseModel):
    fields: Dict[str, Union[FieldValue, List[FieldValue]]]  # Allow either single FieldValue or List
    docType: str
    highlighted_pdf_path: Optional[str] = None

class AnalyzeResult(BaseModel):
    apiVersion: str = datetime.now().strftime("%Y-%m-%d")
    errorMessage: Optional[str] = Field(default=None, description="Error message if processing fails")
    documents: List[DocumentFields]

class ExtractTermsResponse(BaseModel):
    status: str = "succeeded"
    createdDateTime: str
    lastUpdatedDateTime: str
    analyzeResult: AnalyzeResult

class TermExtraction(BaseModel):
    label: str
    matchedTerm: str
    value: float
    page: int
    confidence: float
    period: str
    date: str = Field(default=None, description="Exact date extracted from the document")
    polygon: List[float] = Field(default=None)
    rawIdentifier: str = Field(default="", description="Raw identifier (million/billion) for the value")
    is_negative: bool = Field(default=False, description="Indicates if the value is negative")
    source: str = Field(default="unknown", description="Source of extraction ('row' or 'column')")
    model_context: str = Field(default="", description="Model's response/context for this extraction")
    currency: Optional[str] = Field(default=None, description="Currency of the extracted value")
class MockCamelotTable:
    def __init__(self, df, page, accuracy):
        self.df = df
        self.page = page
        self.parsing_report = {'accuracy': accuracy}
        self.flavor = 'stream'
        self.context_lines = []
        self.table_info = {}

# --------------------- Extraction Functions ---------------------

def process_table_headers(table):
    """
    Process table headers using both Oxane model and regex.
    """
    # Get table text for Oxane model
    table_text = table.df.to_string()
    print("\n=== MODEL DEBUG: Input to Oxane Model ===")
    print(f"Table text being sent to Oxane model:\n{table_text[:500]}...")  # Show first 500 chars
    
    # Try Oxane model first
    # oxane_headers = {}
    # print("\n=== MODEL DEBUG: Oxane Model Extraction ===")
    # oxane_headers = oxane_extractor.extract_table_headers(table_text)
    # print("Oxane Model Headers:")
    # print(oxane_headers)
    
    # Original regex processing
    df = table.df.copy()
    
    # Check if the DataFrame already has meaningful headers (not just Column_0, Column_1, etc.)
    current_headers = df.columns.tolist()
    has_meaningful_headers = any(not header.startswith('Column_') and header.strip() != '' for header in current_headers)
    
    if has_meaningful_headers:
        # DataFrame already has meaningful headers, don't modify them
        print("DataFrame already has meaningful headers, preserving them")
        print(f"Current headers: {current_headers}")
    elif len(df) >= 2:
        first_row = df.iloc[0].astype(str).str.strip()
        second_row = df.iloc[1].astype(str).str.strip()
        new_headers = []
        for i in range(len(first_row)):
            if second_row[i].lower() != 'nan' and second_row[i] != "":
                header = first_row[i] + " " + second_row[i]
            else:
                header = first_row[i]
            new_headers.append(header)
        df.columns = new_headers
        df = df.iloc[2:].reset_index(drop=True)
    elif len(df) > 0:
        first_row = df.iloc[0].astype(str).str.strip()
        new_headers = [value if value.lower() != 'nan' and value != "" else f'Column_{i}' for i, value in enumerate(first_row)]
        df.columns = new_headers
        df = df.iloc[1:].reset_index(drop=True)
    
    print("\n=== REGEX EXTRACTION ===")
    print("Regex Headers:")
    print(df.columns.tolist())
    
    # Print all extraction details
    print("\n=== DETAILED EXTRACTION INFORMATION ===")
    
    # ADD THIS DEBUG PRINTING FOR TABLE STRUCTURE
    print("\n=== TABLE STRUCTURE DEBUG ===")
    print("Table shape:", df.shape)
    print("Column headers:", df.columns.tolist())
    print("\nRow contents:")
    for row_idx in range(len(df)):
        row_data = []
        for col_idx in range(len(df.columns)):
            cell_value = df.iloc[row_idx, col_idx]
            if pd.isna(cell_value):
                row_data.append('')
            else:
                row_data.append(str(cell_value).strip())
        print(f"Row {row_idx}: {row_data}")
    print("=== END TABLE STRUCTURE DEBUG ===\n")
    
    for col_idx, col in enumerate(df.columns):
        if not isinstance(col, str):
            continue
            
        print(f"\nColumn {col_idx} - {col}:")
        print("-" * 30)
        
        # Get period info
        print("\n=== MODEL DEBUG: Period Extraction ===")
        print("DEBUG: DataFrame for period extraction function process table headers:",df)
        print("DEBUG: Column index for period extraction function process table headers:", col_idx)
        regex_period = extract_period_info(df, col_idx)
        print(f"Regex extracted period function process table headers:: {regex_period}")
       
        period = regex_period
        print(f"Period extraction function process table headers - Regex: {regex_period}, Final: {period}")

        # Get date if available
        print("\n=== MODEL DEBUG: Date Extraction ===")
       
        
        regex_date = get_date_from_column_header(df, col_idx)
        print(f"Regex extracted date function process table headers: {regex_date}")
       
        date = regex_date
        if date:
            print(f"Date extraction function process table headers- Regex: {regex_date}, Final: {date}")
                    
        # Get scale
        print("\n=== REGEX DEBUG: Scale Extraction ===")
        scale = determine_value_scale(
            text_context=col,
            value_position=0,
            term=col,
            document_scales={'default': 'thousand'},
            page_text="",
            page_num=table.page
        )
        print(f"Regex extracted scale function process table headers: {scale}")
        
  
    new_headers = []        
    for i in range(len(df.columns)):
        new_headers.append(df.columns[i])  # Keep existing header
    df.columns = new_headers
    
    table.df = df
    print(f"Table headers after processing: \n", table.df)
    return table

def extract_period_info(df: pd.DataFrame, col_idx: int, row_idx: int = None) -> str:
    """
    Extract period information using regex only.
    """
    # Original regex processing
    try:
        patterns = {
            'period_indicator': [
                # Standalone period indicators
                r'\bTTM\b',  # TTM
                r'\bYTD\b',  # YTD
                r'\bLTM\b',  # LTM
                r'\bMTD\b',  # MTD
                r'\bQTD\b',  # QTD
                
                # Period indicators with years
                r'TTM\s+\d{4}',  # TTM 2024
                r'YTD\s+\d{4}',  # YTD 2024
                r'LTM\s+\d{4}',  # LTM 2024
                r'MTD\s+\d{4}',  # MTD 2024
                r'QTD\s+\d{4}',  # QTD 2024
                r'TTM\s+\d{2}',  # TTM 24
                r'YTD\s+\d{2}',  # YTD 24
                r'LTM\s+\d{2}',  # LTM 24
                r'MTD\s+\d{2}',  # MTD 24
                r'QTD\s+\d{2}',  # QTD 24
                
                # Period indicators with years (alternative order)
                r'\d{4}\s+TTM',  # 2024 TTM
                r'\d{4}\s+YTD',  # 2024 YTD
                r'\d{4}\s+LTM',  # 2024 LTM
                r'\d{4}\s+MTD',  # 2024 MTD
                r'\d{4}\s+QTD',  # 2024 QTD
                r'\d{2}\s+TTM',  # 24 TTM
                r'\d{2}\s+YTD',  # 24 YTD
                r'\d{2}\s+LTM',  # 24 LTM
                r'\d{2}\s+MTD',  # 24 MTD
                r'\d{2}\s+QTD',  # 24 QTD
                
                # Period indicators with separators
                r'TTM[-/]\d{4}',  # TTM-2024
                r'YTD[-/]\d{4}',  # YTD-2024
                r'LTM[-/]\d{4}',  # LTM-2024
                r'MTD[-/]\d{4}',  # MTD-2024
                r'QTD[-/]\d{4}',  # QTD-2024
                r'TTM[-/]\d{2}',  # TTM-24
                r'YTD[-/]\d{2}',  # YTD-24
                r'LTM[-/]\d{2}',  # LTM-24
                r'MTD[-/]\d{2}',  # MTD-24
                r'QTD[-/]\d{2}',  # QTD-24
                
                # Period indicators with fiscal years
                r'TTM\s+FY\d{2,4}',  # TTM FY24
                r'YTD\s+FY\d{2,4}',  # YTD FY24
                r'LTM\s+FY\d{2,4}',  # LTM FY24
                r'MTD\s+FY\d{2,4}',  # MTD FY24
                r'QTD\s+FY\d{2,4}',  # QTD FY24
                r'TTM\s+F\d{2,4}',  # TTM F24
                r'YTD\s+F\d{2,4}',  # YTD F24
                r'LTM\s+F\d{2,4}',  # LTM F24
                r'MTD\s+F\d{2,4}',  # MTD F24
                r'QTD\s+F\d{2,4}',  # QTD F24
                
                # Period indicators with fiscal years (alternative order)
                r'FY\d{2,4}\s+TTM',  # FY24 TTM
                r'FY\d{2,4}\s+YTD',  # FY24 YTD
                r'FY\d{2,4}\s+LTM',  # FY24 LTM
                r'FY\d{2,4}\s+MTD',  # FY24 MTD
                r'FY\d{2,4}\s+QTD',  # FY24 QTD
                r'F\d{2,4}\s+TTM',  # F24 TTM
                r'F\d{2,4}\s+YTD',  # F24 YTD
                r'F\d{2,4}\s+LTM',  # F24 LTM
                r'F\d{2,4}\s+MTD',  # F24 MTD
                r'F\d{2,4}\s+QTD',  # F24 QTD
            ],
            'quarter': [
                # Basic quarter patterns
                r'Q[1-4]\s?(?:20\d{2}|FY\d{2}|F\d{2})?',
                r'(?:20\d{2}|FY\d{2}|F\d{2})[-/]?Q[1-4]',
                r'Quarter\s?[1-4][-/]?\s?(?:20\d{2})?',
                r'Q[1-4]\s?(?:20\d{2}|FY\d{2}|F\d{2})?(?:\s+TTM)?',
                r'(?:20\d{2}|FY\d{2}|F\d{2})[-/]?Q[1-4](?:\s+TTM)?',
                r'Quarter\s?[1-4][-/]?\s?(?:20\d{2})?(?:\s+TTM)?',
                
                # Additional comprehensive quarter patterns
                r'Q[1-4]\s*\d{4}',  # Q1 2024
                r'Q[1-4]\s*\d{2}',  # Q1 24
                r'Q[1-4][-/]\d{4}',  # Q1-2024
                r'Q[1-4][-/]\d{2}',  # Q1-24
                r'Q[1-4][./]\d{4}',  # Q1.2024
                r'Q[1-4][./]\d{2}',  # Q1.24
                r'Q[1-4]\'\d{2}',  # Q2'25
                r'Q[1-4]\'\d{4}',  # Q2'2025
                r'Q[1-4]CY\d{2}',  # Q2CY25
                r'Q[1-4]CY\d{4}',  # Q2CY2025
                r'H[1-2]CY\d{2}',  # H1CY25
                r'H[1-2]CY\d{4}',  # H1CY2025
                r'Q[1-4]\s+of\s+\d{4}',  # Q1 of 2024
                r'Q[1-4]\s+of\s+\d{2}',  # Q1 of 24
                r'Quarter\s+[1-4]\s+\d{4}',  # Quarter 1 2024
                r'Quarter\s+[1-4]\s+\d{2}',  # Quarter 1 24
                r'Quarter\s+[1-4][-/]\d{4}',  # Quarter 1-2024
                r'Quarter\s+[1-4][-/]\d{2}',  # Quarter 1-24
                r'Q[1-4]\s*TTM',  # Q1 TTM
                r'Q[1-4]\s*YTD',  # Q1 YTD
                r'Q[1-4]\s*LTM',  # Q1 LTM
                r'Q[1-4]\s*MTD',  # Q1 MTD
                r'Q[1-4]\s*QTD',  # Q1 QTD
                r'Q[1-4]\s*YTD\s+\d{4}',  # Q1 YTD 2024
                r'Q[1-4]\s*LTM\s+\d{4}',  # Q1 LTM 2024
                r'Q[1-4]\s*TTM\s+\d{4}',  # Q1 TTM 2024
                r'Q[1-4]\s*MTD\s+\d{4}',  # Q1 MTD 2024
                r'Q[1-4]\s*QTD\s+\d{4}',  # Q1 QTD 2024
                
                # Quarter with fiscal year
                r'Q[1-4]\s*FY\d{2,4}',  # Q1 FY24
                r'Q[1-4]\s*F\d{2,4}',  # Q1 F24
                r'FY\d{2,4}\s*Q[1-4]',  # FY24 Q1
                r'F\d{2,4}\s*Q[1-4]',  # F24 Q1
                r'Q[1-4][-/]FY\d{2,4}',  # Q1-FY24
                r'Q[1-4][-/]F\d{2,4}',  # Q1-F24
                r'FY\d{2,4}[-/]Q[1-4]',  # FY24-Q1
                r'F\d{2,4}[-/]Q[1-4]',  # F24-Q1
                
                # Quarter with specific years
                r'Q[1-4]\s*20\d{2}',  # Q1 2024
                r'Q[1-4]\s*19\d{2}',  # Q1 1999
                r'Q[1-4]\s*2\d{3}',  # Q1 2000-2999
                r'Q[1-4]\s*1\d{3}',  # Q1 1000-1999
                
                # Quarter with periods
                r'Q[1-4]\s*Period\s+\d{4}',  # Q1 Period 2024
                r'Q[1-4]\s*Period\s+\d{2}',  # Q1 Period 24
                r'Period\s+Q[1-4]\s+\d{4}',  # Period Q1 2024
                r'Period\s+Q[1-4]\s+\d{2}',  # Period Q1 24
                
                # Quarter with trailing time indicators
                r'Q[1-4]\s*Ended\s+\d{4}',  # Q1 Ended 2024
                r'Q[1-4]\s*Ended\s+\d{2}',  # Q1 Ended 24
                r'Q[1-4]\s*End\s+\d{4}',  # Q1 End 2024
                r'Q[1-4]\s*End\s+\d{2}',  # Q1 End 24
                r'Q[1-4]\s*Closing\s+\d{4}',  # Q1 Closing 2024
                r'Q[1-4]\s*Closing\s+\d{2}',  # Q1 Closing 24
                
                # Quarter with period indicators (LTM, YTD, TTM)
                r'Q[1-4]\s+\d{4}\s+TTM',  # Q1 2024 TTM
                r'Q[1-4]\s+\d{2}\s+TTM',  # Q1 24 TTM
                r'Q[1-4]\s+\d{4}\s+YTD',  # Q1 2024 YTD
                r'Q[1-4]\s+\d{2}\s+YTD',  # Q1 24 YTD
                r'Q[1-4]\s+\d{4}\s+LTM',  # Q1 2024 LTM
                r'Q[1-4]\s+\d{2}\s+LTM',  # Q1 24 LTM
                r'Q[1-4]\s+\d{4}\s+MTD',  # Q1 2024 MTD
                r'Q[1-4]\s+\d{2}\s+MTD',  # Q1 24 MTD
                r'Q[1-4]\s+\d{4}\s+QTD',  # Q1 2024 QTD
                r'Q[1-4]\s+\d{2}\s+QTD',  # Q1 24 QTD
                
                # Quarter with period indicators (alternative order)
                r'Q[1-4]\s+TTM\s+\d{4}',  # Q1 TTM 2024
                r'Q[1-4]\s+TTM\s+\d{2}',  # Q1 TTM 24
                r'Q[1-4]\s+YTD\s+\d{4}',  # Q1 YTD 2024
                r'Q[1-4]\s+YTD\s+\d{2}',  # Q1 YTD 24
                r'Q[1-4]\s+LTM\s+\d{4}',  # Q1 LTM 2024
                r'Q[1-4]\s+LTM\s+\d{2}',  # Q1 LTM 24
                r'Q[1-4]\s+MTD\s+\d{4}',  # Q1 MTD 2024
                r'Q[1-4]\s+MTD\s+\d{2}',  # Q1 MTD 24
                r'Q[1-4]\s+QTD\s+\d{4}',  # Q1 QTD 2024
                r'Q[1-4]\s+QTD\s+\d{2}',  # Q1 QTD 24
                
                # Quarter with period indicators and separators
                r'Q[1-4][-/]\d{4}\s+TTM',  # Q1-2024 TTM
                r'Q[1-4][-/]\d{2}\s+TTM',  # Q1-24 TTM
                r'Q[1-4][-/]\d{4}\s+YTD',  # Q1-2024 YTD
                r'Q[1-4][-/]\d{2}\s+YTD',  # Q1-24 YTD
                r'Q[1-4][-/]\d{4}\s+LTM',  # Q1-2024 LTM
                r'Q[1-4][-/]\d{2}\s+LTM',  # Q1-24 LTM
                r'Q[1-4][-/]\d{4}\s+MTD',  # Q1-2024 MTD
                r'Q[1-4][-/]\d{2}\s+MTD',  # Q1-24 MTD
                r'Q[1-4][-/]\d{4}\s+QTD',  # Q1-2024 QTD
                r'Q[1-4][-/]\d{2}\s+QTD',  # Q1-24 QTD
            ],
            'year': [
                # Basic year patterns
                r'(?:FY|F)?20\d{2}',
                r'FY\d{2}',
                r'F\d{2}',
                r'20\d{2}[-/]\d{2}',
                
                # Additional comprehensive year patterns
                r'20\d{2}',  # 2024
                r'19\d{2}',  # 1999
                r'2\d{3}',   # 2000-2999
                r'1\d{3}',   # 1000-1999
                r'\d{4}',    # Any 4-digit year
                
                # Fiscal year patterns
                r'FY\d{2,4}',  # FY24, FY2024
                r'F\d{2,4}',   # F24, F2024
                r'FY\s*\d{2,4}',  # FY 24, FY 2024
                r'F\s*\d{2,4}',   # F 24, F 2024
                r'Fiscal\s+Year\s+\d{2,4}',  # Fiscal Year 24
                r'Fiscal\s+Year\s+\d{4}',  # Fiscal Year 2024
                r'Fiscal\s+Year\s+\d{2}',  # Fiscal Year 24
                r'FY\s+Ended\s+\d{2,4}',  # FY Ended 24
                r'FY\s+Ended\s+\d{4}',  # FY Ended 2024
                r'FY\s+End\s+\d{2,4}',  # FY End 24
                r'FY\s+End\s+\d{4}',  # FY End 2024
                r'FY\s+Closing\s+\d{2,4}',  # FY Closing 24
                r'FY\s+Closing\s+\d{4}',  # FY Closing 2024
            
                
                # Year ranges
                r'20\d{2}[-/]20\d{2}',  # 2023-2024
                r'20\d{2}[-/]\d{2}',  # 2023-24
                r'19\d{2}[-/]20\d{2}',  # 1999-2024
                r'19\d{2}[-/]\d{2}',  # 1999-24
                
                # Year with trailing indicators
                r'20\d{2}\s+Ended',  # 2024 Ended
                r'20\d{2}\s+End',  # 2024 End
                r'20\d{2}\s+Closing',  # 2024 Closing
                r'20\d{2}\s+Period',  # 2024 Period
                r'20\d{2}\s+Results',  # 2024 Results
                r'20\d{2}\s+Report',  # 2024 Report
                r'20\d{2}\s+Statement',  # 2024 Statement
                r'20\d{2}\s+Summary',  # 2024 Summary
                
                # Year with period indicators (LTM, YTD, TTM)
                r'20\d{2}\s+TTM',  # 2024 TTM
                r'20\d{2}\s+YTD',  # 2024 YTD
                r'20\d{2}\s+LTM',  # 2024 LTM
                r'20\d{2}\s+MTD',  # 2024 MTD
                r'20\d{2}\s+QTD',  # 2024 QTD
                r'19\d{2}\s+TTM',  # 1999 TTM
                r'19\d{2}\s+YTD',  # 1999 YTD
                r'19\d{2}\s+LTM',  # 1999 LTM
                r'19\d{2}\s+MTD',  # 1999 MTD
                r'19\d{2}\s+QTD',  # 1999 QTD
                
                # Year with period indicators (alternative order)
                r'TTM\s+20\d{2}',  # TTM 2024
                r'YTD\s+20\d{2}',  # YTD 2024
                r'LTM\s+20\d{2}',  # LTM 2024
                r'MTD\s+20\d{2}',  # MTD 2024
                r'QTD\s+20\d{2}',  # QTD 2024
                r'TTM\s+19\d{2}',  # TTM 1999
                r'YTD\s+19\d{2}',  # YTD 1999
                r'LTM\s+19\d{2}',  # LTM 1999
                r'MTD\s+19\d{2}',  # MTD 1999
                r'QTD\s+19\d{2}',  # QTD 1999
                
                # Year with period indicators and separators
                r'20\d{2}[-/]TTM',  # 2024-TTM
                r'20\d{2}[-/]YTD',  # 2024-YTD
                r'20\d{2}[-/]LTM',  # 2024-LTM
                r'20\d{2}[-/]MTD',  # 2024-MTD
                r'20\d{2}[-/]QTD',  # 2024-QTD
                r'19\d{2}[-/]TTM',  # 1999-TTM
                r'19\d{2}[-/]YTD',  # 1999-YTD
                r'19\d{2}[-/]LTM',  # 1999-LTM
                r'19\d{2}[-/]MTD',  # 1999-MTD
                r'19\d{2}[-/]QTD',  # 1999-QTD
            ],
            'month': [
                # Basic month patterns
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s?(?:20\d{2})?",
                
                # Additional comprehensive month patterns
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{4}",  # Jan 2024
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{2}",  # Jan 24
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*[-/]\d{4}",  # Jan-2024
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*[-/]\d{2}",  # Jan-24
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*[./]\d{4}",  # Jan.2024
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*[./]\d{2}",  # Jan.24
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*'?\d{4}",  # Jan'2024
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*'?\d{2}",  # Jan'24
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\d{4}",  # Jan2024
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\d{2}",  # Jan24
                
                # Month with TTM, YTD, LTM indicators
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+TTM",  # Jan TTM
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+YTD",  # Jan YTD
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+LTM",  # Jan LTM
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+MTD",  # Jan MTD
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+QTD",  # Jan QTD
                
                # Month only (without year)
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*$",  # Jan (standalone)
            ],
            'date': [
                # Basic date patterns
                r'\d{1,2}[/-]\d{1,2}[/-](?:20)?\d{2,4}',
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s?\d{1,2},?\s?(?:20)?\d{2,4}',
                r'\d{1,2}\s?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*,?\s?(?:20)?\d{2,4}',
                
                # Additional comprehensive date patterns
                r'\d{1,2}/\d{1,2}/\d{4}',  # 01/01/2024
                r'\d{1,2}/\d{1,2}/\d{2}',  # 01/01/24
                r'\d{2}/\d{2}/\d{4}',  # 01/01/2024 (2 digits)
                r'\d{2}/\d{2}/\d{2}',  # 01/01/24 (2 digits)
                r'\d{1,2}-\d{1,2}-\d{4}',  # 01-01-2024
                r'\d{1,2}-\d{1,2}-\d{2}',  # 01-01-24
                r'\d{2}-\d{2}-\d{4}',  # 01-01-2024 (2 digits)
                r'\d{2}-\d{2}-\d{2}',  # 01-01-24 (2 digits)
                r'\d{1,2}\.\d{1,2}\.\d{4}',  # 01.01.2024
                r'\d{1,2}\.\d{1,2}\.\d{2}',  # 01.01.24
                r'\d{2}\.\d{2}\.\d{4}',  # 01.01.2024 (2 digits)
                r'\d{2}\.\d{2}\.\d{2}',  # 01.01.24 (2 digits)
                
                # ISO date formats
                r'\d{4}/\d{1,2}/\d{1,2}',  # 2024/01/01
                r'\d{4}-\d{1,2}-\d{1,2}',  # 2024-01-01
                r'\d{4}\.\d{1,2}\.\d{1,2}',  # 2024.01.01
                
                # Space separated dates
                r'\d{1,2}\s+\d{1,2}\s+\d{4}',  # 01 01 2024
                r'\d{1,2}\s+\d{1,2}\s+\d{2}',  # 01 01 24
                r'\d{4}\s+\d{1,2}\s+\d{1,2}',  # 2024 01 01
                
                # Month name date formats
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{1,2},?\s+\d{4}',  # Jan 1, 2024
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{1,2},?\s+\d{2}',  # Jan 1, 24
                r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*,?\s+\d{4}',  # 1 Jan 2024
                r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*,?\s+\d{2}',  # 1 Jan 24
                
                # Ordinal date formats
                r'\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{4}',  # 1st Jan 2024
                r'\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{2}',  # 1st Jan 24
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{1,2}(?:st|nd|rd|th),?\s+\d{4}',  # Jan 1st, 2024
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{1,2}(?:st|nd|rd|th),?\s+\d{2}',  # Jan 1st, 24
                
                # "of" date formats
                r'\d{1,2}\s+of\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{4}',  # 1 of Jan 2024
                r'\d{1,2}\s+of\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*\s+\d{2}',  # 1 of Jan 24
                
                # DD-MMM-YY and DD-MMM-YYYY formats
                r'\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{2}',  # 01-Jan-24
                r'\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{4}',  # 01-Jan-2024
                r'\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{2}',  # 01-Jan-24 (2 digits)
                r'\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{4}',  # 01-Jan-2024 (2 digits)
                
                # MMM-DD-YY and MMM-DD-YYYY formats
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{1,2}-\d{2}',  # Jan-01-24
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{1,2}-\d{4}',  # Jan-01-2024
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{2}-\d{2}',  # Jan-01-24 (2 digits)
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Juin|Déc|Fév|Mars|Avr|Mai|Juil|Août|Sept)[a-z]*-\d{2}-\d{4}',  # Jan-01-2024 (2 digits)
            ]
        }

        period_info = {
            'period_indicator': None,
            'quarter': None,
            'year': None,
            'fiscal_year': False,
            'date': None
        }

        def extract_from_text(text):
            text = text.strip()
            for key, patterns_list in patterns.items():
                for pattern in patterns_list:
                    match = re.search(pattern, text, re.IGNORECASE)
                    if match:
                        matched_text = match.group()
                        if key == 'year' and 'FY' in matched_text.upper():
                            period_info['fiscal_year'] = True
                            year_match = re.search(r'FY(\d{2})', matched_text.upper())
                            if year_match:
                                period_info[key] = f"20{year_match.group(1)}"
                            else:
                                period_info[key] = matched_text
                        else:
                            period_info[key] = matched_text

        extract_from_text(str(df.columns[col_idx]))
        if row_idx is not None and len(df) > row_idx:
            extract_from_text(str(df.iloc[row_idx].iloc[0]))

        period_parts = []
        if period_info['period_indicator']:
            period_parts.append(period_info['period_indicator'])
        if period_info['quarter']:
            period_parts.append(period_info['quarter'])
        if period_info['year']:
            period_parts.append(period_info['year'])
        if period_info['date']:
            period_parts.append(period_info['date'])

        regex_period = period_parts[0] if period_parts else ""        
        print(f"Period Parts from function extract_period_info : {period_parts}")
        print(f"Extracted period info from column {col_idx}, row {row_idx}: {regex_period}")
        return regex_period if regex_period else ""

    except Exception as e:
        print(f"Error extracting period info: {str(e)}")
        return ""

def get_date_from_column_header(df: pd.DataFrame, col_idx: int, target_date: str = None) -> Optional[str]:
    """
    Extract date from column header using regex only.
    """
    # Original regex processing
    def translate_french_date(date_str: str) -> str:
        for french, english in FRENCH_MONTHS.items():
            date_str = re.sub(rf'\b{french}\b', english, date_str, flags=re.IGNORECASE)
        return date_str

    print("\nDEBUG - Column Header Date Extraction:")
    print(f"Column Index: {col_idx}")
    
    # Get column header and translate French months
    col_header = df.columns[col_idx] if col_idx < len(df.columns) else 'Invalid col_idx'
    print(f"DEBUG: Raw column header: '{col_header}' (type: {type(col_header)})")
    if isinstance(col_header, str):
        col_header = translate_french_date(col_header)
        print(f"DEBUG: After French translation: '{col_header}'")
    
    # Parse target date components if provided (for comparison)
    target_month = None
    target_year = None
    if target_date:
        print(f"Target date for comparison: {target_date}")
        target_month_match = re.search(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*', 
                                      target_date, re.IGNORECASE)
        if target_month_match:
            target_month = target_month_match.group(0).lower()[:3]  # First 3 chars for comparison
            
        target_year_match = re.search(r'\b(20\d{2})\b', target_date)
        if target_year_match:
            target_year = target_year_match.group(1)
            
        print(f"Target date components - Month: {target_month}, Year: {target_year}")
    
    # Enhanced date patterns for financial PDFs
    month_day_patterns = [
        # Month Day formats - comprehensive coverage
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\b',
        r'\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b',
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b',
        
        # Month-Day with separators
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{1,2}\b',
        r'\b\d{1,2}[-/](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b',
        
        # Additional month-day formats
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{2}\b',
        r'\b\d{2}[-/](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}\b',
        r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b',
        
        # Ordinal day formats
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b',
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b',
        
        # "of" format
        # r'\b\d{1,2}\s+of\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b',
        # r'\b\d{1,2}\s+of\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b',
        
        # Month only (for partial matching)
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b',
        
    ]

    month_year_patterns = [
        # Month Year formats - comprehensive coverage
        r'\b(?:Jan(?:uary)?|Feb(?:uary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b',
        r'\b(?:Jan(?:uary)?|Feb(?:uary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b',
        
        # Month'YY and Month'YYYY formats
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\'?\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\'?\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\d{4}\b',
        
        # Numeric formats MM-YYYY and MM-YY
        r'\b\d{1,2}/\d{4}\b',
        r'\b\d{4}/\d{1,2}\b',
        
        # Quarter formats
        r'\bQ[1-4][-/ ]?\d{4}\b',
        r'\bQ[1-4][-/ ]?20\d{2}\b',
        r'\bQ[1-4][-/ ]?\d{2}\b',
        r'\bQ[1-4][-/ ]?19\d{2}\b',
        r'\bQuarter\s?[1-4][-/ ]?\d{4}\b',
        r'\bQuarter\s?[1-4][-/ ]?\d{2}\b',
        
        # Fiscal year formats
        r'\bFY\d{2,4}\b',
        r'\bF\d{2,4}\b',
        r'\bFY\s*\d{2,4}\b',
        r'\bFiscal\s+Year\s+\d{2,4}\b',
        r'\bFiscal\s+Year\s+\d{2}\b',
        
        # Year only formats
        r'\b(20\d{2})\b',
        r'\b(19\d{2})\b',
        r'\b(2\d{3})\b',
        r'\b(1\d{3})\b',
        
        # Month only formats
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b',

    ]

    complete_date_patterns = [
        # Full date with comma - comprehensive coverage
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\s*,\s*\d{4}\b',
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\s*,\s*\d{2}\b',
        
        # Full date without comma
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\s+\d{4}\b',
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\s+\d{2}\b',
        
        # Day Month Year
        r'\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b',
        r'\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b',
        r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b',
        r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2}\b',
        
        # Ordinal day formats
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b',
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b',
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b',
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2}\b',
        
        # Numeric formats - DD/MM/YYYY and MM/DD/YYYY
        r'\b\d{1,2}/\d{1,2}/\d{4}\b',
        r'\b\d{1,2}/\d{1,2}/\d{2}\b',
        r'\b\d{2}/\d{2}/\d{4}\b',
        r'\b\d{2}/\d{2}/\d{2}\b',
        
        # Dash separated formats
        r'\b\d{1,2}-\d{1,2}-\d{4}\b',
        r'\b\d{1,2}-\d{1,2}-\d{2}\b',
        r'\b\d{2}-\d{2}-\d{4}\b',
        r'\b\d{2}-\d{2}-\d{2}\b',
        
        # Dot separated formats
        r'\b\d{1,2}\.\d{1,2}\.\d{4}\b',
        r'\b\d{1,2}\.\d{1,2}\.\d{2}\b',
        r'\b\d{2}\.\d{2}\.\d{4}\b',
        r'\b\d{2}\.\d{2}\.\d{2}\b',
        
        # ISO formats - YYYY/MM/DD and YYYY-MM-DD
        r'\b\d{4}/\d{1,2}/\d{1,2}\b',
        r'\b\d{4}-\d{1,2}-\d{1,2}\b',
        r'\b\d{4}\.\d{1,2}\.\d{1,2}\b',
        
        # Space separated formats
        r'\b\d{1,2}\s+\d{1,2}\s+\d{4}\b',
        r'\b\d{1,2}\s+\d{1,2}\s+\d{2}\b',
        r'\b\d{4}\s+\d{1,2}\s+\d{1,2}\b',
        
        # DD-MMM-YY and DD-MMM-YYYY formats
        r'\b\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}\b',
        r'\b\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{4}\b',
        r'\b\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}\b',
        r'\b\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{4}\b',
        
        # MMM-DD-YY and MMM-DD-YYYY formats
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{1,2}-\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{1,2}-\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}-\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}-\d{4}\b',
        
        # Month name with separators
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{1,2}[-/]\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{1,2}[-/]\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{2}[-/]\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{2}[-/]\d{2}\b',
    ]

    year_patterns = [
        # Year formats - comprehensive coverage
        r'\b(20\d{2})\b',
        r'\b(19\d{2})\b',
        r'\b(2\d{3})\b',
        r'\b(1\d{3})\b',
        
        # Fiscal year formats
        r'\bFY\d{2,4}\b',
        r'\bF\d{2,4}\b',
        r'\bFY\s*\d{2,4}\b',
        r'\bFiscal\s+Year\s+\d{2,4}\b',
        r'\bFiscal\s+Year\s+\d{2}\b',
        
        # Quarter formats
        r'\bQ[1-4]\s*\d{4}\b',
        r'\bQ[1-4]\s*\d{2}\b',
        r'\bQ[1-4][-/]\d{4}\b',
        r'\bQ[1-4][-/]\d{2}\b',
        r'\bQuarter\s?[1-4]\s*\d{4}\b',
        r'\bQuarter\s?[1-4]\s*\d{2}\b',
        
        # Week formats
        r'\bW\d{1,2}\s*\d{4}\b',
        r'\bWeek\s+\d{1,2}\s+\d{4}\b',
        r'\bW\d{1,2}-\d{4}\b',
    ]
    
    def clean_date(matched_date: str) -> str:
        """Clean and standardize matched date string"""
        print(f"Cleaning date: {matched_date}")
        cleaned = matched_date.strip()
        
        # Remove multiple year occurrences
        years = re.findall(r'\b20\d{2}\b', cleaned)
        if len(years) > 1:
            # Keep only first year occurrence
            for year in years[1:]:
                cleaned = cleaned.replace(year, '').strip()
                
        # Remove extra spaces
        cleaned = re.sub(r'\s+', ' ', cleaned)
        
        # Remove trailing commas
        cleaned = cleaned.rstrip(',')
        
        return cleaned
    
    # First check for complete date in column header
    if isinstance(col_header, str):
        for i, pattern in enumerate(complete_date_patterns):
            match = re.search(pattern, str(col_header), re.IGNORECASE)
            if match:
                date = clean_date(match.group(0))
                
                # If we have target date and a year is present, check for match
                if target_date and target_year and re.search(r'\b20\d{2}\b', date):
                    # Extract year from date
                    date_year_match = re.search(r'\b(20\d{2})\b', date)
                    if date_year_match and date_year_match.group(1) != target_year:
                        # print(f"Year doesn't match: {date_year_match.group(1)} vs {target_year}")
                        return None  # Years don't match, skip this column
                
                return date
            else:
                continue
    if isinstance(col_header, str):
        for i, pattern in enumerate(month_year_patterns):
            match = re.search(pattern, str(col_header), re.IGNORECASE)
            if match:
                date = clean_date(match.group(0))
                return date
            else:
                continue
    # If no complete date found, look for month/day and year separately
    # Check for month/day in headers and first few rows
    month_day = None
    year = None
    
    # First check column header for month/day
    if isinstance(col_header, str):
        for pattern in month_day_patterns:
            match = re.search(pattern, str(col_header), re.IGNORECASE)
            if match:
                month_day = match.group(0).strip()
                # print(f"Found month/day in column header: {month_day}")
                break
    
    # If no month/day in header, check first few rows
    # If no month/day in header, check first few rows
    if not month_day:
        max_rows = min(5, len(df))  # Check more rows for dates
        for i in range(max_rows):
            try:
                value = str(df.iloc[i, col_idx]).strip().replace('\n', ' ')
                if value and value.lower() != 'nan':
                    # print(f"DEBUG: Checking row {i} for month/day: '{value}'")
                    
                    # First try to find complete dates in row data
                    for pattern in complete_date_patterns:
                        match = re.search(pattern, value, re.IGNORECASE)
                        if match:
                            complete_date = clean_date(match.group(0))
                            # print(f"Found complete date in row {i}: {complete_date}")
                            return complete_date
                    
                    # If no complete date, look for month-year patterns FIRST
                    for pattern in month_year_patterns:
                        match = re.search(pattern, value, re.IGNORECASE)
                        if match:
                            month_year_date = clean_date(match.group(0))
                            # print(f"Found month-year pattern in row {i}: {month_year_date}")
                            return month_year_date  
                    # If no month-year pattern, look for month/day patterns
                    for pattern in month_day_patterns:
                        match = re.search(pattern, value, re.IGNORECASE)
                        if match:
                            month_day = match.group(0).strip()
                            # print(f"Found month/day in row {i}: {month_day}")
                            break
                    if month_day:
                        # print(f"Found month_day: {month_day}")
                        break
            except IndexError:
                break
    
    # Now look for year - first in column header
    if isinstance(col_header, str):
        for pattern in year_patterns:
            match = re.search(pattern, str(col_header), re.IGNORECASE)
            if match:
                year = match.group(0).strip()
                # print(f"Found year in column header: {year}")
                break
    
    # If no year in header, check first few rows
    if not year:
        max_rows = min(5, len(df))  # Check more rows for year
        for i in range(max_rows):
            try:
                value = str(df.iloc[i, col_idx]).strip().replace('\n', ' ')
                if value and value.lower() != 'nan':
                    for pattern in year_patterns:
                        match = re.search(pattern, value, re.IGNORECASE)
                        if match:
                            year = match.group(0).strip()
                            # print(f"Found year in row {i}, column {col_idx}: {year}")
                            break
                    if year:
                        break
            except IndexError:
                break
        
    
    # If still no year found, use target year if available
    if not year and target_year:
        year = target_year
        # print(f"Using target year: {year}")
    
    # Now combine month/day and year if both found
    if month_day and year:
        complete_date = f"{month_day} {year}"
        # print(f"Assembled complete date: {complete_date}")
        
        # If we have target date, verify month matches
        if target_month:
            month_match = re.search(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*', 
                                    month_day, re.IGNORECASE)
            if month_match:
                extracted_month = month_match.group(0).lower()[:3]
                if extracted_month != target_month:
                    # print(f"Month doesn't match: {extracted_month} vs {target_month}")
                    return None  # Months don't match, skip this column
        
        return complete_date
    
    # If we have month/day but no year, and target_year is available
    elif month_day and target_year:
        complete_date = f"{month_day} {target_year}"
        # print(f"Using month/day with target year: {complete_date}")
        
        # Check if month matches
        if target_month:
            month_match = re.search(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*', 
                                    month_day, re.IGNORECASE)
            if month_match:
                extracted_month = month_match.group(0).lower()[:3]
                if extracted_month != target_month:
                    # print(f"Month doesn't match: {extracted_month} vs {target_month}")
                    return None
                    
        return complete_date
    
    # If we only have month/day
    elif month_day:
        # print(f"Only found partial date (month/day): {month_day}")
        
        # Check if month matches target
        if target_month:
            month_match = re.search(r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*', 
                                    month_day, re.IGNORECASE)
            if month_match:
                extracted_month = month_match.group(0).lower()[:3]
                if extracted_month != target_month:
                    # print(f"Month doesn't match: {extracted_month} vs {target_month}")
                    return None
                    
        return month_day
    
    print("No date found in column")
    return None

def extract_date_from_page_text(page_text: str, target_date: str = None) -> Optional[str]:
    """
    Fallback function to extract date from page text when column headers don't contain dates.
    This function searches through the entire page text for date patterns.
    
    Args:
        page_text (str): The text content of the page
        target_date (str): Optional target date to match against
        
    Returns:
        Optional[str]: Extracted date string or None if no date found
    """
    if not page_text or not page_text.strip():
        return None
        
    print(f"\nDEBUG - Fallback Date Extraction from Page Text:")
    print(f"Page text length: {len(page_text)} characters")
    
    # French month translations
    def translate_french_date(date_str: str) -> str:
        for french, english in FRENCH_MONTHS.items():
            date_str = re.sub(rf'\b{french}\b', english, date_str, flags=re.IGNORECASE)
        return date_str
    
    # Translate French months in page text
    translated_text = translate_french_date(page_text)
    
    # Enhanced date patterns for page text search
    date_patterns = [
    # Full date patterns
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b',
        r'\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b',
        r'\b\d{1,2}/\d{1,2}/\d{4}\b',
        r'\b\d{1,2}-\d{1,2}-\d{4}\b',
        r'\b\d{1,2}\.\d{1,2}\.\d{4}\b',
        r'\b\d{4}/\d{1,2}/\d{1,2}\b',
        r'\b\d{4}-\d{1,2}-\d{1,2}\b',
        r'\b\d{4}\.\d{1,2}\.\d{1,2}\b',
        
        # Month-Year patterns
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b',
        r'\b\d{1,2}/\d{4}\b',
        r'\b\d{1,2}-\d{4}\b',
        r'\b\d{1,2}\.\d{4}\b',
        
        # Quarter patterns
        r'\bQ[1-4]/\d{4}\b',
        r'\bQ[1-4]\s+\d{4}\b',
        r'\bQ[1-4][-/ ]?\d{4}\b',
        
        # Fiscal year patterns
        r'\bFY\d{2,4}\b',
        r'\bF\d{2,4}\b',
        
        # Month'YY format
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\'?\d{2}\b',
        
        # Year only
        r'\b(20\d{2})\b',
        r'\b(19\d{2})\b',
        r'\b(2\d{3})\b',
        r'\b(1\d{3})\b',
        
        # Additional comprehensive patterns
        r'\b\d{1,2}/\d{1,2}/\d{2}\b',  # DD/MM/YY format
        r'\b\d{2}/\d{2}/\d{2}\b',      # DD/MM/YY (2 digits)
        r'\b\d{1,2}-\d{1,2}-\d{2}\b',  # DD-MM-YY format
        r'\b\d{2}-\d{2}-\d{2}\b',      # DD-MM-YY (2 digits)
        r'\b\d{1,2}\.\d{1,2}\.\d{2}\b', # DD.MM.YY format
        r'\b\d{2}\.\d{2}\.\d{2}\b',    # DD.MM.YY (2 digits)
        
        # Month'YYYY format
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\'?\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\d{4}\b',
        
        # Additional month-year patterns
        r'\b(?:Jan(?:uary)?|Feb(?:uary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b',
        
        # Additional quarter patterns
        r'\bQ[1-4][-/ ]?\d{2}\b',
        r'\bQ[1-4][-/ ]?20\d{2}\b',
        r'\bQ[1-4][-/ ]?19\d{2}\b',
        r'\bQuarter\s?[1-4][-/ ]?\d{4}\b',
        r'\bQuarter\s?[1-4][-/ ]?\d{2}\b',
        
        # Additional fiscal year patterns
        r'\bFY\s*\d{2,4}\b',
        r'\bFiscal\s+Year\s+\d{2,4}\b',
        r'\bFiscal\s+Year\s+\d{2}\b',
        
        # Additional numeric month/year formats
        r'\b\d{1,2}/\d{4}\b',
        r'\b\d{4}/\d{1,2}\b',
        
        
        # Month only
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b',
        # r'\b(0?[1-9]|1[0-2])\b',
        
        # DD-MMM-YY and DD-MMM-YYYY formats
        r'\b\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}\b',
        r'\b\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{4}\b',
        r'\b\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}\b',
        r'\b\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{4}\b',
        
        # MMM-DD-YY and MMM-DD-YYYY formats
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{1,2}-\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{1,2}-\d{4}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}-\d{2}\b',
        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*-\d{2}-\d{4}\b',
        
        # Ordinal day formats
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b',
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b',
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b',
        r'\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2}\b',
        
        r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{2}\b',
        
        # Space separated formats
        r'\b\d{1,2}\s+\d{1,2}\s+\d{4}\b',
        r'\b\d{1,2}\s+\d{1,2}\s+\d{2}\b',
        r'\b\d{4}\s+\d{1,2}\s+\d{1,2}\b',
    ]
    
    found_dates = []
    
    # Search for all date patterns in the page text
    for pattern in date_patterns:
        matches = re.findall(pattern, translated_text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                # Handle groups in regex
                date_str = ''.join(match)
            else:
                date_str = match
                
            if date_str and date_str not in found_dates:
                found_dates.append(date_str)
    
    if not found_dates:
        # print("No dates found in page text")
        return None
    
    # If target date is provided, try to find the best match
    if target_date:
        # print(f"Looking for best match with target date: {target_date}")
        
        # Extract target year
        target_year_match = re.search(r'\b(20\d{2})\b', target_date)
        target_year = target_year_match.group(1) if target_year_match else None
        
        if target_year:
            # Prioritize dates with matching year
            year_matches = [date for date in found_dates if target_year in date]
            if year_matches:
                # Return the first match with the target year
                return year_matches[0]
        
        # If no year match, try to match the full target date
        for date in found_dates:
            if target_date.lower() in date.lower() or date.lower() in target_date.lower():
                # print(f"Found partial match: {date} for target {target_date}")
                return date
    
    # Return the first found date if no target matching
    return found_dates[0]
def get_best_match_for_date(results, target_date):
    """
    Select the best match for a target date from multiple results.
    This ensures we get the exact year/date match when available.
    """
    if not target_date or not results:
        return results  # No filtering needed
    
    # Extract target year
    target_year_match = re.search(r'\b(20\d{2})\b', target_date)
    target_year = target_year_match.group(1) if target_year_match else None
    
    if not target_year:
        return results  # Can't filter by year
        
    print(f"Finding best match for target year: {target_year}")
    
    # Group results by term
    term_groups = {}
    for result in results:
        term = result.label
        if term not in term_groups:
            term_groups[term] = []
        term_groups[term].append(result)
    
    # For each term, select the result with the matching year
    best_results = []
    for term, term_results in term_groups.items():
        print(f"Processing {len(term_results)} results for term: {term}")
        
        # Find results matching target year
        year_matching_results = []
        for result in term_results:
            result_date = result.date
            if not result_date:
                continue
                
            result_year_match = re.search(r'\b(20\d{2})\b', result_date)
            if result_year_match and result_year_match.group(1) == target_year:
                print(f"Found year match: {result_date} for term {term}")
                year_matching_results.append(result)
        
        # If we found year matches, use only those
        if year_matching_results:
            print(f"Using {len(year_matching_results)} year-specific matches for {term}")
            # Sort by confidence and take the best one
            year_matching_results.sort(key=lambda x: x.confidence, reverse=True)
            best_results.append(year_matching_results[0])
        else:
            # No year matches, just take the highest confidence result
            term_results.sort(key=lambda x: x.confidence, reverse=True)
            best_results.append(term_results[0])
    
    return best_results

def detect_value_scale(text: str, value: float, term: str) -> str:
    """
    Detect scale based on explicit mentions of 'million', 'thousand', or 'billion'.
    Step 1: Check if a scale word is near the value.
    Step 2: If not, check if any scale word is present anywhere on the page.
    Step 3: If none are found, fallback to counting values in the document.
    """
    def find_scale_near_value(text: str, value: float) -> str:
        """Search for scale keywords near the numeric value in the text."""
        value_str = f"{value:,.0f}"  # Format with commas
        value_pattern = re.escape(value_str)

        # Look for patterns like "1,000 million" or "in million"
        pattern = rf"({value_pattern})\s*(million|thousand|billion)|in\s*(million|thousand|billion)"
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            scale = match.group(2) or match.group(3)  # Match either pattern
            print(f"Found scale '{scale}' near value '{value}' in text.")
            return scale.lower()
        return ""

    def find_scale_anywhere(text: str) -> str:
        """Look for any of the scale words in the full text."""
        match = re.search(r"\b(million|thousand|billion)\b", text, re.IGNORECASE)
        if match:
            scale = match.group(1).lower()
            print(f"Found scale '{scale}' somewhere in the document text.")
            return scale
        return ""

    def infer_scale_from_document_numbers(text: str) -> str:
        """Guess the most common scale from numbers in the document."""
        numbers = [float(num.replace(',', '')) for num in re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b', text)]
        scale_counts = {'billion': 0, 'million': 0, 'thousand': 0}
        for num in numbers:
            if num >= 1_000_000_000:
                scale_counts['billion'] += 1
            elif num >= 1_000_000:
                scale_counts['million'] += 1
            elif num >= 1_000:
                scale_counts['thousand'] += 1
        if max(scale_counts.values()) == 0:
            return ""
        inferred = max(scale_counts, key=scale_counts.get)
        print(f"No explicit scale found. Inferred scale from document numbers: {inferred}")
        return inferred

    # --------- BEGIN DETECTION LOGIC ---------
    print(f"\n Detecting scale for term: '{term}' with value: {value}")

    # Step 1: Check for scale keywords near the value
    scale = find_scale_near_value(text, value)
    if scale:
        return scale

    # Step 2: Check anywhere in the page/document text
    scale = find_scale_anywhere(text)
    if scale:
        return scale

    # Step 3: Fallback - infer from all document numbers
    inferred_scale = infer_scale_from_document_numbers(text)
    if inferred_scale:
        return inferred_scale

    print("No scale found near value or in text. Returning empty string.")
    return ""

def determine_value_scale(text_context, value_position, term, document_scales, page_text="", page_num=0, full_pdf_text=""):
    """
    Determine value scale using regex with fallback to entire PDF.
    """
    print(f"\n[DET-1] --- Scale Detection for term: {term} ---")
    print(f"[DET-2] Document scales: {document_scales}")
    
    # Initialize regex_scale before any logic
    regex_scale = ""
    
    # Step 1: Check nearby context
    nearby_scale = extract_nearby_scale(text_context, value_position)
    if nearby_scale:
        print(f"[DET-3] Using nearby scale for {term}: {nearby_scale}")
        regex_scale = nearby_scale
        return regex_scale
    
    # Step 2: Check term-specific scales
    term_lower = term.lower()
    keyword_found = False
    for keyword in term_lower.split():
        if keyword in document_scales and len(keyword) > 3:
            print(f"[DET-4] Using term-specific scale for {term}: {document_scales[keyword]}")
            regex_scale = document_scales[keyword]
            keyword_found = True
            break
    
    if keyword_found:
        return regex_scale
        
    # Step 3: Check category-based scales
    term_categories = {
        "shares": ["share", "shares", "outstanding", "stock", "eps"],
        "percentage": ["percent", "percentage", "%", "ratio", "margin"],
        "headcount": ["employees", "headcount", "workforce", "staff"],
        "financial": ["revenue", "income", "profit", "sales", "ebitda", "asset", "debt", "cash"]
    }
    
    category_found = False
    for category, keywords in term_categories.items():
        if any(keyword in term_lower for keyword in keywords):
            print(f"[DET-5] Term {term} matches category {category}")
            for keyword in keywords:
                if keyword in document_scales:
                    print(f"[DET-6] Using category-specific scale for {term}: {document_scales[keyword]}")
                    regex_scale = document_scales[keyword]
                    category_found = True
                    break
            if category_found:
                break
    
    if category_found:
        return regex_scale
        
    # Step 4: Check current page
    if page_text:
        print(f"[DET-7] No specific scale found nearby or for term. Scanning page {page_num}.")
        page_scale = find_scale_anywhere_on_page(page_text)
        if page_scale:
            print(f"[DET-8] Found scale '{page_scale}' on page {page_num}. Using it as fallback.")
            regex_scale = page_scale
            return regex_scale
    
    # Step 5: NEW - Check entire PDF text if provided
    if full_pdf_text:
        print("[DET-9] No scale found on current page. Scanning entire document.")
        doc_scale = find_scale_anywhere_on_page(full_pdf_text)
        if doc_scale:
            print(f"[DET-10] Found scale '{doc_scale}' in document. Using as final fallback.")
            regex_scale = doc_scale
            return regex_scale
    
    # Step 6: Use document default scale if available
    if document_scales and 'default' in document_scales:
        print(f"[DET-11] Using document default scale: {document_scales['default']}")
        regex_scale = document_scales['default']
        return regex_scale
    
    print("[DET-12] No scale found anywhere. Returning empty string.")
    return regex_scale

def extract_nearby_scale(text, position):
    """Extract scale indicator near a specific position in text"""
    # Common scale indicators
    scale_patterns = [
        # Full words
        r'(thousands?)\b',
        r'(millions?)\b',
        r'(billions?)\b',
        # Abbreviations
        r'(?:\s|\(|\[)([Kk])(?:\s|\)|\]|$)',
        r'(?:\s|\(|\[)([Mm])(?:\s|\)|\]|$)',
        # r'(?:\s|\(|\[)([Bb])(?:\s|\)|\]|$)',
        # Special notations
        r"('000)",
        r"(000s?)",
        r'\(in thousands?\)',
        r'\(in millions?\)',
        r'\(in billions?\)'
    ]
    
    # Check nearby text (100 chars before and after instead of 50)
    start = max(0, position - 100)
    end = min(len(text), position + 100)
    nearby_text = text[start:end]
    
    # Debug print to see what's being checked
    print(f"[NEAR-1] Checking nearby text for scale: {nearby_text}")
    
    for pattern in scale_patterns:
        match = re.search(pattern, nearby_text, re.IGNORECASE)
        if match:
            scale = match.group(0).strip()
            print(f"[NEAR-2] Found nearby scale: {scale}")
            return scale
            
    # If no direct match found, check for more general indicators
    more_general = [
        r'in\s+(thousands?|millions?|billions?)',
        r'expressed\s+in\s+(thousands?|millions?|billions?)',
        # r'\(([KkMmBb])\)',
        r'\$\s*(000|M|MM|B)'
    ]
    
    for pattern in more_general:
        match = re.search(pattern, nearby_text, re.IGNORECASE)
        if match:
            scale = match.group(0).strip()
            print(f"[NEAR-3] Found general nearby scale: {scale}")
            return scale
    
    print("[NEAR-4] No nearby scale found")
    return ""

def find_scale_anywhere_on_page(text: str) -> str:
    """Look for the first occurrence of any scale word/abbreviation in the page text."""
    scale_patterns = [
        # Full words first for clarity
        r'\b(thousands?)\b', 
        r'\b(millions?)\b', 
        r'\b(billions?)\b',
        # Phrases
        r'in\s+(thousands?|millions?|billions?)',
        r'expressed\s+in\s+(thousands?|millions?|billions?)',
        r'\(in\s+(thousands?|millions?|billions?)\)',
        # Abbreviations / Notations
        r'(?:\s|\(|\[)([Kk])(?:\s|\)|\]|$)', 
        r'(?:\s|\(|\[)([Mm])(?:\s|\)|\]|$)', 
        # r'(?:\s|\(|\[)([Bb])(?:\s|\)|\]|$)',
        r"('000)",
        r"(000s?)",
        r'\$\s*(000|M|MM|B)'
    ]
    for pattern in scale_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            # Extract the actual scale word/letter
            scale_indicator = match.group(1) if match.lastindex == 1 else match.group(0)
            # Normalize to 'thousand', 'million', 'billion'
            scale_indicator_lower = scale_indicator.lower()
            if 'thousand' in scale_indicator_lower or 'k' in scale_indicator_lower or '000' in scale_indicator_lower:
                return "thousand"
            elif 'million' in scale_indicator_lower or 'm' in scale_indicator_lower:
                 return "million"
            elif 'billion' in scale_indicator_lower or 'b' in scale_indicator_lower:
                 return "billion"
            else: 
                 return scale_indicator # Return the matched text directly

    return "" # Return empty if no scale found on page

def get_value_coordinates_no_highlight(pdf_doc, page_num, value_str):
    """
    Get coordinates for a value without highlighting it immediately.
    This is used during extraction to collect coordinate info without highlighting.
    Handles both text-based and scanned PDFs using OCR.
    """
    coordinates = []
    try:
        page = pdf_doc[page_num]
        norm_value = re.sub(r'\s+', '', str(value_str))
        value_patterns = [
            norm_value,
            f"{float(value_str):,.0f}",
            f"{float(value_str):.1f}",
            f"{float(value_str):,.1f}",
            f"{float(value_str):.2f}",
            f"{float(value_str):,.2f}"
        ]
        print(f"🔍 Searching for value '{value_str}' on page {page_num} with patterns: {value_patterns}")
        
        # Step 1: Try page.search_for() (works for text-based PDFs)
        for pattern in value_patterns:
            text_instances = page.search_for(pattern)
            print(f"🔍 Pattern '{pattern}' found {len(text_instances)} instances via search_for")
            for inst in text_instances:
                x0, y0, x1, y1 = inst
                coordinates.append([x0, y0, x1, y1])
            if coordinates:
                print(f"✅ Found coordinates for value '{value_str}' via search_for: {coordinates[0]}")
                break
        
        # Step 2: If not found, call page.get_textpage_ocr() for scanned PDFs
                
        if not coordinates:
            print(f"🔍 No coordinates found via search_for, trying PaddleOCR for scanned PDF...")
            try:
                
                # Initialize PaddleOCR (only once)
                if not hasattr(get_value_coordinates_no_highlight, 'ocr_instance'):
                    get_value_coordinates_no_highlight.ocr_instance = PaddleOCR(use_angle_cls=True, lang='en')
                
                ocr = get_value_coordinates_no_highlight.ocr_instance
                
                # Get page as image with higher resolution
                mat = fitz.Matrix(2, 2)  # Scale factor for better OCR
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                
                print(f"🔍 Running PaddleOCR on page {page_num}...")
                
                # Use PaddleOCR
                result = ocr.ocr(img_data, cls=True)
                
                if result and result[0]:
                    print(f"🔍 PaddleOCR found {len(result[0])} text regions")
                    
                    # Get page dimensions for coordinate mapping
                    page_rect = page.rect
                    pdf_width = page_rect.width
                    pdf_height = page_rect.height
                    
                    # Scale factor used for image
                    scale_factor = 2.0
                    
                    # Step 3: Extract bounding boxes from PaddleOCR results
                    for pattern in value_patterns:
                        for line in result[0]:
                            ocr_text = line[1][0]  # Extracted text
                            confidence = line[1][1]  # Confidence score
                            
                            if pattern in ocr_text:
                                print(f"🔍 Found pattern '{pattern}' in PaddleOCR text: '{ocr_text}' (confidence: {confidence:.2f})")
                                
                                # Get bounding box coordinates
                                bbox = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                                
                                # Convert to [x0, y0, x1, y1] format
                                x_coords = [point[0] for point in bbox]
                                y_coords = [point[1] for point in bbox]
                                
                                ocr_x0 = min(x_coords)
                                ocr_y0 = min(y_coords)
                                ocr_x1 = max(x_coords)
                                ocr_y1 = max(y_coords)
                                
                                # Step 4: Scale coordinates back to PDF coordinates
                                # PaddleOCR coordinates are in image pixels, need to scale back to PDF coordinates
                                scaled_x0 = ocr_x0 / scale_factor
                                scaled_y0 = ocr_y0 / scale_factor
                                scaled_x1 = ocr_x1 / scale_factor
                                scaled_y1 = ocr_y1 / scale_factor
                                
                                scaled_coords = [scaled_x0, scaled_y0, scaled_x1, scaled_y1]
                                coordinates.append(scaled_coords)
                                print(f"✅ Found coordinates for value '{value_str}' via PaddleOCR: {scaled_coords}")
                                
                                # Break after first match
                                break
                        if coordinates:
                            break
                else:
                    print(f"🔍 PaddleOCR found no text regions on page {page_num}")
                        
            except Exception as ocr_error:
                print(f"❌ PaddleOCR failed for value '{value_str}': {str(ocr_error)}")
        if not coordinates:
            print(f"❌ No coordinates found for value '{value_str}' on page {page_num} (tried both search_for and OCR)")
            
    except Exception as e:
        print(f"Error getting coordinates for value {value_str}: {str(e)}")
    
    return coordinates


def highlight_final_extracted_values(pdf_doc, extraction_results):
    """
    Highlight only the final extracted values in the PDF.
    
    Args:
        pdf_doc: PyMuPDF document object
        extraction_results: List of extraction results with value, page, context info
    
    Returns:
        List of highlighted coordinates for each extraction
    """
    highlighted_coords = []
    
    print(f"Starting to highlight {len(extraction_results)} final extracted values...")
    
    for i, extraction in enumerate(extraction_results):
        try:
            page_num = extraction.page - 1  # Convert to 0-indexed
            value_str = str(extraction.value)
            term = getattr(extraction, 'matchedTerm', '') or getattr(extraction, 'label', '') or getattr(extraction, 'term', '')
            
            print(f"Processing extraction {i+1}/{len(extraction_results)}: {term} = {value_str} on page {extraction.page}")
            
            # Get coordinates for this specific value
            coords = get_value_coordinates_no_highlight(pdf_doc, page_num, value_str)
            
            if coords:
                # Highlight the first coordinate found
                page = pdf_doc[page_num]
                rect = fitz.Rect(coords[0][0], coords[0][1], coords[0][2], coords[0][3])
                highlight = page.add_highlight_annot(rect)
                highlight.set_colors(stroke=(1, 1, 0))  # Yellow highlight
                highlight.set_info(title=f"Extracted: {term}", content=f"Value: {value_str}")
                highlight.update()
                
                highlighted_coords.append({
                    'term': term,
                    'value': value_str,
                    'page': extraction.page,
                    'bbox': coords[0],
                    'coordinates': coords[0]
                })
                
                print(f"✓ Highlighted {term} = {value_str} at page {extraction.page}, bbox: {coords[0]}")
            else:
                print(f"✗ Could not find coordinates for {term} = {value_str} on page {extraction.page}")
                
        except Exception as e:
            print(f"✗ Error highlighting {getattr(extraction, 'matchedTerm', 'unknown')}: {str(e)}")
            continue
    
    print(f"Highlighting complete: {len(highlighted_coords)}/{len(extraction_results)} values highlighted successfully")
    return highlighted_coords


def extract_text_from_scanned_pdf(file_path: str) -> str:
    ocr = PaddleOCR(use_angle_cls=True, lang='en')
    images = convert_from_path(file_path)
    text = []
    
    for image in images:
        result = ocr.ocr(np.array(image))
        page_text = "\n".join([line[1][0] for line in result[0]])
        text.append(page_text)
    
    return "\n".join(text)

def extract_text_from_pdf(file_path: str) -> str:
    text = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
            else:
                text.append(extract_text_from_scanned_pdf(file_path))
    return "\n".join(text)

def calculate_similarity(matchedTerm: str, original_term: str, synonyms: List[str]) -> float:
    def normalize_financial_term(term):
        term = term.lower().strip()
        replacements = {
            '&': 'and',
            '%': 'percent',
            '$': '',
            '€': '',
            '£': '',
            '¥': '',
            'corp.': 'corporation',
            'inc.': 'incorporated',
            'ltd.': 'limited',
            'yr': 'year',
            'q': 'quarter'
        }
        for old, new in replacements.items():
            term = term.replace(old, new)
        term = re.sub(r'\([^)]*\)', '', term)
        term = re.sub(r'[^\w\s]', ' ', term)
        term = re.sub(r'\s+', ' ', term)
        return term.strip()
    def calculate_token_similarity(term1: str, term2: str) -> float:
        tokens1 = term1.split()
        tokens2 = term2.split()
        if not tokens1 or not tokens2:
            return 0.0
        set1 = set(tokens1)
        set2 = set(tokens2)
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        jaccard = intersection / union if union > 0 else 0
        max_len = max(len(tokens1), len(tokens2))
        position_matches = 0
        total_positions = 0
        for i, token1 in enumerate(tokens1):
            if token1 in tokens2:
                j = tokens2.index(token1)
                position_weight = 1 - (abs(i - j) / max_len)
                position_matches += position_weight
            total_positions += 1
        position_similarity = position_matches / total_positions if total_positions > 0 else 0
        return 0.6 * jaccard + 0.4 * position_similarity
    def calculate_length_ratio(term1: str, term2: str) -> float:
        len1 = len(term1)
        len2 = len(term2)
        return min(len1, len2) / max(len1, len2) if max(len1, len2) > 0 else 0
    def calculate_financial_context_score(term1: str, term2: str) -> float:
        financial_patterns = {
            r'\b(total|net|gross)\b': 0.15,
            r'\b(adjusted|normalized|consolidated)\b': 0.15,
            r'\b(operating|financial|fiscal)\b': 0.15,
            r'\b(margin|ratio|rate)\b': 0.15,
            r'\b(annual|quarterly|monthly)\b': 0.15,
            r'\b(cash|revenue|income|profit|loss)\b': 0.15,
            r'\b(debt|liability|asset)\b': 0.15
        }
        score = 0.0
        max_score = sum(financial_patterns.values())
        for pattern, weight in financial_patterns.items():
            pattern_in_1 = bool(re.search(pattern, term1, re.IGNORECASE))
            pattern_in_2 = bool(re.search(pattern, term2, re.IGNORECASE))
            if pattern_in_1 == pattern_in_2:
                score += weight
        return score / max_score if max_score > 0 else 0.0
    matchedTerm = normalize_financial_term(matchedTerm)
    original_term = normalize_financial_term(original_term)
    normalized_synonyms = [normalize_financial_term(syn) for syn in synonyms]
    if matchedTerm == original_term:
        return 1.0
    if matchedTerm in normalized_synonyms:
        return 0.95
    token_similarity = calculate_token_similarity(matchedTerm, original_term)
    length_ratio = calculate_length_ratio(matchedTerm, original_term)
    context_score = calculate_financial_context_score(matchedTerm, original_term)
    synonym_scores = [calculate_token_similarity(matchedTerm, syn) for syn in normalized_synonyms]
    max_synonym_score = max(synonym_scores) if synonym_scores else 0
    weights = {'token': 0.40, 'length': 0.15, 'context': 0.25, 'synonym': 0.20}
    final_score = (
        token_similarity * weights['token'] +
        length_ratio * weights['length'] +
        context_score * weights['context'] +
        max_synonym_score * weights['synonym']
    )
    if any(matchedTerm in syn for syn in normalized_synonyms):
        final_score = min(final_score * 1.15, 1.0)
    if len(matchedTerm.split()) == len(original_term.split()):
        final_score = min(final_score * 1.05, 1.0)
    return max(round(final_score, 4), 0.0)

def format_extracted_terms(extracted_data, filename, selected_terms=None, decimal_separator='.', date=None, quarter_filter=None,period=None, all_extracted_data=None):
    """Format the extracted terms into the required response structure, selecting best match based on date."""
    current_time = datetime.now(pytz.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    formatted_fields = {}
    
    # Get target date from parameters
    target_date = date
    if not target_date and selected_terms:
        # Try to find date in selected_terms
        for term in selected_terms:
            if isinstance(term, str) and (re.search(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)', term, re.IGNORECASE) or 
                                  re.search(r'\b20\d{2}\b', term)):
                target_date = term
                break
    
    # Extract target year if available
    target_year = None
    if target_date:
        year_match = re.search(r'\b(20\d{2})\b', target_date)
        target_year = year_match.group(1) if year_match else None
        print(f"\n*** Target date: {target_date}, Target year: {target_year}")
    
    # Get target period from parameters
    target_period = period
    if not target_period and selected_terms:
        # Try to find period in selected_terms
        for term in selected_terms:
            if isinstance(term, str) and re.search(r'\b(?:LTM|YTD|TTM|MTD|QTD|Q[1-4])\b', term.upper()):
                target_period = term.upper()
                break
    
    print(f"\n*** Target period: {target_period}")
    
    # Process extractions if there are any
    if extracted_data:
        # Group extractions by field_key (for main field selection)
        grouped_extractions = {}
        for extraction in extracted_data:
            field_key = extraction.label.lower()
            if field_key not in grouped_extractions:
                grouped_extractions[field_key] = []
            grouped_extractions[field_key].append(extraction)
        
        # Group ALL extractions by field_key (for valueArray)
        all_grouped_extractions = {}
        if all_extracted_data:
            for extraction in all_extracted_data:
                field_key = extraction.label.lower()
                if field_key not in all_grouped_extractions:
                    all_grouped_extractions[field_key] = []
                all_grouped_extractions[field_key].append(extraction)
        else:
            # Fallback to filtered data if all_extracted_data not provided
            all_grouped_extractions = grouped_extractions
            
        # Print all extractions for debugging
        print("\n=== FILTERED EXTRACTIONS (for main field selection) ===")
        for field_key, extractions in grouped_extractions.items():
            print(f"Term: {field_key} - {len(extractions)} extractions found")
            for i, ext in enumerate(extractions):
                date_info = ext.date if hasattr(ext, 'date') and ext.date else "No date"
                print(f"  {i+1}. Value: {ext.value}, Date: {date_info}, Period: {ext.period if hasattr(ext, 'period') else 'No period'}")
        
        print("\n=== ALL EXTRACTIONS (for valueArray) ===")
        for field_key, extractions in all_grouped_extractions.items():
            print(f"Term: {field_key} - {len(extractions)} extractions found")
            for i, ext in enumerate(extractions):
                date_info = ext.date if hasattr(ext, 'date') and ext.date else "No date"
                print(f"  {i+1}. Value: {ext.value}, Date: {date_info}, Period: {ext.period if hasattr(ext, 'period') else 'No period'}")
        
        # Format each field, selecting the best match when multiple exist
        # Process ALL fields from all_grouped_extractions, not just filtered ones
        for field_key, all_extractions_for_field in all_grouped_extractions.items():
            # Get filtered extractions for this field (if any exist)
            extractions = grouped_extractions.get(field_key, [])
            
            # Select best extraction based on date and confidence
            best_extraction = None
            
            # If no filtered extractions (exact date matches), use all extractions as fallback
            if not extractions:
                print(f"\nNo exact date matches for {field_key} - using all {len(all_extractions_for_field)} extractions as fallback")
                extractions = all_extractions_for_field
            
            if len(extractions) == 1:
                # Only one extraction, use it
                best_extraction = extractions[0]
                print(f"Only one extraction for {field_key}: {best_extraction.value}")
            else:
                # Multiple extractions, select best based on date match
                print(f"\nSelecting best match for {field_key} from {len(extractions)} extractions:")
                
                # PRIORITY 1: Match by target year if provided
                if target_year:
                    year_matches = []
                    for ext in extractions:
                        if not hasattr(ext, 'date') or not ext.date:
                            continue
                            
                        # Check if extraction date contains target year
                        year_match = re.search(r'\b(20\d{2})\b', ext.date)
                        if year_match and year_match.group(1) == target_year:
                            year_matches.append(ext)
                            print(f"  ✓ Year match ({target_year}): {ext.value} from {ext.date}")
                    
                    # If we found year matches, only consider these
                    if year_matches:
                        print(f"  Found {len(year_matches)} matches with target year {target_year}")
                        extractions = year_matches # Filter the list to only year matches
                    else:
                        # No year matches found - use all extractions as fallback
                        print(f"  No year matches found for {target_year} - using all {len(extractions)} extractions as fallback")
                        # Keep extractions as is (all available extractions)
                
                # PRIORITY 2: Match by target period if provided
                if target_period:
                    period_matches = []
                    for ext in extractions:
                        period_val = getattr(ext, 'period', '')
                        if not period_val or period_val == "Unknown":
                            continue
                            
                        # Check if extraction period contains target period
                        if target_period.upper() in period_val.upper():
                            period_matches.append(ext)
                            print(f"  ✓ Period match ({target_period}): {ext.value} from period {period_val}")
                    
                    # If we found period matches, only consider these
                    if period_matches:
                        print(f"  Found {len(period_matches)} matches with target period {target_period}")
                        extractions = period_matches # Filter the list to only period matches
                    else:
                        # No period matches found - keep current extractions
                        print(f"  No period matches found for {target_period} - using current {len(extractions)} extractions")
                
                
                # --- REFINED SELECTION LOGIC ---
                
                # Categorize extractions based on date specificity
                specific_dated_extractions = []
                year_only_extractions = []
                undated_extractions = []

                for ext in extractions:
                    date_val = getattr(ext, 'date', None)
                    if date_val and date_val != "Unknown":
                        # Check if date is just a year (YYYY) using regex
                        if re.fullmatch(r'\s*\d{4}\s*', str(date_val)):
                            print(f"  -> Categorized as Year Only: {ext.value} (Date: {date_val})")
                            year_only_extractions.append(ext)
                        else:
                            # Assume anything else with a date is more specific
                            print(f"  -> Categorized as Specific Date: {ext.value} (Date: {date_val})")
                            specific_dated_extractions.append(ext)
                    else:
                        print(f"  -> Categorized as Undated: {ext.value}")
                        undated_extractions.append(ext)
                
                # Prioritize: 1. Specific Dates, 2. Year Only Dates, 3. Undated
                eligible_extractions = []
                if specific_dated_extractions:
                    print(f"  Prioritizing {len(specific_dated_extractions)} extractions with specific dates.")
                    eligible_extractions = specific_dated_extractions
                elif year_only_extractions:
                    print(f"  No specific dates found. Prioritizing {len(year_only_extractions)} extractions with year-only dates.")
                    eligible_extractions = year_only_extractions
                elif undated_extractions:
                    print(f"  No dated extractions found. Using {len(undated_extractions)} undated extractions as fallback.")
                    eligible_extractions = undated_extractions
                    
                # Select the one with the highest confidence from the eligible group
                if eligible_extractions:
                    # Sort by confidence (descending)
                    eligible_extractions.sort(key=lambda x: getattr(x, 'confidence', 0.0), reverse=True)
                    best_extraction = eligible_extractions[0]
                    print(f"  Selected best extraction: Value={best_extraction.value}, Date={getattr(best_extraction, 'date', 'N/A')}, Period={getattr(best_extraction, 'period', 'N/A')}")

                # --- END REFINED SELECTION LOGIC ---
            
            # If we found a best extraction, format it
            if best_extraction:
                # Create valueArray with ALL extractions for this field (not just filtered ones)
                # This ensures valueArray contains all values regardless of date filtering
                # Note: The best extraction value is excluded from valueArray to avoid duplication
                value_array = []
                
                # Sort ALL extractions by confidence (highest first) for valueArray
                sorted_extractions = sorted(all_extractions_for_field, key=lambda x: getattr(x, 'confidence', 0.0), reverse=True)
            else:
                # No best extraction found for this date - use first value as best match
                print(f"No best extraction found for {field_key} - using first available value as best match")
                
                if all_extractions_for_field:
                    # Use the first extraction as best match
                    best_extraction = all_extractions_for_field[0]
                    print(f"Using first extraction as best match: {best_extraction.value}")
                    
                    # Create valueArray with remaining extractions
                    value_array = []
                    
                    # Sort ALL extractions by confidence (highest first) for valueArray
                    sorted_extractions = sorted(all_extractions_for_field, key=lambda x: getattr(x, 'confidence', 0.0), reverse=True)
                else:
                    # No extractions at all - skip this field
                    print(f"No extractions found for {field_key} - skipping field")
                    continue
            
            # Format the field (this code runs for both cases: found best extraction or using first as fallback)
            if best_extraction:
                for ext in sorted_extractions:
                    # Skip if this extraction is the same as the best extraction to avoid duplication
                    if (ext.value == best_extraction.value and 
                        getattr(ext, 'date', None) == getattr(best_extraction, 'date', None) and
                        getattr(ext, 'period', None) == getattr(best_extraction, 'period', None) and
                        getattr(ext, 'page', None) == getattr(best_extraction, 'page', None)):
                        continue
                    
                    # Format each extraction for valueArray
                    ext_polygon = ext.polygon if hasattr(ext, 'polygon') and ext.polygon else []
                    ext_value_display = f"{ext.value}"
                    
                    if hasattr(ext, 'rawIdentifier') and ext.rawIdentifier:
                        ext_value_display = f"{ext.value} {ext.rawIdentifier}"
                    
                    ext_confidence = ext.confidence if hasattr(ext, 'confidence') else 1.0
                    if ext_confidence > 1:
                        ext_confidence = round(ext_confidence / 100, 2)
                    
                    # Extract currency for this extraction
                    ext_currency = None
                    if hasattr(ext, 'currency') and ext.currency:
                        ext_currency = ext.currency
                    elif hasattr(ext, 'matchedTerm') and ext.matchedTerm:
                        context = f"{ext.matchedTerm} {ext_value_display}"
                        ext_currency = extract_currency_from_context(context, ext.matchedTerm)
                    
                    # Create extraction data for valueArray with complete structure
                    ext_data = {
                        "type": "string",
                        "valueString": ext_value_display,
                        "finalValue": float(str(ext.value).replace(decimal_separator, '.')),
                        "content": str(ext.value),
                        "boundingRegions": [{
                            "pageNumber": ext.page if hasattr(ext, 'page') else 1,
                            "polygon": ext_polygon,
                            "matchedTerm": (ext.matchedTerm.lower() if hasattr(ext, 'matchedTerm') and ext.matchedTerm else field_key)
                        }],
                        "confidence": ext_confidence,
                        "rawIdentifier": ext.rawIdentifier if hasattr(ext, 'rawIdentifier') else "",
                        "currency": ext_currency
                    }
                    
                    # Add optional fields if present
                    if hasattr(ext, 'period') and ext.period:
                        ext_data["period"] = ext.period
                    if hasattr(ext, 'date') and ext.date:
                        ext_data["date"] = ext.date
                    
                    value_array.append(ext_data)
            
            # Format the best extraction (this runs for both cases)
            if best_extraction:
                # Format the best extraction (first in sorted list)
                polygon = best_extraction.polygon if hasattr(best_extraction, 'polygon') and best_extraction.polygon else []
                value_display = f"{best_extraction.value}"
                
                if hasattr(best_extraction, 'rawIdentifier') and best_extraction.rawIdentifier:
                    value_display = f"{best_extraction.value} {best_extraction.rawIdentifier}"
                    
                confidence_value = best_extraction.confidence if hasattr(best_extraction, 'confidence') else 1.0
                if confidence_value > 1:
                    confidence_value = round(confidence_value / 100, 2)
                
                # Extract currency from the extraction
                currency = None
                if hasattr(best_extraction, 'currency') and best_extraction.currency:
                    currency = best_extraction.currency
                elif hasattr(best_extraction, 'matchedTerm') and best_extraction.matchedTerm:
                    # Try to extract currency from context if not already set
                    context = f"{best_extraction.matchedTerm} {value_display}"
                    currency = extract_currency_from_context(context, best_extraction.matchedTerm)
                
                # Prepare field value object with valueArray
                field_value = {
                    "type": "string",
                    "valueString": value_display,
                    "finalValue": float(str(best_extraction.value).replace(decimal_separator, '.')),
                    "content": str(best_extraction.value),
                    "boundingRegions": [{
                        "pageNumber": best_extraction.page if hasattr(best_extraction, 'page') else 1,
                        "polygon": polygon,
                        "matchedTerm": (best_extraction.matchedTerm.lower() if hasattr(best_extraction, 'matchedTerm') and best_extraction.matchedTerm else field_key)
                    }],
                    "confidence": confidence_value,
                    "rawIdentifier": best_extraction.rawIdentifier if hasattr(best_extraction, 'rawIdentifier') else "",
                    "currency": currency  # Add currency to the response
                }
                
                # Add optional fields if present
                if hasattr(best_extraction, 'period') and best_extraction.period:
                    field_value["period"] = best_extraction.period
                if hasattr(best_extraction, 'date') and best_extraction.date:
                    field_value["date"] = best_extraction.date
                
                # Add valueArray after date field
                field_value["valueArray"] = value_array
                
                # Store as a single object, not in a list
                formatted_fields[field_key] = field_value
    
    # Build the standard response format
    standard_response = {
        "status": "succeeded",
        "createdDateTime": current_time,
        "lastUpdatedDateTime": current_time,
        "analyzeResult": {
            "apiVersion": datetime.now().strftime("%Y-%m-%d"),
            "errorMessage": None,
            "documents": [{
                "fields": formatted_fields,
                "docType": filename,
                "highlighted_pdf_path": None
            }]
        }
    }
    
    # Convert to new format
    return format_response_v2(standard_response)


def format_error_response(filename: str, errorMessage: str, selected_terms=None):
    current_time = datetime.now(pytz.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    
    # Create empty field template
    empty_field = {
        "type": "string",
        "valueString": "",  # Empty string as before
        "finalValue": 0.0,
        "content": "",
        "boundingRegions": [{
            "pageNumber": 0,
            "polygon": [],
            "matchedTerm": ""
        }],
        "confidence": 0.0,
        "rawIdentifier": "",
        "currency": "",
        "period": "",
        "date": "",
        "valueArray": []  
    }
     
    # Process selected terms to create empty fields
    empty_fields = {}
    if selected_terms:
        if isinstance(selected_terms, str):
            # Try to parse as JSON first, then fallback to comma-separated
            try:
                import json
                terms = json.loads(selected_terms)
            except (json.JSONDecodeError, TypeError):
                terms = [term.strip() for term in selected_terms.split(',')]
        else:
            terms = selected_terms
            
        for term in terms:
            # Clean the term name and convert to lowercase
            clean_term = term.strip().strip('"[]').lower()
            empty_fields[clean_term] = empty_field.copy()
    
    # Create error response with same structure as success
    return [{
        "status": "failed",
        "createdDateTime": current_time,
        "lastUpdatedDateTime": current_time,
        "api-version": datetime.now().strftime("%Y-%m-%d"),
        "errorMessage": errorMessage,
        "fields": empty_fields,
        "docType": filename,
        "highlighted_pdf_path": None
    }]

def check_pdf_password(file_path: str, password: Optional[str] = None) -> Tuple[bool, str]:
    try:
        if password:
            password = password.encode('utf-8') if isinstance(password, str) else password
            try:
                doc = fitz.open(file_path, password)
                doc.close()
                return True, "Password is correct"
            except Exception as e:
                return False, f"Password authentication failed: {str(e)}"
        else:
            try:
                doc = fitz.open(file_path)
                doc.close()
                return True, "PDF is not password protected"
            except Exception as e:
                if "password" in str(e).lower():
                    return False, "PDF is password protected, please provide a password"
                else:
                    return False, f"Error opening PDF: {str(e)}"
    except Exception as e:
        return False, f"Unexpected error checking PDF: {str(e)}"

def load_document(file_path):
    if file_path.lower().endswith('.pdf'):
        from langchain.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file_path)
        return loader.load()
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

def clean_numeric_value(value_str: str) -> Tuple[float, bool]:
    value_str = str(value_str).strip()
    is_negative = False
    if value_str.startswith('(') and value_str.endswith(')'):
        is_negative = True
        value_str = value_str[1:-1]
    cleaned_str = re.sub(r'[^\d.-]', '', value_str)
    try:
        value = float(cleaned_str)
        if is_negative:
            value = -abs(value)
        return value, is_negative
    except ValueError:
        raise ValueError(f"Could not convert {value_str} to number")

def process_numeric_value(value_str: str, context: str = "", term: str = "") -> Tuple[float, bool, str]:
    value_str = str(value_str).strip()
    value, is_negative = clean_numeric_value(value_str)
    rawIdentifier = detect_value_scale(context, abs(value), term)
    return value, is_negative, rawIdentifier

def extract_table_value(cell_value: str, row_context: str, header_context: str = "", term: str = "") -> Optional[Tuple[float, bool, str]]:
    try:
        if not cell_value or cell_value.strip() == '':
            return None
        combined_context = f"{header_context} {cell_value} {row_context} "
        value, is_negative, rawIdentifier = process_numeric_value(cell_value, combined_context, term)
        if 100 <= abs(value) <= 1_000_000_000:
            return value, is_negative, rawIdentifier
        return None
    except (ValueError, TypeError):
        return None

def extract_year_from_filename(filename: str) -> Optional[str]:
    filename = filename.lower().replace("_", " ").replace("-", " ")
    match = re.search(r'\b(20\d{2}|fy\d{2})\b', filename)
    if match:
        year_text = match.group(1)
        return f"20{year_text[-2:]}" if "fy" in year_text else year_text
    return None

def extract_year_from_first_page(pdf_path: str) -> Optional[str]:
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if pdf.pages:
                text = pdf.pages[0].extract_text()
                if text:
                    match = re.search(r'\b(20\d{2}|fy\d{2})\b', text.lower())
                    if match:
                        year_text = match.group(1)
                        return f"20{year_text[-2:]}" if "fy" in year_text else year_text
    except Exception as e:
        print(f"Error extracting year from PDF: {e}")
    return None

def create_term_extraction(
    main_term: str,
    term: str,
    value: float,
    page: int,
    period: str,
    date: str,
    polygon: List[float],
    raw_identifier: str,
    is_negative: bool,
    synonyms: List[str],
    source: str = "unknown",
    override_confidence: Optional[float] = None,
    currency: Optional[str] = None  # Add currency parameter
) -> TermExtraction:
    """
    Create term extraction using regex only.
    """
    # Original regex processing
    if date == "":
        date = None
        
    if not period:
        period = "Unknown Period"
    elif period.startswith("Q"):
        year_match = re.search(r'\b20\d{2}\b', period)
        if not year_match:
            if date:
                year_match = re.search(r'\b20\d{2}\b', date)
                if year_match:
                    period = f"{period} {year_match.group(0)}"
    
    confidence_value = override_confidence if override_confidence is not None else calculate_similarity(term, main_term, synonyms) * 100
    
    return TermExtraction(
        label=main_term,
        matchedTerm=term,
        value=value,
        page=page,
        confidence=confidence_value,
        period=period,
        date=date,
        polygon=polygon,
        rawIdentifier=raw_identifier,
        is_negative=is_negative,
        source=source,
        currency=currency  # Add currency to the extraction
    )

def calculate_final_value(value_str: str, raw_identifier: str) -> float:
    """
    Calculate final value based on raw identifier (million, billion, etc.)
    Example: "2,204" with "million" -> 2,204,000,000
    """
    multipliers = {
        # Full words
        "thousand": 1_000,
        "thousands": 1_000,
        "million": 1_000_000,
        "millions": 1_000_000,
        "billion": 1_000_000_000,
        "billions": 1_000_000_000,
        
        # Abbreviations
        "k": 1_000,
        "m": 1_000_000,
        "b": 1_000_000_000,
        
        # Special notations
        "'000": 1_000,
        "'000'000": 1_000_000,
        "in thousands": 1_000,
        "in millions": 1_000_000,
        "in billions": 1_000_000_000,
        "expressed in thousands": 1_000,
        "expressed in millions": 1_000_000,
        "expressed in billions": 1_000_000_000,
        "(in thousands)": 1_000,
        "(in millions)": 1_000_000,
        "(in billions)": 1_000_000_000,
        "x 1000": 1_000,
        "x 1,000": 1_000,
        "x 1000000": 1_000_000,
        "x 1,000,000": 1_000_000,
        "$000": 1_000,
        "$m": 1_000_000,
        "$b": 1_000_000_000
    }
    
    try:
        # Clean the value string
        value_str = str(value_str).strip()
        
        # Remove currency symbols and other non-numeric characters
        value_str = re.sub(r'[^\d.,\-]', '', value_str)
        
        # Handle negative values in parentheses
        is_negative = False
        if value_str.startswith('(') and value_str.endswith(')'):
            is_negative = True
            value_str = value_str[1:-1]
        
        # Convert to float
        value = float(value_str.replace(',', ''))
        
        # Apply multiplier if raw_identifier is provided
        if raw_identifier and raw_identifier.lower() in multipliers:
            multiplier = multipliers[raw_identifier.lower()]
            value *= multiplier
        
        # Apply negative sign if needed
        if is_negative:
            value = -abs(value)
        
        return value
        
    except (ValueError, TypeError) as e:
        print(f"Error calculating final value: {e}")
        return 0.0

# Initialize metrics and learner
metrics = ExtractionMetrics()
# learner = ExtractionLearner()
rag_system = get_rag_system()


def extract_document_scale_context(text):
    """
    Extract scale indicators and their context from the entire document.
    Returns a dictionary mapping contexts (terms) to scale indicators.
    """
    scale_context = {
        "default": ""  # Default scale for the document
    }
    
    # DEBUG: Print the first 500 characters to see what's at the top
    print("[DOC-1] " + "="*50)
    print("[DOC-2] DOCUMENT START TEXT:")
    print("[DOC-3] " + text[:500])
    print("[DOC-4] " + "="*50)
    
    # First, check for explicit scale declarations at the beginning of financial statements
    explicit_declarations = [
        r'(?:all|amounts?)\s+(?:are\s+)?(?:presented\s+|expressed\s+|reported\s+|shown\s+|in\s+)?(thousands|millions|billions)',
        r'(?:in|expressed\s+in|presented\s+in|reported\s+in)\s+(?:U\.?S\.?)?\s*\$?\s*(thousands|millions|billions)',
        r'(?:consolidated|financial)?\s*(?:statements?|results|data|information)\s+(?:\(|\[)?(in\s+(?:thousands|millions|billions))',
        r'\(\s*[Ii]n\s+(thousands|millions|billions)(?:[^)]*share[^)]*|[^)]*)\)',  # Add this pattern for the parentheses format
        r'\(expressed\s+in\s+(thousands|millions|billions)(?:[^)]*share[^)]*|[^)]*)\)'  # Add this pattern too
    ]
    
    # Check first 5000 chars of text for explicit declarations
    start_text = text[:5000].lower()
    for pattern in explicit_declarations:
        print(f"[DOC-5] Trying pattern: {pattern}")
        match = re.search(pattern, start_text, re.IGNORECASE)
        if match:
            print(f"[DOC-6] Found match: {match.group(0)}")
            # Find the group containing the scale
            scale_group = None
            for i in range(match.lastindex or 0, 0, -1):
                group = match.group(i)
                print(f"[DOC-7] Checking group {i}: {group}")
                if group and any(s in group.lower() for s in ['thousand', 'million', 'billion']):
                    scale_group = group.lower()
                    break
            
            if scale_group:
                print(f"[DOC-8] Found scale_group: {scale_group}")
                if 'thousand' in scale_group:
                    scale_context["default"] = "thousand"
                    print("[DOC-9] *** SET SCALE TO THOUSAND ***")
                elif 'million' in scale_group:
                    scale_context["default"] = "million"
                    print("[DOC-10] *** SET SCALE TO MILLION ***")
                elif 'billion' in scale_group:
                    scale_context["default"] = "billion"
                    print("[DOC-11] *** SET SCALE TO BILLION ***")
                
                print(f"[DOC-12] Found explicit scale declaration: {scale_context['default']}")
                break
    
    # If no explicit declaration found, check for other indicators
    if not scale_context["default"]:
        print("[DOC-13] No explicit declaration found, checking general patterns")
        # More general patterns for finding scale declarations
        general_patterns = [
            r'\((?:in|expressed\s+in)\s+([KkMmBb])\s*\)',
            r'[\(\[]([KkMmBb])[\)\]]',
            r'[$€£¥]\s+(?:in|expressed\s+in|amounts?\s+in)\s+(thousands|millions|billions)',
            r'(?:\(|\[|\s)([KkMmBb]|000|000\'|\'000|\$000|\$M|\$B)(?:\)|\]|\s|$)'
        ]
        
        for pattern in general_patterns:
            matches = list(re.finditer(pattern, text, re.IGNORECASE))
            for match in matches:
                match_text = match.group(0).lower()
                print(f"[DOC-14] Found general match: {match_text}")
                if 'thousand' in match_text or 'k' in match_text.lower() or '000' in match_text:
                    scale_context["default"] = "thousand"
                    print("[DOC-15] *** SET SCALE TO THOUSAND FROM GENERAL PATTERN ***")
                    break
                elif 'million' in match_text or 'm' in match_text.lower():
                    scale_context["default"] = "million"
                    print("[DOC-16] *** SET SCALE TO MILLION FROM GENERAL PATTERN ***")
                    break
                elif 'billion' in match_text or 'b' in match_text.lower():
                    scale_context["default"] = "billion"
                    print("[DOC-17] *** SET SCALE TO BILLION FROM GENERAL PATTERN ***")
                    break
            
            if scale_context["default"]:
                break
    
    # Final fallback - count scale occurrences
    if not scale_context["default"]:
        print("[DOC-18] Falling back to frequency analysis")
        thousand_occurrences = len(re.findall(r'thousands?|[^a-z]k[^a-z]|\'000', text, re.IGNORECASE))
        million_occurrences = len(re.findall(r'millions?|[^a-z]m[^a-z]', text, re.IGNORECASE))
        billion_occurrences = len(re.findall(r'billions?|[^a-z]b[^a-z]', text, re.IGNORECASE))
        
        print(f"[DOC-19] Occurrences - thousand: {thousand_occurrences}, million: {million_occurrences}, billion: {billion_occurrences}")
        
        max_occurrences = max(thousand_occurrences, million_occurrences, billion_occurrences)
        
        if max_occurrences > 0:
            if thousand_occurrences == max_occurrences:
                scale_context["default"] = "thousand"
                print("[DOC-20] *** SET SCALE TO THOUSAND FROM FREQUENCY ***")
            elif million_occurrences == max_occurrences:
                scale_context["default"] = "million"
                print("[DOC-21] *** SET SCALE TO MILLION FROM FREQUENCY ***")
            elif billion_occurrences == max_occurrences:
                scale_context["default"] = "billion"
                print("[DOC-22] *** SET SCALE TO BILLION FROM FREQUENCY ***")
        else:
            # Default to thousand if nothing found
            scale_context["default"] = "thousand"
            print("[DOC-23] *** SET DEFAULT SCALE TO THOUSAND ***")
    
    print(f"[DOC-24] FINAL DOCUMENT SCALE: {scale_context['default']}")
    return scale_context

def extract_financial_terms(selected_terms, file_path, start_page=1, end_page=None,raw_date=None):
    
    print("1. Starting extraction function")
    # Terms.json validation
    terms_json_path = "data/terms.json"
    results = []
    table_headers = []
    unique_extractions = {}
    term_list = {}
    model_context=""
    # Clean and process selected terms
    clean_terms = [term.strip('[]"\' ').title() for term in selected_terms] if isinstance(selected_terms, list) else [selected_terms.strip('[]"\' ').title()]
    print(f"2. Cleaned terms: {clean_terms}")

    # Create term mapping with synonyms
    
    for term in clean_terms:
        # Case 1: Term exists in term_synonyms
        if term in term_synonyms:
            term_list[term] = term_synonyms[term]
            print(f"2a. Found term '{term}' in synonyms")
            continue
            
        # Case 2: Term is a synonym of another term
        found = False
        for main_term, synonyms in term_synonyms.items():
            if term in synonyms:
                term_list[main_term] = synonyms
                found = True
                print(f"2b. Found '{term}' as synonym of '{main_term}'")
                break
                
        # Case 3: Term not found in terms.json - add it with empty synonyms
        if not found:
            term_list[term] = []  # Add term with empty synonyms list
            print(f"2c. Added new term '{term}' (not in terms.json)")

    print(f"3. Term mapping created: {term_list}")

    try:
        # Open PDF and prepare for highlighting
        pdf_doc = fitz.open(file_path)
        print("4. PDF opened successfully")
        output_filename = os.path.basename(file_path).replace('.pdf', '_highlighted.pdf')
        output_path = os.path.join(STATIC_DIR, output_filename)

        is_scanned = is_scanned_pdf(file_path)
        print(f"4a. Document detection: {'Scanned' if is_scanned else 'Digital'}")

        # Extract text differently based on document type
        if is_scanned:
            print("4b. Using PaddleOCR for scanned document...")
            full_text = extract_text_from_scanned_pdf(file_path)
        else:
            print("4b. Using PyMuPDF for digital document...")
            # Extract text from the entire document for context analysis
            full_text = ""
            for page_num in range(pdf_doc.page_count):
                full_text += pdf_doc[page_num].get_text()

        # Index document content with RAG if available
        if rag_system is not None:
            try:
                print("4a. Processing document with RAG system")
                chunks = rag_system.preprocess_document(full_text)
                if chunks:
                    rag_system.create_embeddings(chunks)
                    print(f"Successfully indexed {len(chunks)} document chunks for RAG")
            except Exception as e:
                print(f"Warning: RAG indexing failed: {str(e)}")
                # Continue with extraction even if RAG fails

            
        # Analyze document for scale context
        document_scales = extract_document_scale_context(full_text)
        logging.info(f"Document scale context: {document_scales}")

        # Adjust page range
        total_pages = pdf_doc.page_count
        print(f"DEBUG: Page range parameters - start_page: {start_page}, end_page: {end_page}, total_pages: {total_pages}")
        
        # Fix: Don't override end_page if it's provided
        if end_page is None:
            end_page = start_page
            print(f"DEBUG: end_page was None, set to start_page: {end_page}")
        
        start_page = max(1, min(start_page, total_pages))
        end_page = max(start_page, min(end_page, total_pages))
        page_range = ','.join(str(i) for i in range(start_page, end_page + 1))
        
        print(f"DEBUG: Final page range - start_page: {start_page}, end_page: {end_page}, page_range: {page_range}")
        print(f"DEBUG: Will process pages: {list(range(start_page, end_page + 1))}")

        print("[FORCED] Always calling new pipeline for advanced processing...")
   
        # Initialize new pipeline detectors
        if NEW_PIPELINE_AVAILABLE:
            try:
                # Initialize all detectors - returns 2 values: header_detector, column_detector
                header_detector, column_detector, table_detector = initialize_all_detectors()
                print("Initialized new pipeline detectors successfully")
                
                # Process each page in the range
                new_pipeline_result = {"results": []}
                all_context_lines = []
                all_page_results = []  
                
                for page_num in range(start_page, end_page + 1):
                    print(f"Processing page {page_num} with new pipeline...")
                    
                    try:
                        # Convert PDF page to image
                        metadata = extract_metadata(file_path, page_num + 1)  # Convert to 1-indexed for metadata
                        if metadata:
                            print(f"\n📄 Page {page_num + 1} Metadata:")
                            print(json.dumps(metadata, indent=2))
                            verify_metadata(metadata)
                        image = convert_pdf_to_image(file_path, page_num - 1, dpi=200)  # Convert to 0-indexed for PDF loading
                        
                        # You can adjust these confidence thresholds as needed
                       
                        blocks, drawn_image = detect_layout(
                            image, 
                            header_confidence_threshold=0.5,
                            column_confidence_threshold=0.5,
                            table_confidence_threshold=0.5,
                            show_confidence_scores=True
                            )
                        layout_img_path = f"images/layout_detected_page_{page_num + 1}.png"
                        cv2.imwrite(layout_img_path, cv2.cvtColor(drawn_image, cv2.COLOR_RGB2BGR))
                        print(f"Layout image with detected blocks saved to {layout_img_path}")

                        # Memory cleanup after layout detection
                        gc.collect()              # Collect unused Python objects
                        torch.cuda.empty_cache()  # Release unused GPU memory back to CUDA

                        ocr_engine = initialize_ocr()

                        # Process blocks with OCR
                        print(f"\nPerforming OCR on detected blocks for page {page_num + 1}...")
                        ocr_results = process_blocks_with_ocr(image, blocks, ocr_engine)     
                        visualize_ocr_results(image, ocr_results)
                        original_path = f"images/fullpage_original_page_{page_num + 1}.png"
                        cv2.imwrite(original_path, image)
                        print(f"🖼️ Saved original image for page {page_num + 1} at: {original_path}")
                        
                        # Memory cleanup after OCR processing
                        gc.collect()              # Collect unused Python objects
                        torch.cuda.empty_cache()  # Release unused GPU memory back to CUDA
                        # Resize if necessary
                        MAX_OCR_DIM = 1600
                        h, w = image.shape[:2]

                        if max(h, w) > MAX_OCR_DIM:
                            scale = MAX_OCR_DIM / max(h, w)
                            new_w = int(w * scale)
                            new_h = int(h * scale)
                            resized_image = cv2.resize(image, (new_w, new_h))
                            resized_path = f"images/fullpage_resized_page_{page_num + 1}.png"
                            cv2.imwrite(resized_path, resized_image)
                            print(f"🧩 Saved resized image for page {page_num + 1} at: {resized_path} (scale={scale:.3f})")
                        else:
                            resized_image = image
                            print(f"✅ No resizing needed for page {page_num + 1}")
                        table_blocks = []
                        for block in ocr_results['blocks']:
                            if block['type'] == 'Table':
                                coords = block.get('coordinates')
                                y1, y2 = coords[1], coords[3]  # coords = [x1, y1, x2, y2]
                                height = abs(y2 - y1)
                                table_blocks.append({'block': block, 'height': height})
                        if table_blocks:
                            print(f"\n🔍 Found {len(table_blocks)} table blocks on page {page_num + 1}")
                            
                            # Process all table blocks instead of just the largest one
                            all_tables_results = []
                            
                            for table_idx, table_info in enumerate(table_blocks):
                                current_table = table_info['block']
                                table_height = table_info['height']
                                
                                print(f"\n{'='*60}")
                                print(f"PROCESSING TABLE {table_idx + 1}/{len(table_blocks)} (Height: {table_height})")
                                print(f"{'='*60}")
                                
                                table_text_items = current_table['text_content']
                                coords = current_table.get('coordinates')
                                y_offset = coords[1]
                                
                                print(f"Table {table_idx + 1} has {len(table_text_items)} text items")
                                
                                # Process text items for this table
                                for item in table_text_items:
                                    print(f"Text: {item['text']} (Confidence: {item['confidence']:.2f}) X={item['coordinates']['top_left'][0]}, Y={item['coordinates']['top_left'][1]}")
                                rows = group_text_items_into_rows(table_text_items, y_thresh=25)
                                print(f"Found {len(rows)} rows in table {table_idx + 1}")
                                for i, row in enumerate(rows):
                                    row_texts = [item['text'] for item in row]
                                    print(f"Row {i+1}: {row_texts}")
                                
                                # Step 2: Create rows and columns structure for this table
                                print(f"\n📊 STEP 2: CREATING ROWS AND COLUMNS STRUCTURE FOR TABLE {table_idx + 1}")
                                print("-" * 50)
                                
                                print(f"Processing {len(table_text_items)} text items for table {table_idx + 1}...")
                                
                                # Group text items into rows based on Y coordinates
                                y_threshold = 25  # pixels
                                rows = group_text_items_into_rows(table_text_items, y_threshold)
                                
                                print(f"Created {len(rows)} rows for table {table_idx + 1}:")
                                for i, row in enumerate(rows):
                                    row_texts = [item['text'] for item in row]
                                    print(f"   Row {i+1}: {row_texts}")
                                
                                # Step 3: Find common column count for this table
                                print(f"\n🔢 STEP 3: FINDING COMMON COLUMN COUNT FOR TABLE {table_idx + 1}")
                                print("-" * 50)
                                
                                col_counts = [len(row) for row in rows]
                                count_freq = Counter(col_counts)
                                most_common_col_count, freq = count_freq.most_common(1)[0]
                                
                                print(f"Column count analysis for table {table_idx + 1}:")
                                for count, frequency in count_freq.items():
                                    print(f"   {count} columns: {frequency} rows")
                                print(f"Most common: {most_common_col_count} columns (appears {freq} times)")
                                
                                # Step 4: Analyze column positions from rows with most common column count
                                print(f"\n📏 STEP 4: ANALYZING COLUMN POSITIONS FOR TABLE {table_idx + 1}")
                                print(f"Analyzing column positions from {most_common_col_count}-column rows...")
                                
                                # Get column information from the current table block
                                print(f"🔍 Checking table {table_idx + 1} structure...")
                                print(f"Table keys: {list(current_table.keys())}")
                                
                                model_columns = []
                                if 'fine_tuned_structure' in current_table:
                                    print(f"✅ fine_tuned_structure found for table {table_idx + 1}!")
                                    fine_tuned = current_table['fine_tuned_structure']
                                    print(f"Fine tuned keys: {list(fine_tuned.keys())}")
                                    
                                    if 'columns' in fine_tuned:
                                        model_columns = fine_tuned['columns']
                                        print(f"✅ Found {len(model_columns)} model-detected columns for table {table_idx + 1}")
                                    else:
                                        print(f"❌ 'columns' key missing from fine_tuned_structure for table {table_idx + 1}")
                                else:
                                    print(f"❌ 'fine_tuned_structure' key missing from table {table_idx + 1}")
                                
                                # Get column detections from the OCR results as fallback
                                model_column_blocks = []
                                for block in ocr_results['blocks']:
                                    if block['type'] == 'Column':
                                        model_column_blocks.append({
                                            'bbox': block['coordinates'],
                                            'confidence': block.get('confidence', 0.0)
                                        })

                                # Match columns for this table
                                matched_columns = None
                                if model_column_blocks:
                                    matched_columns = match_columns_with_model_blocks(rows, most_common_col_count, model_column_blocks)                
                                    if matched_columns:
                                        print(f"✅ Successfully matched {len(matched_columns)} columns with model blocks for table {table_idx + 1}")
                                    else:
                                        print(f"❌ Failed to match columns with model blocks for table {table_idx + 1}")
                                
                                # Create structured table for this table using column definitions
                                if matched_columns:
                                    print(f"📊 Creating structured table {table_idx + 1} with {len(matched_columns)} columns using model columns...")
                                    
                                    # Sort matched columns by column index
                                    matched_columns.sort(key=lambda x: x['column_index'])
                                    
                                    # Create structured table using model columns
                                    structured_table = []
                                    for row_idx, row in enumerate(rows):
                                        structured_row = [''] * len(matched_columns)
                                        
                                        for item in row:
                                            if not isinstance(item, dict) or 'coordinates' not in item:
                                                continue
                                            
                                            x_start = item['coordinates']['top_left'][0]
                                            x_end = item['coordinates']['top_right'][0]
                                            center_x = (x_start + x_end) / 2
                                            item_text = item['text']
                                            
                                            # Find which column this item belongs to
                                            assigned_column = None
                                            min_distance = float('inf')
                                            
                                            # First, try to find a column where the item fits within boundaries
                                            for col in matched_columns:
                                                col_x_start = col['x_start']
                                                col_x_end = col['x_end']
                                                
                                                if col_x_start <= center_x <= col_x_end:
                                                    assigned_column = col['column_index']
                                                    break
                                            
                                            # If no boundary fit, use distance-based assignment
                                            if assigned_column is None:
                                                for col in matched_columns:
                                                    col_center_x = col['avg_x_position']
                                                    distance = abs(center_x - col_center_x)
                                                    
                                                    if distance < min_distance:
                                                        min_distance = distance
                                                        assigned_column = col['column_index']
                                            
                                            # Assign item to the best column
                                            if assigned_column is not None and assigned_column < len(structured_row):
                                                if structured_row[assigned_column]:
                                                    existing_text = structured_row[assigned_column]
                                                    if existing_text.strip() in ['$', '', '-'] and len(item_text.strip()) > 1:
                                                        structured_row[assigned_column] = item_text
                                                    else:
                                                        combined_text = f"{existing_text} {item_text}".strip()
                                                        structured_row[assigned_column] = combined_text
                                                else:
                                                    structured_row[assigned_column] = item_text
                                        
                                        structured_table.append(structured_row)
                                    
                                    print(f"✅ Created structured table {table_idx + 1} with {len(structured_table)} rows using model columns")
                                    
                                else:
                                    print(f"⚠️ No model column detections found for table {table_idx + 1}, using simple row structure")
                                    # Fallback: just use the rows as they are
                                    structured_table = []
                                    for row in rows:
                                        structured_row = [item['text'] for item in row]
                                        structured_table.append(structured_row)
                                    
                                    print(f"✅ Created fallback table {table_idx + 1} with {len(structured_table)} rows")
                                
                                # Step 6: Post-process the table
                                print(f"\n🧹 STEP 6: POST-PROCESSING TABLE {table_idx + 1}")
                                print("-" * 50)
                                
                                # Post-process the table to clean up $ symbols and improve data quality
                                print(f"🧹 Post-processing table {table_idx + 1} to clean up data...")
                                cleaned_table = []
                                
                                for row_idx, row in enumerate(structured_table):
                                    cleaned_row = row.copy()
                                    
                                    # Look for patterns where we can improve the data
                                    for col_idx in range(len(cleaned_row)):
                                        cell_value = cleaned_row[col_idx]
                                        
                                        # If cell is just '$', try to find a better value
                                        if cell_value.strip() == '$':
                                            # Look for numeric values in nearby columns that might belong here
                                            for other_col_idx in range(len(cleaned_row)):
                                                if other_col_idx != col_idx and cleaned_row[other_col_idx]:
                                                    other_value = cleaned_row[other_col_idx]
                                                    # Check if this looks like a number that should be in the current column
                                                    if re.match(r'^[\d,().\-–%$]+$', other_value) and len(other_value.strip()) > 1:
                                                        # This might be the actual value for this column
                                                        cleaned_row[col_idx] = other_value
                                                        cleaned_row[other_col_idx] = ''  # Clear the other column
                                                        print(f"    Row {row_idx + 1}, Col {col_idx}: Replaced '$' with '{other_value}'")
                                                        break
                                    
                                    cleaned_table.append(cleaned_row)
                                
                                structured_table = cleaned_table
                                print(f"✅ Table {table_idx + 1} cleaned and post-processed")
                                
                                # Display the final structured table
                                print(f"\n✅ Final structured table {table_idx + 1} with proper column assignment:")
                                for i, row in enumerate(structured_table):
                                    print(f"Row {i+1}: {row}")
                                
                                # Create DataFrame for this table
                                df = pd.DataFrame(structured_table)
                                pd.set_option('display.max_columns', None)
                                pd.set_option('display.width', None)
                                print(f"\n📊 DATAFRAME for table {table_idx + 1}:")
                                print(df)
                                
                                # Store results for this table
                                table_result = {
                                    "table_index": table_idx + 1,
                                    "table_height": table_height,
                                    "coordinates": coords,
                                    "structured_table": structured_table,
                                    "rows": len(structured_table),
                                    "columns": most_common_col_count
                                }
                                
                                all_tables_results.append(table_result)
                                print(f"✅ Table {table_idx + 1} processing completed successfully")
                            
                            # Now process the largest table for headers and context generation (keeping original logic)
                            largest_table = max(table_blocks, key=lambda tb: tb['height'])['block']
                            print(f"\n🔍 Using largest table for header extraction and context generation...")
                            # Set pandas display options to show all columns
                            pd.set_option('display.max_columns', None)
                            pd.set_option('display.width', None)

                            # Display the DataFrame from the first table for display purposes
                            if all_tables_results and len(all_tables_results) > 0:
                                first_table = all_tables_results[0]
                                if 'structured_table' in first_table and first_table['structured_table']:
                                    df = pd.DataFrame(first_table['structured_table'])
                                    # Set pandas display options to show all columns
                                    pd.set_option('display.max_columns', None)
                                    pd.set_option('display.width', None)

                                    # Display the DataFrame
                                    print(f"\n📊 DATAFRAME for page {page_num + 1}:")
                                    print(df)
                                else:
                                    print(f"⚠️ No structured table available for DataFrame display")
                            else:
                                print(f"⚠️ No tables available for DataFrame display")
                            
                            # Extract column headers from model header detections
                            print(f"\n🔍 Extracting column headers from model header detections for page {page_num + 1}...")
                            column_headers = []
                            
                            if 'fine_tuned_structure' in largest_table:
                                fine_tuned = largest_table['fine_tuned_structure']
                                
                                # Extract headers from model header detections
                                if 'headers' in fine_tuned and fine_tuned['headers']:
                                    print(f"📋 Found {len(fine_tuned['headers'])} model header detections for page {page_num + 1}")
                                    
                                    # Sort headers by confidence first, then by x position
                                    sorted_headers = sorted(fine_tuned['headers'], 
                                                        key=lambda x: (x.get('confidence', 0.0), x['bbox'][0]), 
                                                        reverse=True)
                                    
                                    print(f"🔍 Header detections sorted by confidence for page {page_num + 1}:")
                                    for i, header in enumerate(sorted_headers):
                                        header_text = header.get('extracted_text', '').strip()
                                        confidence = header.get('confidence', 0.0)
                                        bbox = header.get('bbox', [0, 0, 0, 0])
                                        print(f"  {i+1}. '{header_text}' (confidence: {confidence:.3f}, x: {bbox[0]:.1f})")
                                    
                                    # Use the header with highest confidence as the main header
                                    if sorted_headers:
                                        best_header = sorted_headers[0]
                                        header_text = best_header.get('extracted_text', '').strip()
                                        confidence = best_header.get('confidence', 0.0)
                                        
                                        if header_text:
                                            print(f"✅ Using highest confidence header for page {page_num + 1}: '{header_text}' (confidence: {confidence:.3f})")
                                            
                                            # Split the header text into potential column headers
                                            header_parts = header_text.split()
                                            for col_idx, part in enumerate(header_parts):
                                                if part.strip() and len(part.strip()) > 1:  # Skip single characters
                                                    column_headers.append({
                                                        'col_idx': col_idx,
                                                        'merged_header': part.strip(),
                                                        'confidence': confidence,
                                                        'bbox': best_header.get('bbox', [0, 0, 0, 0])
                                                    })
                                                    print(f"  Column {col_idx}: '{part.strip()}' (confidence: {confidence:.3f})")
                                
                                # If no headers found, try to extract from columns
                                elif 'columns' in fine_tuned and fine_tuned['columns']:
                                    print(f"📋 No headers found for page {page_num + 1}, using {len(fine_tuned['columns'])} model column detections")
                                    model_columns = fine_tuned['columns']
                                    
                                    # Sort columns by confidence first, then by x position
                                    sorted_columns = sorted(model_columns, 
                                                        key=lambda x: (x.get('confidence', 0.0), x['bbox'][0]), 
                                                        reverse=True)
                                    
                                    for col_idx, col in enumerate(sorted_columns):
                                        col_text = col.get('extracted_text', '').strip()
                                        confidence = col.get('confidence', 0.0)
                                        if col_text:
                                            column_headers.append({
                                                'col_idx': col_idx,
                                                'merged_header': col_text,
                                                'confidence': confidence,
                                                'bbox': col.get('bbox', [0, 0, 0, 0])
                                            })
                                            print(f"  Column {col_idx}: '{col_text}' (confidence: {confidence:.3f})")
                            
                            # If still no headers, use the first row as headers
                            if not column_headers and all_tables_results and len(all_tables_results) > 0:
                                print(f"⚠️ No model headers found for page {page_num + 1}, using first row as headers")
                                
                                # Check if we have header OCR results
                                header_ocr_available = False
                                header_text_items = []
                                for block in ocr_results['blocks']:
                                    if block['type'] == 'Header' and block['text_content']:
                                        header_ocr_available = True
                                        header_text_items = [item['text'] for item in block['text_content']]
                                        print(f"   ✅ Header OCR available for page {page_num + 1} with {len(block['text_content'])} text items")
                                        print(f"   Header text items: {header_text_items}")
                                        break
                                
                                if not header_ocr_available:
                                    print(f"   ⚠️ No header OCR results found for page {page_num + 1}")
                                
                                # Use header OCR results instead of first table row
                                if header_ocr_available and header_text_items:
                                    print(f"   🔧 Using header OCR results for column headers on page {page_num + 1}...")
                                    
                                    # Create column headers from header OCR text items
                                    for col_idx, header_text in enumerate(header_text_items):
                                        if header_text.strip():
                                            column_headers.append({
                                                'col_idx': col_idx,
                                                'merged_header': header_text.strip(),
                                                'confidence': 0.95,  # High confidence since OCR was good
                                                'bbox': [0, 0, 0, 0]
                                            })
                                            print(f"     Column {col_idx}: '{header_text.strip()}' (from header OCR)")
                                    
                                    print(f"   ✅ Created {len(column_headers)} column headers from header OCR for page {page_num + 1}")
                                    
                                    # Don't remove first row since we used header OCR
                                    print(f"   ✅ Keeping first table row for page {page_num + 1} (used header OCR instead)")
                                    
                                else:
                                    # Fallback to first table row only if no header OCR
                                    print(f"   ⚠️ No header OCR available for page {page_num + 1}, falling back to first table row")
                                    # Use the first table's first row
                                    first_table = all_tables_results[0]
                                    if first_table['structured_table']:
                                        first_row = first_table['structured_table'][0]
                                        for col_idx, cell in enumerate(first_row):
                                            cell_text = str(cell).strip()
                                            if cell_text:
                                                column_headers.append({
                                                    'col_idx': col_idx,
                                                    'merged_header': cell_text,
                                                    'confidence': 0.5,
                                                    'bbox': [0, 0, 0, 0]
                                                })
                                                print(f"  Column {col_idx}: '{cell_text}'")
                                        
                                        # Remove the first row since it's now used as headers
                                        first_table['structured_table'].pop(0)
                                        print(f"🗑️ Removed first row from table {first_table['table_index']} (now used as headers)")
                                
                                print(f"   Column headers after conversion for page {page_num + 1}: {len(column_headers)}")
                            else:
                                print(f"\n🔍 Column Headers Status for page {page_num + 1}")
                                print(f"   Column headers already available: {len(column_headers)}")
                                if column_headers:
                                    print(f"   Column headers: {[h['merged_header'] for h in column_headers]}")
                            
                            print(f"📋 Final column headers for page {page_num + 1}: {[h['merged_header'] for h in column_headers]}")
                            
                            # Generate context for all tables
                            print(f"\n" + "="*80)
                            print(f"GENERATING CONTEXT IN DESIRED FORMAT FOR PAGE {page_num + 1}")
                            print("="*80)
                            
                            all_context_lines = []
                            
                            for table_idx, table_result in enumerate(all_tables_results):
                                print(f"\n📋 Generating context for table {table_idx + 1}...")
                                
                                # Convert structured table to grid format for context generation
                                grid_table = []
                                for row in table_result['structured_table']:
                                    grid_row = []
                                    for cell in row:
                                        if isinstance(cell, str):
                                            grid_row.append({"text": cell})
                                        else:
                                            grid_row.append(cell)
                                    grid_table.append(grid_row)
                                
                                # Use extracted column headers for context generation
                                print(f"📋 Using extracted column headers for context generation on table {table_idx + 1}...")
                                
                                if not column_headers:
                                    print(f"⚠️ No column headers available for table {table_idx + 1}, creating generic ones")
                                    # Create generic column headers based on the number of columns in structured table
                                    if table_result['structured_table'] and len(table_result['structured_table']) > 0:
                                        num_cols = len(table_result['structured_table'][0])
                                        for col_idx in range(num_cols):
                                            column_headers.append({
                                                'col_idx': col_idx,
                                                'merged_header': f'Column_{col_idx}',
                                                'confidence': 0.0,
                                                'bbox': [0, 0, 0, 0]
                                            })
                                
                                # Dynamically determine header row count from model detections
                                header_row_count = 0
                                if 'fine_tuned_structure' in largest_table:
                                    fine_tuned = largest_table['fine_tuned_structure']
                                    # Count header blocks detected by the model
                                    if 'headers' in fine_tuned:
                                        header_row_count = len(fine_tuned['headers'])
                                    # If no headers detected, check if we have header blocks in OCR results
                                    elif 'header_count' in fine_tuned:
                                        header_row_count = fine_tuned['header_count']
                                
                                # Fallback: if still 0, use auto-detection
                                if header_row_count == 0:
                                    print(f"🔍 No model header count found for table {table_idx + 1}, using auto-detection...")
                                    # Simple fallback - assume 1 header row
                                    header_row_count = 1
                                
                                print(f"📋 Dynamic header row count for table {table_idx + 1}: {header_row_count}")
                                
                                # Generate context in the desired format with dynamic processing
                                print(f"🔧 Generating context for table {table_idx + 1} with {header_row_count} header rows and {len(column_headers)} columns...")
                                context_lines = generate_context_in_desired_format(table_result['structured_table'], column_headers, header_row_count, debug=True)
                                
                                # Add table identifier to context lines
                                table_context_lines = [f"[Table {table_idx + 1}] {line}" for line in context_lines]
                                all_context_lines.extend(table_context_lines)
                                
                                print(f"📋 Context Lines for table {table_idx + 1}:")
                                for line in context_lines:
                                    print(f"   {line}")
                            
                            print(f"\n📋 Final All Context Lines for page {page_num + 1}:")
                            for line in all_context_lines:
                                print(f"   {line}")
                            
                            # Store results for this page with all tables
                            page_result = {
                                "page": page_num,  # Use actual page number
                                "all_tables": all_tables_results,
                                "column_headers": [h['merged_header'] for h in column_headers],
                                "confidence": 0.95,  # You can set this based on your model confidence
                                "context_lines": all_context_lines,
                                "table_info": {
                                    "total_tables": len(all_tables_results),
                                    "total_rows": sum(t['rows'] for t in all_tables_results),
                                    "total_columns": len(column_headers),
                                    "header_row_count": header_row_count
                                }
                            }
                            
                            all_page_results.append(page_result)
                            print(f"✅ Page {page_num + 1} processing completed successfully")
                            
                        else:
                            print(f"⚠️ No table blocks found on page {page_num + 1}")
                            # Add empty result for this page
                            page_result = {
                                "page": page_num,
                                "structured_table": [],
                                "column_headers": [],
                                "confidence": 0.0,
                                "context_lines": [],
                                "table_info": {
                                    "rows": 0,
                                    "columns": 0,
                                    "header_row_count": 0
                                },
                                "error": "No table blocks detected"
                            }
                            all_page_results.append(page_result)
                            
                    except Exception as e:
                        print(f"❌ Error processing page {page_num + 1}: {str(e)}")
                        # Add error result for this page
                        page_result = {
                            "page": page_num,
                            "structured_table": [],
                            "column_headers": [],
                            "confidence": 0.0,
                            "context_lines": [],
                            "table_info": {
                                "rows": 0,
                                "columns": 0,
                                "header_row_count": 0
                            },
                            "error": str(e)
                        }
                        all_page_results.append(page_result)
                        continue
                
                # Print summary of all pages processed
                print(f"\n{'='*80}")
                print("MULTI-PAGE PROCESSING SUMMARY")
                print("="*80)
                successful_pages = [r for r in all_page_results if r.get('error') is None]
                failed_pages = [r for r in all_page_results if r.get('error') is not None]
                
                print(f"✅ Successfully processed: {len(successful_pages)} pages")
                print(f"❌ Failed to process: {len(failed_pages)} pages")
                
                for result in all_page_results:
                    page_num = result['page']
                    if result.get('error'):
                        print(f"   Page {page_num}: ❌ Failed - {result['error']}")
                    else:
                        table_info = result['table_info']
                        context_count = len(result['context_lines'])
                        if 'total_rows' in table_info:
                            # New multiple table structure
                            print(f"   Page {page_num}: ✅ Success - {table_info['total_tables']} tables, {table_info['total_rows']} total rows, {table_info['total_columns']} columns, {context_count} context lines")
                        else:
                            # Old single table structure
                            print(f"   Page {page_num}: ✅ Success - {table_info['rows']} rows, {table_info['columns']} columns, {context_count} context lines")
                                # Extract context lines from OCR results
                        
                        #  Store the results properly
                        new_pipeline_result = {
                            "total_pages_processed": len(all_page_results),
                            "successful_pages": len(successful_pages),
                            "failed_pages": len(failed_pages),
                            "results": all_page_results
                        }

                        print(f"✅ New pipeline results stored: {len(all_page_results)} pages")
                        print(f"✅ Results structure: {list(new_pipeline_result.keys())}")
                        print(f"✅ Number of results: {len(new_pipeline_result['results'])}")

                        
                        
                        
                        print(f"Successfully processed page {page_num} with new pipeline")
                        
            except Exception as e:
                print(f"❌ Error in new pipeline processing: {e}")
                print(f"🔍 Error details: {type(e).__name__}: {str(e)}")
                import traceback
                print(f"🔍 Full traceback:")
                traceback.print_exc()
                # Create empty results if pipeline fails
                all_page_results = []
                successful_pages = []
                failed_pages = []
               
        new_pipeline_result = {
            "total_pages_processed": len(all_page_results),
            "successful_pages": len(successful_pages),
            "failed_pages": len(failed_pages),
            "results": all_page_results
        }

        print(f"✅ New pipeline results stored: {len(all_page_results)} pages")
        print(f"✅ Results structure: {list(new_pipeline_result.keys())}")
        print(f"✅ Number of results: {len(new_pipeline_result['results'])}")
 
        
        # Extract tables using new pipeline results
        new_pipeline_tables = []
        if 'results' in new_pipeline_result and new_pipeline_result['results']:
            print(f"Processing {len(new_pipeline_result['results'])} pages from new pipeline")
            for page_result in new_pipeline_result['results']:
                page_num = page_result.get('page', 1)
                print(f"Processing page {page_num} from new pipeline")
                
                # Check for new multiple table structure first
                if 'all_tables' in page_result and page_result['all_tables']:
                    print(f"Processing {len(page_result['all_tables'])} tables from page {page_num}")
                    
                    for table_idx, table_result in enumerate(page_result['all_tables']):
                        if 'structured_table' in table_result and table_result['structured_table']:
                            # Convert structured table to DataFrame
                            df = pd.DataFrame(table_result['structured_table'])
                            
                            # Set column headers if available
                            if 'column_headers' in page_result and page_result['column_headers']:
                                # Use the column headers from new pipeline if available
                                if len(page_result['column_headers']) >= len(df.columns):
                                    df.columns = page_result['column_headers'][:len(df.columns)]
                                else:
                                    # Pad with default column names if needed
                                    default_headers = [f'Column_{i}' for i in range(len(df.columns))]
                                    for i, header in enumerate(page_result['column_headers']):
                                        if i < len(df.columns):
                                            default_headers[i] = header
                                    df.columns = default_headers
                            
                            # Create table object compatible with existing code
                            table_data = {
                                'df': df,
                                'page': page_num,
                                'parsing_report': {'accuracy': page_result.get('confidence', 0.95)},
                                'table_index': table_result.get('table_index', table_idx + 1)
                            }
                            new_pipeline_tables.append(table_data)
                            print(f"Added table {table_result.get('table_index', table_idx + 1)} from page {page_num} with shape {df.shape}")
                        else:
                            print(f"No structured table found in table {table_idx + 1} on page {page_num}")
                
                # Fallback to old single table structure
                elif 'structured_table' in page_result and page_result['structured_table']:
                    # Convert structured table to DataFrame
                    df = pd.DataFrame(page_result['structured_table'])
                    
                    # Set column headers if available
                    if 'column_headers' in page_result and page_result['column_headers']:
                        # Use the column headers from new pipeline if available
                        if len(page_result['column_headers']) >= len(df.columns):
                            df.columns = page_result['column_headers'][:len(df.columns)]
                        else:
                            # Pad with default column names if needed
                            default_headers = [f'Column_{i}' for i in range(len(df.columns))]
                            for i, header in enumerate(page_result['column_headers']):
                                if i < len(df.columns):
                                    default_headers[i] = header
                            df.columns = default_headers
                    
                    # Create table object compatible with existing code
                    table_data = {
                        'df': df,
                        'page': page_num,
                        'parsing_report': {'accuracy': page_result.get('confidence', 0.95)}
                    }
                    new_pipeline_tables.append(table_data)
                    print(f"Added single table from page {page_num} with shape {df.shape}")
                else:
                    print(f"No tables found on page {page_num}")

        tables = new_pipeline_tables
        print(f"✅ NEW PIPELINE: Found {len(tables)} tables from new pipeline")
        print(f"📊 NEW PIPELINE: Total tables extracted: {len(tables)}")
        
        if len(tables) == 0:
            print("⚠️ NEW PIPELINE: No tables found! This might be why extraction is failing.")
            print("🔍 NEW PIPELINE: Checking new_pipeline_result structure:")
            print(f"   - Results count: {len(new_pipeline_result.get('results', []))}")
            for i, result in enumerate(new_pipeline_result.get('results', [])):
                print(f"   - Result {i+1}: {list(result.keys())}")
                if 'all_tables' in result:
                    print(f"     - All tables count: {len(result['all_tables'])}")
                if 'structured_table' in result:
                    print(f"     - Has structured_table: {len(result['structured_table']) if result['structured_table'] else 0} rows")
        
        for i, table in enumerate(tables):
            table_index = table.get('table_index', i+1)
            print(f"\nTable {i+1} (Index: {table_index}):")
            print(f"Shape: {table['df'].shape}")
            print(f"Page: {table['page']}")
            print("\nComplete table data:")
            print(table['df'].to_string())
            print("-" * 50)

        # Process each table
        for table_idx, table in enumerate(tables):
            table_index = table.get('table_index', table_idx + 1)
            print(f"\n6. Processing table {table_idx + 1} (Index: {table_index}) from page {table['page']}")
            
            mock_table = MockCamelotTable(table['df'], table['page'], table['parsing_report']['accuracy'])
            processed_table = process_table_headers(mock_table)
            df = processed_table.df
            # df = table['df']
            current_page = table['page']  # Use dictionary access

            # ADD THIS FOR DEBUGGING:
            print(f"\n=== DEBUG: Extracted Table DataFrame from Page {current_page} ===")
            # print(df.to_string())
            print("\n",df)
            # current_page = table.page
            print(f"7. Table shape: {df.shape}")
            print(f"8. Column headers: {df.columns.tolist()}")

            # Store header information
            table_headers.append({
                'page': current_page,
                'column_headers': df.columns.tolist(), #Extracts all column names (headers)
                'row_headers': df.iloc[:, 0].tolist() if len(df.columns) > 0 else [] #taking first column as row headers of all rows
            })
            print("Print table headers append: ",table_headers)
            # Term matching and extraction
            for main_term, synonyms in term_list.items():
                print(f"\n9. Looking for term: {main_term}")
                all_terms = [main_term] + synonyms
                print("ALl terms: ",all_terms)
                # sys.exit("All terms")
                for term in all_terms:
                    print(f"10. Checking synonym: {term}")
                    # Check column headers
                    for col_idx, col in enumerate(df.columns):
                        print(f"Checking column: {col} (index {col_idx})")
                        # sys.exit("df")
                        if not isinstance(col, str):
                            continue

                        col_str = str(col).lower()
                        term_lower = term.lower()

                        # Add debug prints for matching
                        print(f"Comparing '{term_lower}' with column '{col_str}'")

                        
                        # Match term in column header
                        if term_lower in col_str or any(syn.lower() in col_str for syn in synonyms):
                            print(f"11. Found match in column: {col}")
                            print(f"    Column values: {df[col].dropna().values[:5].tolist() if isinstance(df[col], pd.Series) else []}")  # Show first 5 values
                            # Process values in matched column
                            
                            for row_idx in range(len(df)):
                                try:
                                    value_str = str(df.iloc[row_idx][col]).strip()
                                    if pd.isna(value_str) or value_str == '':
                                        continue
                                    
                                    print(f"12. Processing value: {value_str}")
                                    
                                    # Clean and validate value
                                    value_str = str(value_str).strip()
                                    print(f"13. Cleaned value: {value_str}")
                                    if not value_str:
                                        continue
                                    
                                    # is_negative = value_str.startswith('(') and value_str.endswith(')')
                                    # clean_value = value_str[1:-1] if is_negative else value_str
                                    # Handle French number format (replace comma with period for decimals)
                                    value_str = value_str.replace(',', '.')
                                    # numeric_str = re.sub(r'[^\d.-]', '', clean_value)
                                    # if not numeric_str:
                                    #     continue
                                    # Add date pattern validation
                                    date_patterns = [
                                        r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b',  # February 2024
                                        r'\b\d{4}\b',  # Just year like 2024
                                        r'\bQ[1-4]\s*\d{4}\b',  # Q1 2024
                                        r'\bFY\d{4}\b'  # FY2024
                                    ]
                                    
                                    # Skip if value looks like a date
                                    if any(re.search(pattern, value_str, re.IGNORECASE) for pattern in date_patterns):
                                        print(f"DEBUG: Skipping date-like value: {value_str}")
                                        continue

                                    # Check for financial context in the surrounding text
                                    row_text = ' '.join(str(x) for x in df.iloc[row_idx])
                                    col_header = str(col)
                                    
                                    
                                    # Get previous and next row context
                                    row_context = ""
                                    
                                    # Add previous row if available
                                    if row_idx > 0:
                                        prev_row = ' '.join(str(x) for x in df.iloc[row_idx-1])
                                        row_context += f" Previous row: {prev_row}"
                                    
                                    # Add next row if available
                                    if row_idx < len(df) - 1:
                                        next_row = ' '.join(str(x) for x in df.iloc[row_idx+1])
                                        row_context += f" Next row: {next_row}"
                                    
                                    combined_context = f"{col_header} {row_text} {row_context} {model_context}"
                                    
                                    has_financial_context = any(re.search(pattern, combined_context, re.IGNORECASE) for pattern in financial_indicators)
                                    if not has_financial_context:
                                        print(f"DEBUG: [Column Processing] No financial context found for value '{value_str}'")
                                        continue

                                    potential_numbers = re.findall(r'(?:[\$€£¥]\s*)?\(?\d{1,3}(?:[,.]\d{3})*(?:\.\d+)?\)?', value_str)
                                    
                                    numeric_value = None
                                    is_negative = False

                                    if not potential_numbers:
                                        print(f"DEBUG: [Column Processing] No potential numbers found in '{value_str}'")
                                        continue

                                    # Select the most likely financial number
                                    candidates = []
                                    for num_str in potential_numbers:
                                        num_str_cleaned = num_str.strip()
                                        # Check for currency symbol
                                        has_currency = any(c in num_str_cleaned for c in '$€£¥')
                                        # Check for parentheses (negative indicator)
                                        is_neg = num_str_cleaned.startswith('(') and num_str_cleaned.endswith(')')
                                        # Clean the string for float conversion
                                        cleaned_num_for_float = re.sub(r'[^\d.]', '', num_str_cleaned.strip('()'))
                                        
                                        if not cleaned_num_for_float or cleaned_num_for_float == '.':
                                            continue

                                        try:
                                            val = float(cleaned_num_for_float)
                                           
                                                
                                            priority = 0 if has_currency else (1 if is_neg else 2)
                                            candidates.append({
                                                'str': num_str_cleaned,
                                                'val': val,
                                                'neg': is_neg,
                                                'priority': priority,
                                                'len': len(cleaned_num_for_float)
                                            })
                                        except ValueError:
                                            print(f"DEBUG: [Column Processing] Failed to convert '{cleaned_num_for_float}'")
                                            continue

                                    if candidates:
                                        # Sort candidates by priority (ascending) and length (descending)
                                        candidates.sort(key=lambda x: (x['priority'], -x['len']))
                                        best_candidate = candidates[0]
                                        numeric_value = best_candidate['val']
                                        is_negative = best_candidate['neg']
                                        if is_negative:
                                            numeric_value = -abs(numeric_value)
                                        print(f"DEBUG: [Column Processing] Selected numeric value: {numeric_value} from string '{value_str}' (Candidate: '{best_candidate['str']}')")
                                        # Skip if value is too small (less than 100) or suspiciously large
                                        if abs(numeric_value) < 0.1 or abs(numeric_value) > 3_000_000_000:
                                            print(f"DEBUG: Skipping value {numeric_value} for term {term} - outside valid range")
                                            continue

                                        # Extract context information
                                        #period = extract_period_info(df, col_idx, row_idx)
                                        col_header = str(df.columns[col_idx])
                                        # date_period_values = oxane_extractor.extract_date_and_period(col_header)
                                        # model_period = date_period_values["period"]

                                        #model_period = oxane_extractor.extract_period_info(col_header)
                                        regex_period = extract_period_info(df, col_idx, row_idx)
                                        # period = model_period if model_period else regex_period
                                        period = regex_period

                                        row_context = ' '.join(str(x) for x in df.iloc[row_idx])
                                        header_context = str(col)
                                       
                                        combined_context = f"{header_context} {value_str} {row_context} {model_context}"

                                        # Get page text for scale context
                                        page_text = pdf_doc[current_page - 1].get_text("text") if pdf_doc and current_page <= pdf_doc.page_count else ""

                                        # Get scale and date
                                        raw_identifier = determine_value_scale(
                                            text_context=combined_context,
                                            value_position=combined_context.find(str(value_str)),
                                            term=term,
                                            document_scales=document_scales,
                                            page_text=page_text,
                                            page_num=current_page,
                                            full_pdf_text=full_text
                                        )
                                        # Extract target date from function parameters if available
                                        target_date = None
                                        for arg in selected_terms:
                                            if isinstance(arg, str) and (re.search(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)', arg, re.IGNORECASE) or
                                                                    re.search(r'\b20\d{2}\b', arg)):
                                                target_date = arg
                                                print(f"Found target date in parameters: {target_date}")
                                                break
                                       
                                        date_extracted = get_date_from_column_header(df, col_idx, target_date=target_date)
 
                                        if target_date and not date_extracted:
                                            print(f"Skipping column {col_idx} - date doesn't match target: {target_date}")
                                            continue

                                        if not date_extracted and period:
                                            match = re.search(r'\b\d{1,2}\s*[A-Za-z]+\s*\d{4}\b', period)
                                            if match:
                                                date_extracted = match.group(0)
                                            else:
                                                date_extracted = period
                                        
                                        # Fallback: If still no date found, search page text
                                        if not date_extracted:
                                            print(f"DEBUG: No date found in column headers or period, trying page text fallback")
                                            date_extracted = extract_date_from_page_text(page_text, None)
                                            if date_extracted:
                                                print(f"DEBUG: Fallback date extraction successful: {date_extracted}")
                                            else:
                                                print(f"DEBUG: Fallback date extraction failed - no dates found in page text")

                                        if not period and date_extracted:
                                            period = date_extracted

                                        # Create unique key to prevent duplicates
                                        unique_key = (main_term, numeric_value, period, current_page)

                                        if unique_key not in unique_extractions:
                                            print(f"13. Extracted: {main_term}={numeric_value} ({period})")
                                            coords = get_value_coordinates_no_highlight(pdf_doc, current_page - 1, abs(numeric_value))

                                            # --- Unified Extraction Integration ---
                                            enhanced_context = combined_context
                                            if rag_system is not None:
                                                try:
                                                    nearby_terms = [t for t in term_list.keys() if t != main_term][:2]

                                                    # Create a specific query for this term
                                                    rag_query = create_financial_query(
                                                        main_term,
                                                        period=period, 
                                                        document_scales=document_scales,
                                                        nearby_terms=nearby_terms  # Add this parameter
                                                    )
                                                    
                                                    context_quality, quality_details = evaluate_context_quality(combined_context, main_term)
                                                    logger.logger.info(f"Context quality for {main_term}: {context_quality:.2f}")

                                                    # Get relevant contexts from RAG
                                                    relevant_chunks = rag_system.search(rag_query, k=2)
                                                    
                                                    if relevant_chunks and len(relevant_chunks) > 0:

                                                        validated_chunks = []
                                                        for chunk, score in relevant_chunks:
                                                            if validate_rag_context(chunk, term):
                                                                validated_chunks.append((chunk, score))
                                                        
                                                        if validated_chunks:
                                                            # Combine the retrieved contexts
                                                            rag_content = " ".join([chunk[0] for chunk in relevant_chunks])
                                                            
                                                            # Add retrieved context to original context
                                                            enhanced_context = f"{combined_context} Additional context: {rag_content}"
                                                            # Evaluate enhanced context quality
                                                            enhanced_quality, enhanced_details = evaluate_context_quality(enhanced_context, main_term)
                                                            logger.logger.info(f"Enhanced context quality: {enhanced_quality:.2f} (improvement: {enhanced_quality - context_quality:.2f})")
                                                            print(f"Enhanced context for term {main_term} using RAG")
                                                except Exception as e:
                                                    print(f"RAG enhancement failed: {str(e)}")
                                                    # Fall back to original context

                                            # Use enhanced context with model instead of original context
                                            expected_scale = integrated_scale_detection(main_term, enhanced_context, None, document_scales, page_text, rag_system)
                                            model_result = get_cached_model_result(enhanced_context, main_term, raw_date, expected_scale)
                                            print(f"Model result: {model_result}")
                                            
                                            # sys.exit("stop here - column extraction")       

                                            model_confidence = oxane_extractor.calculate_confidence(model_result, enhanced_context, term) if oxane_extractor and model_result else 0.5
                                            regex_result = value_str

                                            best_value, best_conf, best_method = unified_extraction_decision(
                                                term=main_term,
                                                context=enhanced_context,
                                                model_result=None,
                                                regex_result=regex_result,
                                                model_confidence=model_confidence,
                                                # learner=learner,
                                                rag_system=rag_system,
                                                synonyms=synonyms
                                            )
                                            print(f"Best value: {best_value}, Best confidence: {best_conf}, Best method: {best_method}")    
                                            if best_value is not None and rag_system:
                                                verified_value, confidence_adj, verification_details = verify_extraction_across_document(
                                                    main_term, best_value, full_text, rag_system
                                                )
                                                                                                                                                                                                                                                                                                              
                                                # Apply confidence adjustment from verification
                                                best_conf = min(best_conf * confidence_adj, 1.0)
                                                logger.logger.info(f"Verification result: {verification_details['status']} - confidence adjusted by factor {confidence_adj:.2f}")

                                            # Extract currency from the value string and context
                                            value_currency = extract_currency_from_value(value_str, combined_context)
                                            if value_currency:
                                                currency = normalize_currency(value_currency)
                                                print(f"Extracted currency: {currency} from value '{value_str}'")
                                            else:
                                                # Try to extract from broader context
                                                currency = extract_currency_from_context(combined_context, term)
                                                if currency:
                                                    currency = normalize_currency(currency)
                                                    print(f"Extracted currency: {currency} from context")
                                                else:
                                                    currency = None
                                                    print("No currency found in value or context")
                                            
                                            extraction = create_term_extraction(
                                                main_term=main_term,
                                                term=term,
                                                value=float(best_value) if best_value else 0.0,
                                                page=current_page,
                                                period=period if period else "Unknown",
                                                date=str(date_extracted) if date_extracted else "Unknown",
                                                polygon=coords[0] if coords else [],
                                                raw_identifier=raw_identifier,
                                                is_negative=is_negative,
                                                synonyms=synonyms,
                                                source=best_method,
                                                override_confidence=best_conf * 100,
                                                currency=currency  # Add currency to extraction
                                            )

                                            unique_extractions[unique_key] = extraction
                                            results.append(extraction)
                                            logging.info(f"Found match: {main_term} = {numeric_value} ({period})")
                                except ValueError as e:
                                    logging.debug(f"Invalid value: {value_str}, Error: {str(e)}")
                                    continue
                        
                    # Now add row checking
                    if len(df.columns) > 0:  # Check if dataframe has columns
                        print(f"10. Checking rows for term: {term}")
                        for row_idx, row in df.iterrows():
                            # Check first few columns for term match ---
                            term_found_in_row = False
                            first_col_value = ""
                            # Check up to the first 3 columns for the term
                            for check_col_idx in range(min(len(row), 3)):
                                cell_value = str(row.iloc[check_col_idx])
                                if term_lower in cell_value.lower():
                                    term_found_in_row = True
                                    first_col_value = cell_value # Use the matched cell as the context anchor
                                    print(f"11. Found match in row (column {check_col_idx}): {first_col_value}")
                                    break # Stop checking columns once found
                       
                            if term_found_in_row:
                                # row_context = ' '.join(str(x) for x in row)
                                # Use the specific matched cell value and subsequent cells for context
                                row_context_list = [str(x) for x in row[check_col_idx:]]
                                print(f"Row context list: {row_context_list}")
                                row_context = ' '.join(row_context_list)
                                print(f"Row context: {row_context}")
                               
                                if len(df.columns) == 1:
                                    col_idx = 0  # Process the single column
                                else:
                                    col_idx = check_col_idx + 1  # Start after matched column
                                
                                for col_idx in range(col_idx, len(df.columns)):
                                    try:
                                        value_str = str(row.iloc[col_idx]).strip()
                                        print(f"12. Processing row value: {value_str} from column {col_idx}")
                                        
                                        # SINGLE COLUMN FALLBACK: Extract numeric value from row text
                                        if len(df.columns) == 1:
                                            # Extract numeric values from the row text
                                            numeric_matches = re.findall(r'(?:[\$€£¥]\s*)?\(?\d{1,3}(?:[,.]\d{3})*(?:\.\d+)?\)?', value_str)
                                            if numeric_matches:
                                                # Use the largest numeric value found in the row
                                                largest_value = max(numeric_matches, key=lambda x: float(re.sub(r'[^\d.]', '', x.strip('()'))))
                                                value_str = largest_value
                                                print(f"12a. SINGLE COLUMN: Extracted numeric value '{value_str}' from row text")
                                            else:
                                                print(f"12a. SINGLE COLUMN: No numeric values found in row text")
                                                continue
                                        
                                        # Skip empty values
                                        if pd.isna(value_str) or value_str == '':
                                            continue
                                        # Prepare context and supporting variables only once
                                        page_text = pdf_doc[current_page - 1].get_text("text") if pdf_doc and current_page <= pdf_doc.page_count else ""
                                        print(f"Page text : {page_text}") 
                                        col_header = str(df.columns[col_idx])
                                        first_col_value = str(row.iloc[check_col_idx])
                                        row_context = ' '.join(str(x) for x in row[check_col_idx:])
                                       
                                        combined_context = f"{row_context}{model_context} {first_col_value} {col_header} {value_str}"

                                        regex_period = extract_period_info(df, col_idx, row_idx)
                                        
                                        period = regex_period

                                        # # Detect scale
                                        print(f"Matching row Main terms: {main_term}, Combined Context: {combined_context}, Document Scales: {document_scales}, RAG System: {rag_system}")
                                        expected_scale = integrated_scale_detection(main_term, combined_context, None, document_scales, page_text, rag_system) 
                                        
                                        # # Model extraction
                                        print(f"Combined context: {combined_context}")
                                        model_result = get_cached_model_result(combined_context, main_term, raw_date, expected_scale)
                                        print(f"Model result (row): {model_result}")
                                        # # sys.exit("stop here - row extraction")
                                        # Handle negative values
                                        is_negative = value_str.startswith('(') and value_str.endswith(')')
                                        clean_value = value_str[1:-1] if is_negative else value_str
                                        # Handle French number format (replace comma with period for decimals)
                                        numeric_str = re.sub(r'[^\d.-]', '', clean_value)
                                        print(f"Numeric string extracted: {numeric_str}")
                                        if not numeric_str:
                                            continue

                                        numeric_value = float(numeric_str)
                                       
                                        if is_negative:
                                            numeric_value = -abs(numeric_value)

                                        # # Skip if value is too small (less than 100) or suspiciously large
                                        if abs(numeric_value) < 0.1 or abs(numeric_value) > 3_000_000_000:
                                            print(f"DEBUG: Skipping value {numeric_value} for term {term} - outside valid range")
                                            continue
                                        
                                        
                                        #period = extract_period_info(df, col_idx, row_idx)
                                        col_header = str(df.columns[col_idx])
                                        first_col_value = str(row.iloc[check_col_idx]) # For context
                                        combined_text = f"{first_col_value} {col_header}"
                                        #model_period = oxane_extractor.extract_period_info(combined_text)
                                        regex_period = extract_period_info(df, col_idx, row_idx)
                                        # period = model_period if model_period else regex_period
                                        period = regex_period
                                       
                                        combined_context = f"{first_col_value} {col_header} {value_str} {row_context} {row_context}"
                                        # Get page text for scale context
                                        page_text = pdf_doc[current_page - 1].get_text("text") if pdf_doc and current_page <= pdf_doc.page_count else ""

                                        raw_identifier = determine_value_scale(
                                            text_context=combined_context,
                                            value_position=combined_context.find(str(value_str)),
                                            term=term,
                                            document_scales=document_scales,
                                            page_text=page_text, # Pass page text
                                            page_num=current_page, # Pass page number for logging
                                            full_pdf_text=full_text
                                        )
                                        print(f"Raw identifier for row extraction matching column: {raw_identifier}")
                                        date_extracted = get_date_from_column_header(df, col_idx)
                                        # model_date = oxane_extractor.extract_date(combined_text)
                                        # model_date = date_period_values["date"]
                                        print(f"Dataframe : {df} ")
                                        date_extracted = get_date_from_column_header(df, col_idx)
                                        print(f"Date extracted from column header using function get_date_from_column_header: {date_extracted}")
                                        if not date_extracted:
                                             # Try all column headers for a date
                                            print(f"DEBUG: No date found in column header {col_header}, trying other columns")
                                            for alt_col_idx in range(len(df.columns)):
                                                if alt_col_idx == col_idx:
                                                    continue
                                                date_extracted = get_date_from_column_header(df, alt_col_idx)
                                                if date_extracted:
                                                    break

                                        if not date_extracted and period:
                                            match = re.search(r'\b\d{1,2}\s*[A-Za-z]+\s*\d{4}\b', period)
                                            if match:
                                                date_extracted = match.group(0)
                                            else:
                                                date_extracted = period
                                        
                                        # Fallback: If still no date found, search page text
                                        if not date_extracted:
                                            print(f"DEBUG: No date found in column headers or period, trying page text fallback")
                                            date_extracted = extract_date_from_page_text(page_text, None)
                                            if date_extracted:
                                                print(f"DEBUG: Fallback date extraction successful: {date_extracted}")
                                            else:
                                                print(f"DEBUG: Fallback date extraction failed - no dates found in page text")

                                        if not period and date_extracted:
                                            period = date_extracted

                                        unique_key = (main_term, numeric_value, period, current_page)
                                        print(f"Unique key for row extraction: {unique_key}")
                                        
                                        if unique_key not in unique_extractions:
                                            print(f"13. Extracted from row: {main_term}={numeric_value} ({period})")
                                            coords = get_value_coordinates_no_highlight(pdf_doc, current_page - 1, abs(numeric_value))
                                            
                                        #     # Get initial confidence
                                            initial_confidence = calculate_similarity(term, main_term, synonyms)

                                      
                                        enhanced_row_context = row_context
                                        
                                        # Add previous row if available
                                        if row_idx > 0:
                                            prev_row = ' '.join(str(x) for x in df.iloc[row_idx-1])
                                            enhanced_row_context += f" Previous row: {prev_row}"
                                        
                                        # Add next row if available
                                        if row_idx < len(df) - 1:
                                            next_row = ' '.join(str(x) for x in df.iloc[row_idx+1])
                                            enhanced_row_context += f" Next row: {next_row}"
                                        
                                        combined_context = f"{first_col_value} {col_header} {value_str} {enhanced_row_context} {model_context}"
                                        # Get model and regex results
                                        model_result = get_cached_model_result(combined_context, main_term, raw_date, expected_scale)
                                        regex_result = value_str
                                        model_confidence = oxane_extractor.calculate_confidence(model_result, combined_context, term) if oxane_extractor and model_result else 0.5

                                        # Use unified_extraction_decision to pick the best value
                                        best_value, best_conf, best_method = unified_extraction_decision(
                                            term=main_term,
                                            context=combined_context,
                                            model_result=model_result,
                                            regex_result=regex_result,
                                            model_confidence=model_confidence,
                                            # learner=learner,
                                            rag_system=rag_system,
                                            synonyms=synonyms
                                        )
                                        print(f"Best value: {best_value}, Best confidence: {best_conf}, Best method: {best_method}")    
                                        print(f"🔍 About to check if best_value is not None: {best_value is not None}")
                                        if best_value is not None:
                                            print(f"✅ best_value is not None, proceeding with extraction creation...")
                                            print(f"🔍 About to extract currency for value: {best_value}")
                                            # Extract currency from the value string and context
                                            value_currency = extract_currency_from_value(value_str, combined_context)
                                            if value_currency:
                                                currency = normalize_currency(value_currency)
                                                print(f"Extracted currency: {currency} from row value '{value_str}'")
                                            else:
                                                # Try to extract from page text context around the extracted value
                                                currency = extract_currency_from_page_text(page_text, float(best_value) if best_value else numeric_value, term)
                                                if currency:
                                                    currency = normalize_currency(currency)
                                                    print(f"Extracted currency: {currency} from page text context")
                                                else:
                                                    # Try to extract from broader context
                                                    currency = extract_currency_from_context(combined_context, term)
                                                    if currency:
                                                        currency = normalize_currency(currency)
                                                        print(f"Extracted currency: {currency} from context")
                                                    else:
                                                        currency = None
                                                        print("No currency found in row value or context")
                                            
                                            print(f"🔍 About to create extraction with: main_term={main_term}, term={term}, value={best_value}")
                                            try:
                                                extraction = create_term_extraction(
                                                main_term=main_term,
                                                term=term,
                                                # value=numeric_value,
                                                value=float(best_value) if best_value else 0.0,
                                                page=current_page,
                                                period=period if period else "Unknown",
                                                date=str(date_extracted) if date_extracted else "Unknown",
                                                polygon=coords[0] if coords else [],
                                                raw_identifier=raw_identifier,
                                                is_negative=is_negative,
                                                synonyms=synonyms,
                                                source=best_method,
                                                override_confidence=best_conf * 100,
                                                currency=currency  # Add currency to row extraction
                                            )
                                                print(f"🔍 Successfully created extraction object")
                                            except Exception as e:
                                                print(f"❌ ERROR in create_term_extraction: {str(e)}")
                                                print(f"❌ Parameters: main_term={main_term}, term={term}, value={best_value}, page={current_page}")
                                                continue
                                            print(f"🔍 About to check unique_key: {unique_key}")
                                            print(f"🔍 unique_extractions keys: {list(unique_extractions.keys())}")
                                            if unique_key not in unique_extractions:
                                                unique_extractions[unique_key] = extraction
                                                results.append(extraction)
                                                print(f"✅ ADDED TO RESULTS: {main_term}={best_value} (confidence: {best_conf})")
                                            else:
                                                print(f"⚠️ SKIPPED DUPLICATE: {main_term}={best_value} (key already exists)")
                                           

                                            logging.info(f"Found row match: {main_term} = {numeric_value} ({period})")
                                    except ValueError as e:
                                        logging.debug(f"Invalid row value: {value_str}, Error: {str(e)}")
                                        continue

        # Highlight only the final extracted values
        print("Highlighting final extracted values...")
        highlighted_coords = highlight_final_extracted_values(pdf_doc, results)
        print(f"Highlighted {len(highlighted_coords)} final extracted values")
        
        # Save highlighted PDF
        pdf_doc.save(output_path)
        pdf_doc.close()

        if not results:
            logging.warning("No matching terms found in document")
        else:
            logging.info(f"Successfully extracted {len(results)} terms")

        print("\n14. Processing complete")
        
        # Log performance and save learned patterns
        metrics.log_performance()
       
        # Final memory cleanup before returning
        gc.collect()              # Collect unused Python objects
        torch.cuda.empty_cache()  # Release unused GPU memory back to CUDA
        
        return results, table_headers, output_path

    except Exception as e:
        if 'pdf_doc' in locals():
            pdf_doc.close()
        
        # Memory cleanup in case of error
        gc.collect()              # Collect unused Python objects
        torch.cuda.empty_cache()  # Release unused GPU memory back to CUDA
        
        metrics.logger.error(f"Extraction error: {str(e)}")
        print(f"ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")

def normalize_date(date_str: Optional[str], mode: str = "day") -> Optional[Union[str, Tuple[str, str]]]:
    """
    Normalize a date-like string.
    - mode="day" (default): return a single date in YYYY-MM-DD when resolvable
    - mode="month": return "YYYY-MM" when year is present; if only month present, return "MM"
    - mode="range": return (YYYY-MM-01, YYYY-MM-last_day) for month- or day-resolvable inputs; for quarters return quarter range
    """
    print(f"- Processing date: {date_str}")
    if not date_str:
        return None
        
    try:
        date_str = date_str.strip()
        # Handle different date formats
        formats = [
        # Quarter formats (highest priority)
        (r"Q[1-4]\s*(?:20\d{2})?", None),
        (r"Q[1-4][-/ ]?(?:20\d{2})", None),
        (r"Quarter\s?[1-4][-/ ]?(?:20\d{2})?", None),
        (r"Q[1-4]\s*(?:19\d{2})?", None),
        (r"Q[1-4][-/ ]?(?:19\d{2})", None),
        (r"Quarter\s?[1-4][-/ ]?(?:19\d{2})?", None),
        
        # ISO 8601 formats
        (r"\d{4}-\d{2}-\d{2}", None),  # YYYY-MM-DD
     
        
        # Complete date formats - DD/MM/YYYY and MM/DD/YYYY variations
        (r"\b\d{1,2}/\d{1,2}/\d{4}\b", "%d/%m/%Y"),  # DD/MM/YYYY
        (r"\b\d{1,2}/\d{1,2}/\d{4}\b", "%m/%d/%Y"),  # MM/DD/YYYY
        (r"\b\d{1,2}/\d{1,2}/\d{2}\b", "%d/%m/%y"),  # DD/MM/YY
        (r"\b\d{1,2}/\d{1,2}/\d{2}\b", "%m/%d/%y"),  # MM/DD/YY
        (r"\b\d{2}/\d{2}/\d{4}\b", "%d/%m/%Y"),      # DD/MM/YYYY (2 digits)
        (r"\b\d{2}/\d{2}/\d{4}\b", "%m/%d/%Y"),      # MM/DD/YYYY (2 digits)
        (r"\b\d{2}/\d{2}/\d{2}\b", "%d/%m/%y"),      # DD/MM/YY (2 digits)
        (r"\b\d{2}/\d{2}/\d{2}\b", "%m/%d/%y"),      # MM/DD/YY (2 digits)
        
        # Dot separated formats
        (r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", "%d.%m.%Y"),  # DD.MM.YYYY
        (r"\b\d{1,2}\.\d{1,2}\.\d{4}\b", "%m.%d.%Y"),  # MM.DD.YYYY
        (r"\b\d{1,2}\.\d{1,2}\.\d{2}\b", "%d.%m.%y"),  # DD.MM.YY
        (r"\b\d{1,2}\.\d{1,2}\.\d{2}\b", "%m.%d.%y"),  # MM.DD.YY
        (r"\b\d{4}\.\d{1,2}\.\d{1,2}\b", "%Y.%m.%d"),  # YYYY.MM.DD
        (r"\b\d{4}\.\d{1,2}\.\d{1,2}\b", "%Y.%d.%m"),  # YYYY.DD.MM
        
        # Dash separated formats
        (r"\b\d{1,2}-\d{1,2}-\d{4}\b", "%d-%m-%Y"),  # DD-MM-YYYY
        (r"\b\d{1,2}-\d{1,2}-\d{4}\b", "%m-%d-%Y"),  # MM-DD-YYYY
        (r"\b\d{1,2}-\d{1,2}-\d{2}\b", "%d-%m-%y"),  # DD-MM-YY
        (r"\b\d{1,2}-\d{1,2}-\d{2}\b", "%m-%d-%y"),  # MM-DD-YY
        (r"\b\d{4}-\d{1,2}-\d{1,2}\b", "%Y-%m-%d"),  # YYYY-MM-DD
        (r"\b\d{4}-\d{1,2}-\d{1,2}\b", "%Y-%d-%m"),  # YYYY-DD-MM
        
        # Space separated formats
        (r"\b\d{1,2}\s+\d{1,2}\s+\d{4}\b", "%d %m %Y"),  # DD MM YYYY
        (r"\b\d{1,2}\s+\d{1,2}\s+\d{4}\b", "%m %d %Y"),  # MM DD YYYY
        (r"\b\d{1,2}\s+\d{1,2}\s+\d{2}\b", "%d %m %y"),  # DD MM YY
        (r"\b\d{1,2}\s+\d{1,2}\s+\d{2}\b", "%m %d %y"),  # MM DD YY
        (r"\b\d{4}\s+\d{1,2}\s+\d{1,2}\b", "%Y %m %d"),  # YYYY MM DD
        (r"\b\d{4}\s+\d{1,2}\s+\d{1,2}\b", "%Y %d %m"),  # YYYY DD MM
        
        # Month name formats - Day Month Year
        (r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b", "%d %B %Y"),
        (r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b", "%d %B %y"),
        (r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b", "%d %b %Y"),
        (r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2}\b", "%d %b %y"),
        
        # Month name formats - Month Day Year
        (r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b", "%B %d %Y"),
        (r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{2}\b", "%B %d %y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}\b", "%b %d %Y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{2}\b", "%b %d %y"),
        
        # Month name formats with separators
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{1,2}[-/]\d{4}\b", "%b-%d-%Y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{1,2}[-/]\d{2}\b", "%b-%d-%y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{1,2}\s+\d{4}\b", "%b-%d %Y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{1,2}\s+\d{2}\b", "%b-%d %y"),
        
        # Month Year formats
        (r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b", "%B %Y"),
        (r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b", "%B %y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b", "%b %Y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2}\b", "%b %y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{4}\b", "%b-%Y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/]\d{2}\b", "%b-%y"),
        
        # Month'YY and Month'YYYY formats
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'?\d{2}\b", "%b'%y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'?\d{4}\b", "%b'%Y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{2}\b", "%b%y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}\b", "%b%Y"),
        
        # Special formats with ordinal suffixes
        (r"\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b", "%d %B %Y"),
        (r"\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}\b", "%d %b %Y"),
        (r"\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2}\b", "%d %B %y"),
        (r"\b\d{1,2}(?:st|nd|rd|th)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2}\b", "%d %b %y"),
        
        # DD-MMM-YY and DD-MMM-YYYY formats
        (r"\b\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{2}\b", "%d-%b-%y"),
        (r"\b\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{4}\b", "%d-%b-%Y"),
        (r"\b\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{2}\b", "%d-%b-%y"),
        (r"\b\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{4}\b", "%d-%b-%Y"),
        
        # MMM-DD-YY and MMM-DD-YYYY formats
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{1,2}-\d{2}\b", "%b-%d-%y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{1,2}-\d{4}\b", "%b-%d-%Y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{2}-\d{2}\b", "%b-%d-%y"),
        (r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{2}-\d{4}\b", "%b-%d-%Y"),
        
        # Year only formats
        (r"^(20\d{2})$", "%Y"),
        (r"^(19\d{2})$", "%Y"),
        (r"^(2\d{3})$", "%Y"),
        (r"^(1\d{3})$", "%Y"),
        
        # Month only formats
        (r"^(January|February|March|April|May|June|July|August|September|October|November|December)$", "%B"),
        (r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)$", "%b"),
        # (r"^(0?[1-9]|1[0-2])$", "%m"),
        
        # Month and year combinations
        (r"^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}$", "%B %Y"),
        (r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}$", "%b %Y"),
        (r"^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{2}$", "%B %y"),
        (r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2}$", "%b %y"),
        
        # Month and day combinations
        (r"^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}$", "%B %d"),
        (r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}$", "%b %d"),
        
        # Numeric month/year formats
        (r"^\d{1,2}/\d{4}$", "%m/%Y"),
        (r"^\d{1,2}/\d{2}$", "%m/%y"),
        (r"^\d{4}/\d{1,2}$", "%Y/%m"),
        (r"^\d{2}/\d{1,2}$", "%y/%m"),
        
        # Fiscal Year formats
        (r"F(?:Y)?\d{2}", None),
        (r"F(?:Y)?\d{2,4}", None),
        (r"FY\s*\d{2}", None),
        (r"FY\s*\d{2,4}", None),
        (r"Fiscal\s+Year\s+\d{2,4}", None),
        (r"Fiscal\s+Year\s+\d{2}", None),
        
        
        # Additional special formats
        (r"\d{1,2}\s+of\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}", "%d of %B %Y"),
        (r"\d{1,2}\s+of\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}", "%d of %b %Y"),
        
        # European formats
        (r"\d{1,2}\.\d{1,2}\.\d{4}", "%d.%m.%Y"),
        (r"\d{1,2}\.\d{1,2}\.\d{2}", "%d.%m.%y"),
        
        # US formats
        (r"\d{1,2}/\d{1,2}/\d{4}", "%m/%d/%Y"),
        (r"\d{1,2}/\d{1,2}/\d{2}", "%m/%d/%y"),
        
        # International formats
        (r"\d{4}/\d{1,2}/\d{1,2}", "%Y/%m/%d"),
        (r"\d{4}-\d{1,2}-\d{1,2}", "%Y-%m-%d"),
        
  
    ]
        
        # Helper to emit by mode
        def emit_from_ymd(year: Optional[int], month: Optional[int], day: Optional[int]) -> Optional[Union[str, Tuple[str, str]]]:
            if mode == "day":
                if year and month and day:
                    return f"{year:04d}-{month:02d}-{day:02d}"
                # If only year-month is known, default to first of month to keep legacy behavior
                if year and month:
                    return f"{year:04d}-{month:02d}-01"
                return None
            if mode == "month":
                if year and month:
                    return f"{year:04d}-{month:02d}"
                if month and not year:
                    return f"{month:02d}"
                return None
            if mode == "range":
                # Build month range when month/year are known; quarter handled separately above
                if year and month:
                    last_day = calendar.monthrange(year, month)[1]
                    return (f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{last_day:02d}")
                # If only a full day given, still compute the containing month range
                if year and month and day:
                    last_day = calendar.monthrange(year, month)[1]
                    return (f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{last_day:02d}")
                return None
            return None

        # Try each format
        for pattern, date_format in formats:
            # print(f"DEBUG: Trying pattern '{pattern}' with date '{date_str}'")
            match = re.match(pattern, date_str, re.IGNORECASE)
            if match:
                # print(f"DEBUG: Pattern matched! Using format '{date_format}'")
                if date_format is None:
                    if re.match(r"\d{4}-\d{2}-\d{2}", date_str):
                        if mode == "day":
                            return date_str  # Already in YYYY-MM-DD format
                        # Convert for other modes
                        dt = datetime.strptime(date_str, "%Y-%m-%d")
                        return emit_from_ymd(dt.year, dt.month, dt.day)
                    elif re.match(r"Q[1-4][-/ ]?20\d{2}", date_str, re.IGNORECASE):
                        # Handle quarter format (e.g., Q2 2023)
                        quarter_match = re.search(r"Q([1-4])[-/ ]?20\d{2}", date_str)  # ← ADD CAPTURE GROUP
                        if quarter_match:
                            quarter = int(quarter_match.group(1))  # ← EXTRACT QUARTER NUMBER
                            date_str = quarter_match.group(0)
                            year_match = re.search(r"20\d{2}", date_str)
                            if year_match:
                                year = int(year_match.group(0))
                            else:
                                # If no year specified, use current year
                                year = datetime.now().year
                            
                            # Calculate the last month of the quarter
                            last_month = quarter * 3  # ← NOW QUARTER IS DEFINED
                            # Return the last day of the quarter
                            if mode == "range":
                                start_month = last_month - 2
                                start_day = 1
                                end_day = calendar.monthrange(year, last_month)[1]
                                return (f"{year}-{start_month:02d}-01", f"{year}-{last_month:02d}-{end_day:02d}")
                            last_day = calendar.monthrange(year, last_month)[1]
                            return f"{year}-{last_month:02d}-{last_day:02d}"
                    elif re.match(r"F(?:Y)?\d{2,4}", date_str, re.IGNORECASE):
                        year_str = re.search(r"\d{2,4}", date_str).group()
                        year = int(year_str) if len(year_str) == 4 else int(year_str) + 2000
                        return emit_from_ymd(year, 1, 1)
                else:
                    # For parsing, remove only commas, preserve all other characters including spaces
                    clean_date = date_str.replace(',', '')
                    try:
                        # For '%B %d %Y' format, ensure month name is capitalized for parsing
                        if date_format == "%B %d %Y":
                            # Capitalize first letter of each word to match %B %d %Y
                            # This handles cases like 'june 30 2023' -> 'June 30 2023'
                            date_obj = datetime.strptime(clean_date.title(), date_format)
                        elif date_format == "%b-%d %Y": # For Month-DD YYYY format, use title() for month
                            date_obj = datetime.strptime(clean_date.replace('-', ' ', 1).title(), "%b %d %Y") # Jun-23 2023 -> Jun 23 2023
                        elif date_format == "%m.%d.%y": # For MM.DD.YY format (e.g., 6.30.24)
                            date_obj = datetime.strptime(clean_date, date_format)
                        elif date_format == "%m %d %Y": # For numeric MM DD YYYY format (e.g., 03 1 2024)
                            # Handle numeric month-day-year format
                            parts = clean_date.split()
                            if len(parts) == 3:
                                month, day, year = int(parts[0]), int(parts[1]), int(parts[2])
                                date_obj = datetime(year, month, day)
                            else:
                                date_obj = datetime.strptime(clean_date, date_format)
                        else:
                            date_obj = datetime.strptime(clean_date, date_format)
                        if mode == "day":
                            return date_obj.strftime("%Y-%m-%d")
                        if mode == "month":
                            return f"{date_obj.year:04d}-{date_obj.month:02d}"
                        if mode == "range":
                            last_day = calendar.monthrange(date_obj.year, date_obj.month)[1]
                            return (f"{date_obj.year:04d}-{date_obj.month:02d}-01", f"{date_obj.year:04d}-{date_obj.month:02d}-{last_day:02d}")
                    except ValueError:
                        print(f"DEBUG: Parsing '{clean_date}' with format '{date_format}' failed. Trying next pattern.")
                        continue 
                    
        print(f"Warning: No matching format found for date: {date_str}")
        # Fallback: attempt month-only names for mode="month"
        if mode in ("month",):
            try:
                # Try parsing as full month name first
                month_try = datetime.strptime(date_str.title(), "%B")
                return f"{month_try.month:02d}"
            except Exception:
                try:
                    # Try parsing as abbreviated month name
                    month_try = datetime.strptime(date_str.title(), "%b")
                    return f"{month_try.month:02d}"
                except Exception:
                    pass
        return None
        
    except Exception as e:
        print(f"Error normalizing date: {date_str} -> {e}")
        return None

def clean_french_number(value_str: str) -> Tuple[float, bool]:
    """
    Clean and convert French number format to float.
    Returns tuple of (value, is_negative)
    """
    # Remove spaces
    value_str = value_str.replace(' ', '')
    
    # Check for negative values in parentheses
    is_negative = value_str.startswith('(') and value_str.endswith(')')
    if is_negative:
        value_str = value_str[1:-1]
        
    # Convert French decimal format (comma to period)
    value_str = value_str.replace(',', '.')
    
    # Remove any remaining non-numeric characters except decimal point
    value_str = re.sub(r'[^\d.-]', '', value_str)
    
    try:
        value = float(value_str)
        return (-abs(value) if is_negative else value, is_negative)
    except ValueError:
        raise ValueError(f"Could not convert {value_str} to number")


def convert_to_numeric(value_str):
    """
    Convert a string representation of a number to a float.
    Handles various formats including parentheses for negative numbers.
    """
    print(f"Value string in convert_to_numeric function: {value_str}, Type: ",type(value_str))
    if value_str is None:
        raise ValueError("Cannot convert None to numeric")
        
    # Convert to string if not already
    value_str = str(value_str).strip()
    
    # Check for negative values in parentheses
    is_negative = re.search(r'\([^)]*\d[^)]*\)', value_str) is not None
    if is_negative:
        value_str = value_str[1:-1]
    
    # Remove currency symbols and other non-numeric characters except decimal points and commas
    value_str = re.sub(r'[^\d.,\-]', '', value_str)
    
    # Handle decimal separator (both comma and period)
    if ',' in value_str and '.' in value_str:
        # If both comma and period exist, the comma is likely a thousands separator
        value_str = value_str.replace(',', '')
    elif ',' in value_str:
        # If only comma exists, it might be a decimal separator
        value_str = value_str.replace(',', '')
    
    # Convert to float
    try:
        value = float(value_str)
        return -abs(value) if is_negative else value
    except ValueError:
        raise ValueError(f"Could not convert {value_str} to a number")

def similar_values(value1, value2, threshold=0.01):
    """
    Check if two numeric values are similar within a threshold.
    """
    if value1 == 0 and value2 == 0:
        return True
    
    if value1 == 0 or value2 == 0:
        # If one value is zero, use absolute threshold
        return abs(value1 - value2) < threshold
    
    # Use relative difference for non-zero values
    relative_diff = abs(value1 - value2) / max(abs(value1), abs(value2))
    return relative_diff <= threshold

def create_financial_query(term, period=None, document_scales=None, nearby_terms=None):
    """Create optimized RAG queries for financial terms with context."""
    query = f"What is the exact value of {term}"
    
    if period:
        query += f" for the period {period}"
        
    if document_scales and document_scales.get('default'):
        query += f" in {document_scales.get('default', '')} units"
    
    # Add the nearby_terms enhancement
    if nearby_terms and isinstance(nearby_terms, list) and len(nearby_terms) > 0:
        # Include up to 3 nearby terms
        terms_subset = nearby_terms[:3]
        query += f". Consider its relationship with {', '.join(terms_subset)}"
        
    query += "? Extract only the numeric value and scale."
    
    return query

def validate_rag_context(context, term, value=None):
    """
    Validate if RAG context is relevant to the term and value being extracted.
    
    Args:
        context: The retrieved context from RAG
        term: The financial term being searched
        value: Optional known value to check for consistency
        
    Returns:
        bool: True if context is relevant, False otherwise
    """
    import re
    
    # Check if term appears in context (allowing for small variations)
    term_pattern = rf'\b{re.escape(term)}s?\b'
    if not re.search(term_pattern, context, re.IGNORECASE):
        return False
        
    # Check for numeric values near the term
    if value:
        # Look for term vicinity
        term_vicinity = re.search(rf'.{{0,50}}\b{re.escape(term)}\b.{{0,50}}', context, re.IGNORECASE)
        if term_vicinity:
            vicinity_text = term_vicinity.group(0)
            numbers = re.findall(r'\d[\d,.]*', vicinity_text)
            if not numbers:
                return False
    
    # Check for financial context clues
    financial_patterns = [
        r'\b(usd|eur|dollars?|euros?|jpy|yen)\b',
        r'\b(million|billion|thousand|m|b|k)\b', 
        r'\b(q[1-4]|quarter|year|fy\d{2,4})\b',
        r'[\$€£¥]',
        r'\btotal\b',
        r'\bvalue\b'
    ]
    
    financial_context = False
    for pattern in financial_patterns:
        if re.search(pattern, context, re.IGNORECASE):
            financial_context = True
            break
            
    return financial_context

def unified_extraction_decision(term, context, model_result, regex_result, model_confidence, learner=None, rag_system=None, synonyms=None):    
    """
    Enhanced decision function integrating RAG with model, regex, and RL components.
    
    Args:
        term: Financial term being extracted
        context: Text context
        model_result: Result from T5 model
        regex_result: Result from regex extraction
        model_confidence: Confidence score for model extraction
        learner: Optional reinforcement learning component
        rag_system: Optional RAG system
        
    Returns:
        Tuple of (best_value, best_confidence, best_method)
    """
    scores = []
    methods = []
    debug_info = []
    
    # Process model result with context quality factor
    if model_result is not None:
        try:
            print(f"Model Result inside unified_extraction_decision function: {model_result}")
            # numeric_model = convert_to_numeric(model_result)
            numeric_model = model_result
            # Extract numeric value, stop at first space
            if isinstance(model_result, str):
                import re
                # Remove commas and take only the part before first space
                cleaned_result = model_result.replace(',', '').split()[0]  # Take first part before space
                # Extract numeric value from the cleaned part
                numeric_match = re.findall(r'-?\d+(?:\.\d+)?', cleaned_result)
                if numeric_match:
                    numeric_model = float(numeric_match[0])  # Take the first numeric value
                else:
                    numeric_model = 0.0
            else:
                numeric_model = float(model_result)
            # Adjust confidence based on term presence in context
            context_quality = 1.0
            # Check if main term is in context
            term_found_in_context = False
            if term.lower() in context.lower():
                term_found_in_context = True

            # Check if any synonyms are in context
            if synonyms and not term_found_in_context:
                for synonym in synonyms:
                    if synonym.lower() in context.lower():
                        term_found_in_context = True
                        break

            if not term_found_in_context:
                context_quality = 0.8
                debug_info.append("Term not found in context: -20% confidence")
            
            # Adjust confidence based on value reasonability
            value_quality = 1.0
            if abs(numeric_model) > 1e9:  # Very large values
                value_quality = 0.7
                debug_info.append("Very large value: -30% confidence")
            elif abs(numeric_model) < 0.1:  # Very small values
                value_quality = 0.8
                debug_info.append("Very small value: -20% confidence")
                
            # Adjust confidence based on context structure
            structure_quality = 1.0
            if '\n' in context and ('|' in context or '\t' in context):
                structure_quality = 1.1  # Boost for tabular data
                debug_info.append("Tabular structure: +10% confidence")
                
            adjusted_confidence = model_confidence * context_quality * value_quality * structure_quality
            
            scores.append(numeric_model)
            methods.append(('model', adjusted_confidence))
            print(f"Added model result: {numeric_model} with adjusted confidence {adjusted_confidence:.2f}")
            for info in debug_info:
                print(f"  - {info}")
            debug_info = []  # Reset for next method
        except Exception as e:
            print(f"Failed to use model result: {model_result} - {str(e)}")
    
    # Process regex with structural confidence
    if regex_result is not None:
        try:
            print(f"Regex Result inside unified_extraction_decision function: {regex_result}")
            numeric_regex = convert_to_numeric(regex_result)
            print(f"Numeric value coming from convert_to_numeric function: {numeric_regex}")
            # Higher confidence for structured data (tables)
            is_table_data = '\n' in context and ('|' in context or '\t' in context)
            base_confidence = 0.75 if is_table_data else 0.6
            if is_table_data:
                debug_info.append("Tabular structure: higher base confidence")
            
            # Boost if matches model
            if model_result:
                try:
                    # model_numeric = convert_to_numeric(model_result)
                    model_numeric = model_result
                    # Extract numeric value, stop at first space
                    if isinstance(model_result, str):
                        import re
                        # Remove commas and take only the part before first space
                        cleaned_result = model_result.replace(',', '').split()[0]  # Take first part before space
                        # Extract numeric value from the cleaned part
                        numeric_match = re.findall(r'-?\d+(?:\.\d+)?', cleaned_result)
                        if numeric_match:
                            numeric_model = float(numeric_match[0])  # Take the first numeric value
                        else:
                            numeric_model = 0.0
                    else:
                        numeric_model = float(model_result)
                    if similar_values(numeric_regex, model_numeric):
                        base_confidence += 0.15
                        debug_info.append("Matches model result: +15% confidence")
                except:
                    # Skip the comparison if model result is not numeric
                    pass
            
            
            # Adjust for value plausibility
            if abs(numeric_regex) > 1e9:
                base_confidence *= 0.8
                debug_info.append("Very large value: -20% confidence")
                
            scores.append(numeric_regex)
            methods.append(('regex', min(base_confidence, 0.9)))
            print(f"Added regex result: {numeric_regex} with confidence {base_confidence:.2f}")
            for info in debug_info:
                print(f"  - {info}")
            debug_info = []  # Reset for next method
        except Exception as e:
            print(f"Failed to use regex result: {regex_result} - {str(e)}")
    
    # Add consensus bonus for agreement between methods
    if len(methods) >= 2:
        # Group similar values
        value_groups = {}
        for i, value in enumerate(scores):
            # Round to handle minor differences
            key = round(value, 2)
            if key not in value_groups:
                value_groups[key] = []
            value_groups[key].append(i)
        
        # Boost confidence for values with agreement
        for value, indices in value_groups.items():
            if len(indices) > 1:
                print(f"Found consensus on value {value} across {len(indices)} methods")
                consensus_factor = min(1.0 + (len(indices) * 0.1), 1.3)  # Up to 30% boost for 3 methods
                for idx in indices:
                    method, conf = methods[idx]
                    # Boost confidence for consensus
                    methods[idx] = (method, min(conf * consensus_factor, 0.95))
                    print(f"  - Boosted {method} confidence: {conf:.2f} → {min(conf * consensus_factor, 0.95):.2f}")
    
    # Find best result
    if not methods:
        print(f"No extraction methods returned usable results for term {term}")
        return None, 0.0, None
    
    # Sort by confidence and return best result
    best_idx = max(range(len(methods)), key=lambda i: methods[i][1])
    print(f"Best index: {best_idx}")
    best_value = scores[best_idx]
    print(f"Best Value: {best_value}")
    best_conf = methods[best_idx][1]
    best_method = methods[best_idx][0]
    
    print(f"Selected best result: {best_value} ({best_method}) with confidence {best_conf:.2f}")
    return best_value, best_conf, best_method

def integrated_scale_detection(term, context, value, document_scales, page_text=None, rag_system=None):
    """
    Comprehensive scale detection using multiple evidence sources.
    
    Args:
        term: Financial term being analyzed
        context: Local context where term was found
        value: Extracted numeric value
        document_scales: Document-wide scales information
        page_text: Full text of the current page
        rag_system: Optional RAG system for additional context
        
    Returns:
        str: Detected scale (thousand, million, billion) or None
    """    
    logger.logger.info(f"Detecting scale for term '{term}'")
    
    # Store evidence for final decision
    evidence = {
        'local_context': None,
        'term_specific': None,
        'document_default': None,
        'rag': None,
        'value_magnitude': None
    }
    
    # 1. Check for explicit scale in immediate context
    scale_patterns = {
        'trillion': r'\b(trillions?|t)\b',
        'billion': r'\b(billions?|bn|b)\b', 
        'million': r'\b(millions?|mn|m)\b',
        'thousand': r'\b(thousands?|k)\b',
    }
    
    # First check in the immediate vicinity of the term
    term_pos = context.lower().find(term.lower())
    if term_pos >= 0:
        vicinity = context[max(0, term_pos-50):min(len(context), term_pos+50)]
        for scale, pattern in scale_patterns.items():
            if re.search(pattern, vicinity, re.IGNORECASE):
                logger.logger.info(f"Found explicit scale '{scale}' near term")
                evidence['local_context'] = scale
                break
    
    # 2. Use document-level scale if available
    if document_scales:
        if term in document_scales:
            evidence['term_specific'] = document_scales[term]
            logger.logger.info(f"Found term-specific document scale: {document_scales[term]}")
        elif 'default' in document_scales:
            evidence['document_default'] = document_scales['default']
            logger.logger.info(f"Found default document scale: {document_scales['default']}")
    
    # 3. Use RAG to find specific scale for this term if available
    if rag_system:
        try:
            scale_query = f"What is the measurement unit or scale for {term} values? Is it in thousands, millions, or billions?"
            scale_chunks = rag_system.search(scale_query, k=2)
            logger.log_rag_operation("scale detection", scale_query, scale_chunks, len(scale_chunks) if scale_chunks else 0)
            
            if scale_chunks and len(scale_chunks) > 0:
                rag_context = scale_chunks[0][0]
                for scale, pattern in scale_patterns.items():
                    if re.search(pattern, rag_context, re.IGNORECASE):
                        logger.logger.info(f"Found scale '{scale}' via RAG")
                        evidence['rag'] = scale
                        break
        except Exception as e:
            logger.log_error("RAG scale detection failed", e, "scale_detection")
    
    # 4. Guess scale based on value magnitude if all else fails
    if value is not None:
        abs_value = abs(value)
        if abs_value >= 1e11:
            evidence['value_magnitude'] = 'billion'  # Likely billions or more
        elif abs_value >= 1e8:
            evidence['value_magnitude'] = 'million'  # Likely millions
        elif abs_value >= 1e5:
            evidence['value_magnitude'] = 'thousand'  # Likely thousands
    
    # 5. Make final decision based on evidence with priorities
    # Priority: local_context > term_specific > rag > document_default > value_magnitude
    decided_scale = (
        evidence['local_context'] or 
        evidence['term_specific'] or 
        evidence['rag'] or 
        evidence['document_default'] or 
        evidence['value_magnitude']
    )
    
    logger.logger.info(f"Scale detection evidence: {evidence}")
    logger.logger.info(f"Final scale decision: {decided_scale}")
    
    return decided_scale

def evaluate_context_quality(context, term):
    """
    Evaluate the quality of financial extraction context.
    
    Args:
        context: The text context for extraction
        term: The financial term being searched
        
    Returns:
        tuple: (quality_score, details_dict)
    """    
    if not context or not term:
        return 0.0, {"error": "Empty context or term"}
        
    quality = 0.0
    details = {}
    
    # Check if term is present
    term_pattern = rf'\b{re.escape(term)}s?\b'
    term_present = bool(re.search(term_pattern, context, re.IGNORECASE))
    if term_present:
        quality += 0.3
        details["term_present"] = True
    else:
        details["term_present"] = False
    
    # Check if there are numbers in the vicinity of the term
    numbers_near_term = False
    term_pos = context.lower().find(term.lower())
    if term_pos >= 0:
        vicinity = context[max(0, term_pos-30):min(len(context), term_pos+30)]
        if re.search(r'\d[\d,.]+', vicinity):
            quality += 0.3
            numbers_near_term = True
    details["numbers_near_term"] = numbers_near_term
    
    # Check for general numbers in context
    has_numbers = bool(re.search(r'\d[\d,.]+', context))
    details["has_numbers"] = has_numbers
    if has_numbers and not numbers_near_term:
        quality += 0.1
    
    # Check for financial indicators
    financial_indicators = {
        "currency_symbols": r'[\$€£¥]',
        "currency_codes": r'\b(USD|EUR|GBP|JPY|CNY|INR|RUB|KRW|ILS|NGN|PKR|VND|TRY|AZN|GEL)\b',
        "scale_indicators": r'\b(million|billion|thousand|m|b|k)\b',
        "period_indicators": r'\b(q[1-4]|fy\d{2,4}|20\d{2})\b',
        "financial_terms": r'\b(total|value|net|gross|revenue|income|profit|loss)\b'
    }
    
    financial_context_score = 0
    financial_matches = {}
    for indicator_name, pattern in financial_indicators.items():
        if re.search(pattern, context, re.IGNORECASE):
            financial_context_score += 0.05
            financial_matches[indicator_name] = True
    
    quality += min(financial_context_score, 0.2)  # Cap at 0.2
    details["financial_indicators"] = financial_matches
    
    # Check for tabular structure
    is_tabular = '\n' in context and ('|' in context or '\t' in context)
    details["is_tabular"] = is_tabular
    if is_tabular:
        quality += 0.2
    
    # Return normalized quality and details
    return min(quality, 1.0), details

def verify_extraction_across_document(term, value, document_text, rag_system):
    """
    Verify extracted value by cross-checking with other mentions in the document.
    
    Args:
        term: The financial term
        value: The extracted value
        document_text: Full document text
        rag_system: RAG system for retrieval
        
    Returns:
        tuple: (verified_value, confidence_adjustment, verification_details)
    """
    from app.utils.logging_manager import extraction_logger as logger
    
    if not rag_system or not document_text or value is None:
        return value, 1.0, {"status": "skipped", "reason": "missing_requirements"}
    
    verification_details = {
        "status": "unknown",
        "cross_references": 0,
        "matching_refs": 0,
        "found_values": []
    }
        
    try:
        # Create specific query to find other mentions with values
        verification_query = f"Find all numeric values associated with {term} in different parts of the document"
        logger.logger.info(f"Verifying extraction for {term}={value}")
        
        # Get relevant chunks from RAG
        relevant_chunks = rag_system.search(verification_query, k=5)
        logger.log_rag_operation("verification", verification_query, relevant_chunks)
        
        if not relevant_chunks:
            return value, 1.0, {"status": "no_data", "reason": "no_chunks_found"}
        
        # Extract numeric values from chunks
        import re
        found_values = []
        
        for chunk, _ in relevant_chunks:
            # Skip the chunk if it doesn't mention the term
            if term.lower() not in chunk.lower():
                continue
                
            # Find term position
            term_pos = chunk.lower().find(term.lower())
            if term_pos < 0:
                continue
                
            # Look for numbers near the term (within 50 chars)
            vicinity = chunk[max(0, term_pos-50):min(len(chunk), term_pos+50)]
            
            # Look for numbers with potential currency and scale indicators
            number_matches = re.findall(r'(?:[\$€£¥])?(?:\s*)(\d[\d,.]+)(?:\s*(?:thousand|million|billion|k|m|b|bn))?', vicinity)
            
            for match in number_matches:
                try:
                    clean_match = re.sub(r'[^\d.]', '', match)
                    if clean_match:
                        num_value = float(clean_match)
                        scale_factor = 1
                        
                        # Check for scale indicators
                        if re.search(r'\b(thousand|k)\b', vicinity, re.IGNORECASE):
                            scale_factor = 1_000
                        elif re.search(r'\b(million|m)\b', vicinity, re.IGNORECASE):
                            scale_factor = 1_000_000
                        elif re.search(r'\b(billion|b|bn)\b', vicinity, re.IGNORECASE):
                            scale_factor = 1_000_000_000
                            
                        adjusted_value = num_value * scale_factor
                        found_values.append(adjusted_value)
                except:
                    continue
        
        verification_details["found_values"] = found_values
        verification_details["cross_references"] = len(found_values)
        
        # If we didn't find any values, we can't verify
        if not found_values:
            verification_details["status"] = "no_values_found"
            return value, 1.0, verification_details
        
        # Count how many values are close to our extracted value
        matching_values = [v for v in found_values if abs(v - value)/max(abs(v), abs(value)) < 0.1]
        verification_details["matching_refs"] = len(matching_values)
        
        # Calculate confidence adjustment based on verification
        if matching_values:
            # If we have matching values, boost confidence
            confidence_adj = min(1.0 + (0.05 * len(matching_values)), 1.25)  # Up to 25% boost
            verification_details["status"] = "verified"
            logger.logger.info(f"Value {value} for {term} verified with {len(matching_values)} references")
        elif len(found_values) >= 2:
            # If we have multiple non-matching values, might be an issue
            avg_value = sum(found_values) / len(found_values)
            difference = abs(value - avg_value) / max(value, avg_value)
            
            if difference > 0.5:  # Value differs by more than 50%
                confidence_adj = 0.7  # Reduce confidence
                verification_details["status"] = "contradicted"
                logger.logger.warning(f"Value {value} for {term} contradicted by other references: {found_values}")
            else:
                confidence_adj = 0.9  # Minor reduction
                verification_details["status"] = "partial_mismatch"
                logger.logger.info(f"Value {value} for {term} partially mismatched with other references")
        else:
            # Single non-matching value, minor reduction
            confidence_adj = 0.95
            verification_details["status"] = "single_mismatch"
        
        return value, confidence_adj, verification_details
        
    except Exception as e:
        logger.log_error("Verification failed", e, "verification")
        return value, 1.0, {"status": "error", "message": str(e)}

def is_scanned_pdf(pdf_path: str) -> bool:
    """
    Determine if PDF is scanned or native digital by checking text layer.
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        bool: True if PDF appears to be scanned, False if digital with text layer
    """
    try:
        with fitz.open(pdf_path) as doc:
            # Calculate average text length per page
            total_text = 0
            page_count = len(doc)
            
            for page in doc:
                page_text = page.get_text("text")
                total_text += len(page_text)
                
                # Quick check - if any page has substantial text, likely not scanned
                if len(page_text) > 100:
                    return False
            
            # If very little text over entire document, likely scanned
            if page_count > 0 and total_text / page_count < 20:
                return True
                
            return False  # Default to digital if uncertain
    except Exception as e:
        print(f"Error detecting PDF type: {str(e)}")
        return False  # Default to digital on error

def extract_currency_from_value(value_str: str, context: str = "") -> Optional[str]:
    """
    Extract currency symbol/identifier from a value string or context.
    
    Args:
        value_str: The value string to check for currency
        context: Additional context text to search for currency
        
    Returns:
        str: Currency symbol/identifier or None if not found
    """
    if not value_str:
        return None
        
    # Common currency patterns
    currency_patterns = [
        # Major currency symbols
        r'[\$€£¥₹₽₩₪₦₨₫₴₸₺₼₾₿]',
        # Currency codes
        r'\b(USD|EUR|GBP|JPY|CNY|INR|RUB|KRW|ILS|NGN|PKR|VND|TRY|AZN|GEL)\b',
        # Dollar variations
        r'\b(dollars?|dollars?)\b',
        # Euro variations
        r'\b(euros?|euro)\b',
        # Pound variations
        r'\b(pounds?|sterling)\b',
        # Yen variations
        r'\b(yen|yens?)\b',
        # Rupee variations
        r'\b(rupees?|rupee)\b'
    ]
    
    # First check the value string itself
    for pattern in currency_patterns:
        match = re.search(pattern, str(value_str), re.IGNORECASE)
        if match:
            currency = match.group(0)
            print(f"Found currency '{currency}' in value string")
            return currency
    
    # If not found in value, check context
    if context:
        for pattern in currency_patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                currency = match.group(0)
                print(f"Found currency '{currency}' in context")
                return currency
    
    print("No currency found in value or context")
    return None

def normalize_currency(currency: str) -> str:
    """
    Normalize currency symbols/codes to standard format.
    
    Args:
        currency: Raw currency symbol or code
        
    Returns:
        str: Normalized currency identifier
    """
    if not currency:
        return None
        
    currency = currency.strip().upper()
    
    # Map common variations to standard codes
    currency_mapping = {
        '$': 'USD',
        '€': 'EUR',
        '£': 'GBP',
        '¥': 'JPY',
        '₹': 'INR',
        '₽': 'RUB',
        '₩': 'KRW',
        '₪': 'ILS',
        '₦': 'NGN',
        '₨': 'PKR',
        '₫': 'VND',
        '₺': 'TRY',
        '₼': 'AZN',
        '₾': 'GEL',
        '₿': 'BTC',
        'DOLLAR': 'USD',
        'DOLLARS': 'USD',
        'EURO': 'EUR',
        'EUROS': 'EUR',
        'POUND': 'GBP',
        'POUNDS': 'GBP',
        'STERLING': 'GBP',
        'YEN': 'JPY',
        'RUPEES': 'INR',
        'RUPEE': 'INR'
    }
    
    # Check if it's a known symbol/code
    if currency in currency_mapping:
        return currency_mapping[currency]
    
    # If it's already a 3-letter code, return as is
    if len(currency) == 3 and currency.isalpha():
        return currency
    
    # If it's a symbol, try to find it in the mapping
    for symbol, code in currency_mapping.items():
        if currency == symbol:
            return code
    
    # Return original if no mapping found
    return currency

def extract_currency_from_context(context: str, term: str = "") -> Optional[str]:
    """
    Extract currency from broader context around a term.
    
    Args:
        context: Text context to search
        term: The financial term being processed
        
    Returns:
        str: Currency identifier or None
    """
    if not context:
        return None
    
    # Look for currency in the immediate vicinity of the term
    if term:
        term_pos = context.lower().find(term.lower())
        if term_pos >= 0:
            # Check 100 characters before and after the term
            vicinity = context[max(0, term_pos-100):min(len(context), term_pos+100)]
            currency = extract_currency_from_value("", vicinity)
            if currency:
                return currency
    
    # Check the entire context
    return extract_currency_from_value("", context)

def extract_currency_from_page_text(page_text: str, extracted_value: float, term: str = "") -> Optional[str]:
    """
    Extract currency by finding the extracted value in the full page text and checking surrounding context.
    
    Args:
        page_text: Full text of the page
        extracted_value: The numeric value that was extracted
        term: The financial term being processed
        
    Returns:
        str: Currency symbol/code or None if not found
    """
    if not page_text or extracted_value is None:
        return None
    
    print(f"🔍 Searching for currency around value {extracted_value} in page text...")
    
    # Convert value to different possible string formats for searching
    value_formats = [
        str(int(extracted_value)),  
        f"{extracted_value:,.0f}",  
        f"{extracted_value:.0f}",   
        f"${int(extracted_value):,}",  
        f"${extracted_value:,.0f}",    
        f"${extracted_value:.0f}",     
    ]
    
    # Also try without commas for international formats
    if ',' in value_formats[1]:
        value_formats.append(value_formats[1].replace(',', ''))
    
    print(f"🔍 Searching for these value formats: {value_formats}")
    
    # Search for each value format in the page text
    for value_format in value_formats:
        value_pos = page_text.find(value_format)
        if value_pos >= 0:
            print(f"✅ Found value '{value_format}' at position {value_pos}")
            
            # Check surrounding context (100 characters before and after)
            start_pos = max(0, value_pos - 100)
            end_pos = min(len(page_text), value_pos + 100)
            surrounding_context = page_text[start_pos:end_pos]
            
            print(f"🔍 Checking surrounding context: '{surrounding_context[:50]}...{surrounding_context[-50:]}'")
            
            # Look for currency symbols in the surrounding context
            currency_patterns = [
                # Major currency symbols
                r'[\$€£¥₹₽₩₪₦₨₫₴₸₺₼₾₿]',
                # Currency codes
                r'\b(USD|EUR|GBP|JPY|CNY|INR|RUB|KRW|ILS|NGN|PKR|VND|TRY|AZN|GEL)\b',
                # Dollar variations
                r'\b(dollars?|dollars?)\b',
                # Euro variations
                r'\b(euros?|euro)\b',
                # Pound variations
                r'\b(pounds?|sterling)\b',
                # Yen variations
                r'\b(yen|yens?)\b',
                # Rupee variations
                r'\b(rupees?|rupee)\b'
            ]
            
            for pattern in currency_patterns:
                match = re.search(pattern, surrounding_context, re.IGNORECASE)
                if match:
                    currency = match.group(0)
                    print(f"✅ Found currency '{currency}' in surrounding context of value '{value_format}'")
                    return currency
            
            # If no currency found in surrounding context, check if the value itself starts with a currency symbol
            if value_format.startswith('$'):
                print(f"✅ Value '{value_format}' itself contains currency symbol '$'")
                return '$'
            elif value_format.startswith('€'):
                print(f"✅ Value '{value_format}' itself contains currency symbol '€'")
                return '€'
            elif value_format.startswith('£'):
                print(f"✅ Value '{value_format}' itself contains currency symbol '£'")
                return '£'
            elif value_format.startswith('¥'):
                print(f"✅ Value '{value_format}' itself contains currency symbol '¥'")
                return '¥'
    
    print(f"❌ No currency found around value {extracted_value} in page text")
    return None