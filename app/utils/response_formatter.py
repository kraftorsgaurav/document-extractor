import json
from typing import List, Dict, Any, Optional
from datetime import datetime
import pytz
import re

def transform_polygon_format(polygon: List[float]) -> List[float]:
    """
    Transform polygon from [x1, y1, x2, y2] format to 
    [x1, y2, x2, y2, x2, y1, x1, y1] format (clockwise corners).
    """
    if not polygon or len(polygon) < 4:
        return []
        
    x1, y1, x2, y2 = polygon
    return [x1, y2, x2, y2, x2, y1, x1, y1]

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
        "trillion": 1_000_000_000_000,
        "trillions": 1_000_000_000_000,
        
        # Abbreviations
        "k": 1_000,
        "m": 1_000_000,
        "b": 1_000_000_000,
        "t": 1_000_000_000_000,
        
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
    
    # Clean and convert input value to float
    clean_value_str = re.sub(r'[^\d\.-]', '', value_str)
    try:
        value = float(clean_value_str)
    except ValueError:
        return 0.0
    
    # Find multiplier
    identifier_lower = raw_identifier.lower() if raw_identifier else ""
    multiplier = 1
    
    # Try exact match first
    if identifier_lower in multipliers:
        return value * multipliers[identifier_lower]
    
    # Try partial matches
    for key, value_multiplier in multipliers.items():
        if key in identifier_lower:
            multiplier = max(multiplier, value_multiplier)  # Use the largest multiplier that matches
    
    return value * multiplier

def format_response_v2(extracted_data: Dict) -> List[Dict[str, Any]]:
    """
    Format the response according to the required structure.
    """
    # Handle either object with dict() method or direct dictionary
    old_response = extracted_data.dict() if hasattr(extracted_data, 'dict') else extracted_data
    
    # Extract relevant data
    status = old_response.get("status", "")
    created_date = old_response.get("createdDateTime", "")
    updated_date = old_response.get("lastUpdatedDateTime", "")
    
    # Get API version and error message
    analyze_result = old_response.get("analyzeResult", {})
    api_version = analyze_result.get("apiVersion", "")
    error_message = analyze_result.get("errorMessage", "")
    
    # Get first document - ensure we have at least an empty document
    documents = analyze_result.get("documents", [{}])
    document = documents[0] if documents else {}
    
    # Get fields and metadata
    fields = document.get("fields", {})  # Ensure fields is at least an empty dict, not null
    doc_type = document.get("docType", "")
    highlighted_pdf_path = document.get("highlighted_pdf_path", "")
    
    # Process fields if there are any
    processed_fields = {}
    if fields:
        for field_key, field_value in fields.items():
            # Handle both single value and list of values
            if isinstance(field_value, list):
                processed_values = []
                for item in field_value:
                    processed_item = process_field_item(item)
                    processed_values.append(processed_item)
                processed_fields[field_key] = processed_values
            else:
                processed_fields[field_key] = process_field_item(field_value)
    
    # Construct new format response
    new_response = [{
        "status": status,
        "createdDateTime": created_date,
        "lastUpdatedDateTime": updated_date,
        "api-version": api_version,
        "errorMessage": error_message,
        "fields": processed_fields,  # This will be empty {} when no fields found
        "docType": doc_type,
        "highlighted_pdf_path": highlighted_pdf_path
    }]
    
    return new_response

def process_field_item(field_item: Dict[str, Any]) -> Dict[str, Any]:
    """Process a single field value item"""
    # Deep copy to avoid modifying original
    processed = field_item.copy()
    
    # Process valueArray if it exists
    if "valueArray" in processed and processed["valueArray"]:
        processed_value_array = []
        for item in processed["valueArray"]:
            # Calculate finalValue for each item in valueArray
            if "rawIdentifier" in item and item["rawIdentifier"]:
                item["finalValue"] = calculate_final_value(item["valueString"], item["rawIdentifier"])
            else:
                item["finalValue"] = calculate_final_value(item["valueString"], "")
            
            # Transform polygon coordinates for each item
            if "boundingRegions" in item:
                for region in item["boundingRegions"]:
                    if "polygon" in region and region["polygon"]:
                        region["polygon"] = transform_polygon_format(region["polygon"])
            
            processed_value_array.append(item)
        
        processed["valueArray"] = processed_value_array
    
    # Extract raw value from valueString
    value_string = processed.get("valueString", "0")
    
    # Calculate finalValue with unit conversion
    if "rawIdentifier" in processed and processed["rawIdentifier"]:
        final_value = calculate_final_value(value_string, processed["rawIdentifier"])
    else:
        # Add finalValue if not present
        final_value = calculate_final_value(value_string, "")
    
    # Create a new ordered dictionary to control field ordering
    ordered_processed = {}
    
    # Copy fields in desired order
    for key in ["type", "valueString"]:
        if key in processed:
            ordered_processed[key] = processed[key]
    
    # Insert finalValue right after valueString
    ordered_processed["finalValue"] = final_value
    
    # Copy remaining fields
    for key in processed:
        if key not in ["type", "valueString"] and key != "finalValue":
            ordered_processed[key] = processed[key]
    
    # Transform polygon coordinates in all boundingRegions
    if "boundingRegions" in ordered_processed:
        for region in ordered_processed["boundingRegions"]:
            if "polygon" in region and region["polygon"]:
                region["polygon"] = transform_polygon_format(region["polygon"])
    
    return ordered_processed

def format_summary_response(status: str, message: str, response_content: str = None) -> Dict[str, Any]:
    """
    Format the summary response according to the required structure.
    
    Args:
        status: Success status ("success", "partial_success", or "failed")
        message: Human-readable message about the summary process
        response_content: The actual summary text or answer
        
    Returns:
        Formatted response dictionary matching the PDFSummaryResponse structure
    """
    return {
        "status": status,
        "message": message,
        "response": response_content
    }