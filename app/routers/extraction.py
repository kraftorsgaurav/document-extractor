from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from typing import Optional
from app.utils.extractors import (
    extract_financial_terms,
    format_extracted_terms,
    format_error_response,
    extract_year_from_filename,
    extract_year_from_first_page,
    normalize_date
)
import shutil
import os
import json
import logging
import difflib
import re
import time
from datetime import datetime, timedelta
import pytz
import fitz
import sys
from app.utils.response_formatter import format_response_v2
from app.utils import extractors
from app.utils.rag import rag_system
from app.utils.rag_summarizer import RAGSummarizer
from app.utils.response_formatter import format_summary_response
from app.utils.logging_manager import extraction_logger
from pydantic import BaseModel

class PDFSummaryResponse(BaseModel):
    status: str
    message: str
    response: str = None

class CustomSummaryResponse(BaseModel):
    reference: str  # Extracted text from document
    ans: str        # HTML formatted answer with timing
    documentName: str  # Name of the processed document
    responseTime: float  # Response time in seconds

# Set up logging
logging.basicConfig(level=logging.INFO)

router = APIRouter()
DATA_PATH = 'docs/'
os.makedirs(DATA_PATH, exist_ok=True)
logger = logging.getLogger(__name__)

@router.post("/extract_terms", response_model=None)
async def extract_terms(
    request: Request,
    file: UploadFile = File(...),
    fieldList: str = Form(..., alias="fieldList"),
    pages: str = Form(..., alias="pages"),
    decimalSeparator: str = Form(".", alias="decimalSeparator"),
    modelId: str = Form(None, alias="modelId"),
    filePassword: str = Form(None, alias="filePassword"),
    period: str = Form(None, alias="period"),
    date: Optional[str] = Form(None, alias="date")
):
    raw_date=date
    
    # Log incoming request
    request_data = {
        "filename": file.filename,
        "fieldList": fieldList,
        "pages": pages,
        "decimalSeparator": decimalSeparator,
        "modelId": modelId,
        "filePassword": filePassword,
        "period": period,
        "date": date,
        "file_size": file.size if hasattr(file, 'size') else "unknown"
    }
    extraction_logger.log_request(request_data)
    
    print("\n>>> Extraction request received for file:", file.filename, "with fields:", fieldList, "\n")

    import difflib
    file_path = None
    temp_path = None
    try:
        logging.info(f"Received period: {period}")
        if not file.filename.lower().endswith('.pdf'):
            return format_error_response(file.filename, "Only PDF files are allowed")
        
        file_path = os.path.join(DATA_PATH, file.filename)
        with open(file_path, "wb") as buffer:
            contents = await file.read()
            buffer.write(contents)
        
        try:
            doc = fitz.open(file_path)
            if doc.needs_pass and (not filePassword or not doc.authenticate(filePassword)):
                return format_error_response(file.filename, "Invalid or missing password.")
            processing_file = file_path
            if doc.needs_pass:
                temp_path = os.path.join(DATA_PATH, f"temp_{file.filename}")
                doc.save(temp_path)
                processing_file = temp_path
            doc.close()
            
            try:
                page_range = pages.strip('[]').split(',')
                start_page = int(page_range[0])
                end_page = int(page_range[1]) if len(page_range) > 1 else None
                if start_page < 1:
                    return format_error_response(file.filename, "Start page must be >= 1")
                if end_page and end_page < start_page:
                    return format_error_response(file.filename, "End page must be >= start page")
            except Exception as e:
                field_list_parsed = [f.strip() for f in fieldList.split(',') if f.strip()]
                error_response = format_error_response(
                    filename=file.filename,
                    errorMessage=f"Error processing PDF: {str(e)}",
                    selected_terms=field_list_parsed
                )
                return error_response
            
            if not fieldList:
                return format_error_response(file.filename, "Field list cannot be empty")
            
            if not period:
                detected_period = extract_year_from_filename(file.filename)
                if not detected_period:
                    detected_period = extract_year_from_first_page(file_path)
                if detected_period:
                    period = detected_period
                    logging.info(f"Detected period from document: {period}")
                else:
                    logging.warning("No period detected from filename or document")
                    return format_error_response(file.filename, "Period field is required")

            # Normalize period format
            if period.startswith("Q"):
                detected_year = extract_year_from_filename(file.filename) or extract_year_from_first_page(file_path)
                if detected_year:
                    period = f"{period} {detected_year}"
                logging.info(f"Normalized period: {period}")
            
            logging.info(f"Using normalized period filter: {period}")
            
            # Parse fieldList - it might be a JSON string or comma-separated string
            try:
                import json
                field_list_parsed = json.loads(fieldList)
                # Convert to lowercase as requested
                field_list_parsed = [term.lower().strip() for term in field_list_parsed if term.strip()]
            except (json.JSONDecodeError, TypeError):
                # Fallback to comma-separated parsing
                field_list_parsed = [f.strip().lower() for f in fieldList.split(',') if f.strip()]
            
            logging.info(f"Parsed fields: {field_list_parsed}")

            if not field_list_parsed:
                return format_error_response(file.filename, "No valid fields found in field list")
            
            # Extract financial terms
            extracted_data, table_headers, highlighted_pdf_path = extract_financial_terms(
                field_list_parsed, 
                processing_file, 
                start_page, 
                end_page,
                raw_date
            )

            print("\n>>> EXTRACTION RESULTS:")
            print(f"Number of terms extracted: {len(extracted_data)}")
            if extracted_data:
                print("\nExtracted Terms:")
                for term in extracted_data:
                    print(f"- {term.label}: {term.value} ({term.period}) ({term.date}) on page {term.page}")
                    # Log extraction result
                    extraction_logger.log_extraction_result(
                        term.label, 
                        term.value, 
                        getattr(term, 'confidence', 0.0),
                        "extraction"
                    )

            # After extract_financial_terms call
            if not extracted_data:
                logging.warning("No terms were extracted from the document")
                return format_error_response(
                    filename=file.filename, 
                    errorMessage="No matching terms found in document",
                    selected_terms=field_list_parsed  # Pass the parsed field list
                )

            logging.info(f"Extracted {len(extracted_data)} terms before filtering")
            
            # Update period filtering section
            if period.lower() != "all":
                filtered_data = []
                normalized_period = period.upper().strip()
                print(f"\n>>> Filtering for period: {normalized_period}")
                logging.info(f"Filtering terms for period: {normalized_period}")
                
                for term in extracted_data:
                    if not term.period:
                        logging.debug(f"Skipping term without period: {term.label}")
                        continue
                        
                    term_parts = term.period.split()
                    term_quarter = next((p for p in term_parts if p.startswith("Q")), None)
                    term_year = next((p for p in term_parts if p.isdigit() and len(p) == 4), None)
                    term_date = next((p for p in term_parts if re.match(r'\d{4}-\d{2}-\d{2}', p)), None)
                    
                    extracted_period_options = [
                        term.period,
                        f"{term_quarter} {term_year}" if term_quarter and term_year else None,
                        term_year,
                        term_date
                    ]
                    extracted_period_options = [p for p in extracted_period_options if p]
                    
                    logging.debug(f"Comparing {normalized_period} with options: {extracted_period_options}")
                    matches = difflib.get_close_matches(normalized_period, extracted_period_options, n=1, cutoff=0.8)
                    
                    if matches:
                        logging.info(f"Matched period {matches[0]} for term {term.label}")
                        filtered_data.append(term)
                    else:
                        logging.debug(f"No period match for term {term.label}")
                print(f"Terms after filtering: {len(filtered_data)}")
                if filtered_data:
                    print("\nFiltered Terms:")
                    for term in filtered_data:
                        print(f"- {term.label}: {term.value} ({term.period})")
            else:
                filtered_data = extracted_data
            
            if date:
                
                try:
                    print(f"- date: {date}")
                    normalized_user_date = normalize_date(date)
                    print(f"- normalized_user_date: {normalized_user_date}")
                    # Compute month range for robust month-level matching (works for DD/MM/YYYY, MM/YYYY, Month YYYY, Quarter)
                    try:
                        user_range = normalize_date(date, mode="range")
                        print(f"- user month range: {user_range}")
                    except Exception:
                        user_range = None
                    
                    # Handle different date formats from user input
                    user_date_parts = date.strip().split()
                    user_month = None
                    user_year = None
                    user_day = None
                    
                    # Extract components from user input
                    for part in user_date_parts:
                        part_lower = part.lower()
                        
                        # Check for quarter format FIRST (before month check)
                        quarter_match = re.match(r'^Q([1-4])/(\d{4})$', part)
                        if quarter_match:
                            quarter = int(quarter_match.group(1))
                            user_year = quarter_match.group(2)
                            print(f"- Detected quarter format: Q{quarter}/{user_year}")
                            continue
                        
                        # Check for day/month/year format FIRST (e.g., "1/03/2024")
                        day_month_year_match = re.match(r'^(\d{1,2})/(\d{1,2})/(\d{4})$', part)
                        if day_month_year_match:
                            user_day = day_month_year_match.group(1)    # "1"
                            user_month = day_month_year_match.group(2)  # "03"
                            user_year = day_month_year_match.group(3)   # "2024"
                            print(f"- Detected day/month/year format: {user_day}/{user_month}/{user_year}")
                            continue
                        
                        # Check for month-year format (e.g., "03/2024")
                        month_year_match = re.match(r'^(\d{1,2})/(\d{4})$', part)
                        if month_year_match:
                            user_month = month_year_match.group(1)  # "03"
                            user_year = month_year_match.group(2)   # "2024"
                            print(f"- Detected month-year format: {user_month}/{user_year}")
                            continue
                        # Check for month
                        if part_lower in ['january', 'jan', 'february', 'feb', 'march', 'mar', 'april', 'apr', 
                                        'may', 'june', 'jun', 'july', 'jul', 'august', 'aug', 'september', 'sep',
                                        'october', 'oct', 'november', 'nov', 'december', 'dec']:
                            user_month = part
                        # Check for year
                        elif re.match(r'^\d{4}$', part):
                            user_year = part
                        # Check for day
                        elif re.match(r'^\d{1,2}$', part) and 1 <= int(part) <= 31:
                            user_day = part
                    
                    print(f"- Extracted components - Month: {user_month}, Year: {user_year}, Day: {user_day}")
                    
                    # Debug: Show what we're looking for
                    if user_month and user_year and user_day:
                        print(f"- Looking for terms in month {user_month}, year {user_year} (day {user_day} is ignored for matching)")
                    elif user_month and user_year:
                        print(f"- Looking for terms in month {user_month}, year {user_year}")
                    elif user_year:
                        print(f"- Looking for terms in year {user_year}")
                    elif user_month:
                        print(f"- Looking for terms in month {user_month} (any year)")
                    
                    # Create different expected formats based on user input
                    expected_formats = []
                    
                    if user_month and user_year and user_day:
                        # Complete date: "June 30, 2024" -> expect exact match
                        expected_formats.append(f"{user_month} {user_day}, {user_year}")
                        expected_formats.append(f"{user_month} {user_day} {user_year}")
                        print(f"- Expecting complete date formats: {expected_formats}")
                    elif user_month and user_day:
                        # Month-Date: "June 30" -> expect month and day match (any year)
                        expected_formats.append(f"{user_month} {user_day}")
                        print(f"- Expecting month-date format: {expected_formats}")
                    elif user_month and user_year:
                        # Month-Year: "03/2024" -> expect month and year match
                        if user_month.isdigit():
                            # For numeric months like "03", use MM/YYYY format
                            expected_formats.append(f"{user_month}/{user_year}")
                        else:
                            # For text months like "June", use "June 2024" format
                            expected_formats.append(f"{user_month} {user_year}")
                        print(f"- Expecting month-year format: {expected_formats}")
                    elif user_year:
                        # Year only: "2024" -> expect year match
                        expected_formats.append(user_year)
                        print(f"- Expecting year format: {expected_formats}")
                    elif user_month:
                        # Month only: "June" -> expect month match (any year)
                        expected_formats.append(user_month)
                        print(f"- Expecting month format: {expected_formats}")
                    
                    exact_matches = []
                    
                    print(f"Filtering for date components: Month={user_month}, Year={user_year}, Day={user_day}")
                    print(f"Expected formats: {expected_formats}")

                    for term in extracted_data:
                        if term.date:
                            print(f"- term.date: {term.date}")
                            normalized_term_date = normalize_date(term.date)
                            print(f"- normalized_term_date: {normalized_term_date}")

                            if normalized_term_date:
                                # Initialize match flag once
                                term_matches = False

                                # First, if user provided a resolvable month range, do range-based match
                                if user_range and isinstance(user_range, tuple) and len(user_range) == 2:
                                    if user_range[0] <= normalized_term_date <= user_range[1]:
                                        term_matches = True
                                        print(f"  ✓ Month-range match: {normalized_term_date} in {user_range}")

                                # NEW: If term is a quarter/month range and user gave a specific date/month, accept when inside term range
                                try:
                                    term_range = normalize_date(term.date, mode="range")
                                except Exception:
                                    term_range = None

                                if not term_matches and term_range and isinstance(term_range, tuple) and len(term_range) == 2:
                                    # If user provided an exact day
                                    if normalized_user_date and isinstance(normalized_user_date, str):
                                        if term_range[0] <= normalized_user_date <= term_range[1]:
                                            term_matches = True
                                            print(f"  ✓ User-date-in-term-range match: {normalized_user_date} in {term_range}")
                                    # Or if both sides are ranges, check overlap
                                    if not term_matches and user_range and isinstance(user_range, tuple) and len(user_range) == 2:
                                        if user_range[0] <= term_range[1] and term_range[0] <= user_range[1]:
                                            term_matches = True
                                            print(f"  ✓ Range-overlap match: user {user_range} vs term {term_range}")
                                
                                # Check if term date matches any of the expected formats only if not already matched
                                if not term_matches:
                                    for expected_format in expected_formats:
                                        if user_month and user_year and user_day:
                                            # Complete date comparison
                                            if normalized_term_date == normalize_date(expected_format):
                                                term_matches = True
                                                print(f"  ✓ Complete date match: {normalized_term_date}")
                                                break
                                            # If no exact match, check if it's a year-only date with same year
                                            elif normalized_term_date and normalized_term_date.endswith('-01-01'):
                                                term_date_obj = datetime.strptime(normalized_term_date, "%Y-%m-%d")
                                                if str(term_date_obj.year) == user_year:
                                                    term_matches = True
                                                    print(f"  ✓ Year-only match: {term_date_obj.year} (from complete date)")
                                                    break
                                        elif user_month and user_day:
                                            # Month-Date comparison
                                            term_date_obj = datetime.strptime(normalized_term_date, "%Y-%m-%d")
                                            expected_month = datetime.strptime(f"2000 {user_month}", "%Y %B").month
                                            expected_day = int(user_day)
                                            if (term_date_obj.month == expected_month and 
                                                term_date_obj.day == expected_day):
                                                term_matches = True
                                                print(f"  ✓ Month-Date match: {term_date_obj.strftime('%B %d')}")
                                                break
                                        elif user_month and user_year:
                                            # Month-Year comparison
                                            term_date_obj = datetime.strptime(normalized_term_date, "%Y-%m-%d")
                                            # Normalize the expected format first
                                            expected_date_str = f"{user_month}/{user_year}" if user_month.isdigit() else f"{user_month} {user_year}"
                                            expected_normalized = normalize_date(expected_date_str)
                                            
                                            if expected_normalized and normalized_term_date:
                                                # Compare normalized dates
                                                expected_date_obj = datetime.strptime(expected_normalized, "%Y-%m-%d")
                                                if (term_date_obj.month == expected_date_obj.month and 
                                                    term_date_obj.year == expected_date_obj.year):
                                                    term_matches = True
                                                    print(f"  ✓ Month-Year match: {term_date_obj.strftime('%B %Y')}")
                                                    break
                                                # If no exact month-year match, check if it's a year-only date with same year
                                                elif normalized_term_date and normalized_term_date.endswith('-01-01'):
                                                    if str(term_date_obj.year) == user_year:
                                                        term_matches = True
                                                        print(f"  ✓ Year-only match: {term_date_obj.year} (from month-year)")
                                                        break
                                        elif user_year:
                                            # Year comparison
                                            term_date_obj = datetime.strptime(normalized_term_date, "%Y-%m-%d")
                                            if str(term_date_obj.year) == user_year:
                                                term_matches = True
                                                print(f"  ✓ Year match: {term_date_obj.year}")
                                                break
                                        elif user_month:
                                            # Month comparison (any year)
                                            term_date_obj = datetime.strptime(normalized_term_date, "%Y-%m-%d")
                                            expected_month = datetime.strptime(f"2000 {user_month}", "%Y %B").month
                                            if term_date_obj.month == expected_month:
                                                term_matches = True
                                                print(f"  ✓ Month match: {term_date_obj.strftime('%B')}")
                                                break

                                if term_matches:
                                    # Also check period consistency
                                   # Also check period consistency
                                    term_period_lower = term.period.lower().strip()
                                    # Check for year consistency
                                    period_year_match = re.search(r'\b(20\d{2})\b', term_period_lower)
                                    term_period_year = period_year_match.group(1) if period_year_match else None
                                    # Check for quarter consistency
                                    period_quarter_match = re.search(r'\bQ[1-4]\s*(20\d{2})?\b', term_period_lower)
                                    term_period_quarter = period_quarter_match.group(0).upper() if period_quarter_match else None

                                    is_period_consistent = False

                                    # Enhanced period consistency check
                                    if user_year and term_period_year == user_year:
                                        is_period_consistent = True
                                        print(f"  ✓ Period year consistent: {term_period_year}")
                                    elif user_year and period_quarter_match and user_year in term_period_quarter:
                                        is_period_consistent = True
                                        print(f"  ✓ Period quarter consistent: {term_period_quarter}")
                                    elif user_year and user_year in term_period_lower:
                                        is_period_consistent = True
                                        print(f"  ✓ Period contains expected year: {user_year}")
                                    elif not user_year or not term.period:
                                        # If no year specified or no period extracted, assume consistency
                                        is_period_consistent = True
                                        print(f"  ✓ Period consistency assumed")
                                    else:
                                        # NEW: Check if period contains the same month/year as the date
                                        if user_month and user_year:
                                            # Check if period contains the month (e.g., "Dec-23" contains "Dec" and "23")
                                            month_names = {
                                                '01': 'jan', '02': 'feb', '03': 'mar', '04': 'apr', '05': 'may', '06': 'jun',
                                                '07': 'jul', '08': 'aug', '09': 'sep', '10': 'oct', '11': 'nov', '12': 'dec'
                                            }
                                            month_name = month_names.get(user_month, '').lower()
                                            
                                            if (month_name in term_period_lower and user_year[-2:] in term_period_lower):
                                                is_period_consistent = True
                                                print(f"  ✓ Period month-year consistent: {term.period}")
                                            elif user_year in term_period_lower:
                                                is_period_consistent = True
                                                print(f"  ✓ Period year consistent: {term.period}")

                                    if is_period_consistent:
                                        exact_matches.append(term)
                                        print(f"  ✓ Term added to matches: {term.label} = {term.value}")
                                    else:
                                        print(f"  ✗ Date matches but period is inconsistent. Term period: {term.period}")

                    filtered_data = exact_matches
                except ValueError as e:
                    return format_error_response(file.filename, "Invalid date format. Use formats like 'June 30, 2024', 'June 30', 'June 2024', '2024', or 'June'.")
                        
            logging.info(f"After filtering: {len(filtered_data)} terms remaining")
            
            if filtered_data:
                print("\nFormatting response with filtered data:")
                for term in filtered_data:
                    print(f"- {term.label}: {term.value} ({term.period})")
                
                formatted_response = format_extracted_terms(
                    extracted_data=filtered_data,
                    all_extracted_data=extracted_data,  # Pass all data for valueArray
                    filename=file.filename,
                    selected_terms=field_list_parsed,
                    decimal_separator=decimalSeparator,
                    quarter_filter=period,
                    date=date,
                    period=period
                )
            else:
               
                print("\nNo date matches found - using fallback approach with all extracted data")
                print(f"Total extracted data available: {len(extracted_data)} terms")
                
                formatted_response = format_extracted_terms(
                    extracted_data=extracted_data,  # Use all data for fallback
                    all_extracted_data=extracted_data,  # Pass all data for valueArray
                    filename=file.filename,
                    selected_terms=field_list_parsed,
                    decimal_separator=decimalSeparator,
                    quarter_filter=period,
                    date=date,
                    period=period
                )
            
            if highlighted_pdf_path:
                highlighted_pdf_url = str(request.base_url) + f"static/{os.path.basename(highlighted_pdf_path)}"
               
                formatted_response[0]["highlighted_pdf_path"] = highlighted_pdf_url
            else:
                logging.warning("Highlighted PDF path is missing.")
            
            # Log the response
            extraction_logger.log_response(formatted_response)
            
            return formatted_response
        
        except Exception as e:
            error_response = format_error_response(file.filename, f"Error processing PDF: {str(e)}")
            extraction_logger.log_error(f"Error processing PDF: {str(e)}", e, "extraction")
            extraction_logger.log_response(error_response)
            return error_response
            
    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

rag_summarizer = RAGSummarizer()

@router.post("/summarize_document", response_model=CustomSummaryResponse)
async def summarize_pdf(
    file: UploadFile = File(...),
    query: str = Form(...)
):
    """
    Summarizes documents and answers questions in custom format with response time.
    
    - Query: Required question about the document
    - Returns: Custom format with reference, HTML answer, document name, and response time
    
    Supports PDF and text files.
    """
    start_time = time.time()
    
    # Log incoming request
    request_data = {
        "filename": file.filename,
        "query": query,
        "file_size": file.size if hasattr(file, 'size') else "unknown"
    }
    extraction_logger.log_request(request_data)
    
    if not file:
        raise HTTPException(
            status_code=400,
            detail="File is required"
        )

    try:
        content = await file.read()
        text = ""
        
        # Handle PDF files
        if file.filename.lower().endswith('.pdf'):
            temp_path = f"temp_{file.filename}"
            try:
                with open(temp_path, "wb") as f:
                    f.write(content)
                
                doc = fitz.open(temp_path)
                text = "\n".join(page.get_text() for page in doc)
                doc.close()
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        else:
            try:
                text = content.decode('utf-8')
            except UnicodeDecodeError:
                raise HTTPException(
                    status_code=400,
                    detail="File must be a PDF or UTF-8 encoded text file"
                )

        if not text.strip():
            end_time = time.time()
            response_time = round(end_time - start_time, 2)
            return CustomSummaryResponse(
                reference="",
                ans="No text content found in file",
                documentName=file.filename,
                responseTime=response_time
            )

        # Process text with RAG system
        success = rag_summarizer.process_text(text)
        if not success:
            end_time = time.time()
            response_time = round(end_time - start_time, 2)
            return CustomSummaryResponse(
                reference="",
                ans="Failed to process document content",
                documentName=file.filename,
                responseTime=response_time
            )

        # Generate custom response (timing is handled inside the method)
        logger.info(f"Processing query: {query}")
        response = rag_summarizer.generate_custom_response(query, file.filename)
        extraction_logger.log_response(response)
        return response

    except Exception as e:
        end_time = time.time()
        response_time = round(end_time - start_time, 2)
        logger.error(f"Error processing request: {str(e)}")
        error_response = CustomSummaryResponse(
            reference="",
            ans=f"Error processing request: {str(e)}",
            documentName=file.filename,
            responseTime=response_time
        )
        extraction_logger.log_error(f"Error processing request: {str(e)}", e, "summarization")
        extraction_logger.log_response(error_response)
        return error_response