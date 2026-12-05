import logging
import inspect
import traceback
import os
import sys
import io
from datetime import datetime
from contextlib import contextmanager

class ExtractionLogger:
    """Enhanced logging for financial extraction processes."""
    
    def __init__(self, name="extraction_framework", log_dir="logs"):
        self.logger = logging.getLogger(name)
        
        # Create log directory if it doesn't exist
        os.makedirs(log_dir, exist_ok=True)
        
        # Set up file handler with daily rotation
        log_file = os.path.join(log_dir, f"{name}_{datetime.now().strftime('%Y%m%d')}.log")
        file_handler = logging.FileHandler(log_file)
        
        # Create a formatter with more information
        formatter = logging.Formatter(
            '%(asctime)s [%(levelname)s] - %(filename)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(formatter)
        
        # Add handlers if they don't exist already
        if not self.logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            
            self.logger.addHandler(console_handler)
            self.logger.addHandler(file_handler)
            self.logger.setLevel(logging.INFO)
    
    def log_extraction_attempt(self, term, context, method, result=None, confidence=None):
        """Log an extraction attempt with detailed information."""
        caller_frame = inspect.currentframe().f_back
        caller_file = caller_frame.f_code.co_filename
        caller_line = caller_frame.f_lineno
        
        msg = f"EXTRACTION - Term: {term}, Method: {method}"
        if result is not None:
            msg += f", Result: {result}"
        if confidence is not None:
            msg += f", Confidence: {confidence:.2f}"
        
        self.logger.info(f"{msg} [from {os.path.basename(caller_file)}:{caller_line}]")
        
        # Truncate long contexts for logging
        if context and len(context) > 200:
            truncated_context = context[:200] + "..."
            self.logger.debug(f"Context: {truncated_context}")
        else:
            self.logger.debug(f"Context: {context}")
    
    def log_error(self, message, exception=None, component="extraction"):
        """Log an error with enhanced details"""
        if exception:
            tb = traceback.format_exc()
            self.logger.error(f"{component.upper()} ERROR - {message}: {str(exception)}\n{tb}")
        else:
            self.logger.error(f"{component.upper()} ERROR - {message}")
    
    def log_rag_operation(self, operation, query=None, results=None, chunks_found=None):
        """Log RAG-specific operations"""
        log_msg = f"RAG {operation}"
        if query:
            log_msg += f" - Query: {query}"
        if chunks_found is not None:
            log_msg += f" - Chunks found: {chunks_found}"
        
        self.logger.info(log_msg)
        
        if results and len(results) > 0:
            for i, (chunk, score) in enumerate(results[:2]):  # Log only first 2
                truncated_chunk = chunk[:100] + "..." if len(chunk) > 100 else chunk
                self.logger.debug(f"Result {i+1}: Score={score:.4f}, Text={truncated_chunk}")
    
    def log_request(self, request_data):
        """Log incoming request details with all parameters"""
        self.logger.info("=" * 80)
        self.logger.info("📥 USER INPUT REQUEST")
        self.logger.info("=" * 80)
        self.logger.info(f"Filename: {request_data.get('filename', 'unknown')}")
        self.logger.info(f"Field List: {request_data.get('fieldList', 'none')}")
        self.logger.info(f"Pages: {request_data.get('pages', 'all')}")
        self.logger.info(f"Period: {request_data.get('period', 'none')}")
        self.logger.info(f"Date: {request_data.get('date', 'none')}")
        self.logger.info(f"Decimal Separator: {request_data.get('decimalSeparator', '.')}")
        self.logger.info(f"Model ID: {request_data.get('modelId', 'none')}")
        self.logger.info(f"File Password: {'***' if request_data.get('filePassword') else 'none'}")
        self.logger.info(f"File Size: {request_data.get('file_size', 'unknown')} bytes")
        self.logger.info("=" * 80)
    
    def log_response(self, response_data):
        """Log outgoing response details - simplified"""
        if isinstance(response_data, list) and len(response_data) > 0:
            response = response_data[0]
            status = response.get('status', 'unknown')
            fields_count = len(response.get('fields', {}))
            self.logger.info(f"RESPONSE: {status} | Fields extracted: {fields_count}")
        else:
            self.logger.info(f"RESPONSE: {response_data}")
    
    def log_model_context(self, term, context, model_input, model_output, confidence=None):
        """Log model input/output context for debugging"""
        self.logger.info(f"MODEL: {term} | Input: {model_input[:100]}... | Output: {model_output} | Confidence: {confidence}")
    
    def log_model_debug(self, prompt, context, input_text, model_answer):
        """Log model debug information"""
        self.logger.info("=" * 80)
        self.logger.info("🧠 DEBUG: Final Prompt Sent to Model")
        self.logger.info("=" * 80)
        self.logger.info(prompt)
        
        self.logger.info("\n📄 DEBUG: Raw Context Window (Post-Truncation)")
        self.logger.info("=" * 80)
        self.logger.info(context)
        
        self.logger.info(f"\nInput text: {input_text}")
        self.logger.info(f"Model Answer: {model_answer}")
        self.logger.info("=" * 80)
    
    def log_extraction_result(self, term, value, confidence, method="extraction"):
        """Log extraction result"""
        self.logger.info(f"EXTRACTED: {term} = {value} (confidence: {confidence:.2f}) [{method}]")

# Create global instance for use across the application
extraction_logger = ExtractionLogger()