import logging
import re
import torch
import time
from typing import Tuple, List, Optional, Dict, Any
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFacePipeline
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer

# Import from existing RAG modules
from app.config.config import MODEL_PATHS
from app.utils.rag_model_loader import get_embedding_model
from app.utils.rag import rag_system

logger = logging.getLogger(__name__)

class RAGSummarizer:
    """
    Enhanced RAG summarizer that integrates with existing RAG infrastructure.
    Uses shared embedding models but maintains specialized prompting for
    document summarization and Q&A.
    """
    
    def __init__(self):
        """Initialize the RAG summarizer with shared components"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Initializing RAGSummarizer on device: {self.device}")
        
        # Use the shared embedding model from rag_model_loader
        self.embeddings = get_embedding_model()
        
        # Vector store will be set when processing text
        self.vector_store = None
        
        # Initialize LLM with specialized parameters for summarization
        self.llm_pipeline = self._initialize_llm()
    
    def _initialize_llm(self) -> HuggingFacePipeline:
        """Initialize the language model pipeline optimized for summarization"""
        try:
            # Load a standard tokenizer that we know works with T5-based models
            tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
            
            # Load your custom model with safetensors support
            model_path = MODEL_PATHS["oxane_model"]
            logger.info(f"Loading custom model from: {model_path}")
            
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_path,
                use_safetensors=True,
                # device_map="auto" if torch.cuda.is_available() else None
            )
            
            # Create pipeline with separate tokenizer and model
            pipeline_instance = pipeline(
                task="text2text-generation",
                model=model,
                tokenizer=tokenizer,  # Use the standard tokenizer
                device=-1,
                max_length=800,  # Allow for longer summaries
                min_length=150,
                do_sample=True,
                temperature=0.2,  # Lower temperature for more factual responses
                top_p=0.9,
                repetition_penalty=1.2,
                num_return_sequences=1
            )
            
            if self.device == "cpu":
                pipeline_instance.model = pipeline_instance.model.to(torch.float32)
            
            return HuggingFacePipeline(
                pipeline=pipeline_instance,
                model_kwargs={}
            )
        except Exception as e:
            logger.error(f"Error initializing LLM pipeline: {str(e)}")
            raise
    
    def process_text(self, text: str) -> bool:
        """
        Process text for summarization and QA using shared preprocessing.
        
        Args:
            text: The document text to process
            
        Returns:
            bool: True if processing was successful
        """
        if not text:
            logger.warning("Empty text provided to process_text")
            return False
        
        try:
            # Use the shared preprocessing function from rag.py
            chunks = rag_system.preprocess_document(text)
            
            if not chunks or len(chunks) == 0:
                logger.warning("No chunks extracted from document")
                return False
            
            # Create a FAISS vector store for these chunks
            self.vector_store = FAISS.from_texts(chunks, self.embeddings)
            
            logger.info(f"Successfully processed document into {len(chunks)} chunks")
            return True
            
        except Exception as e:
            logger.error(f"Error in process_text: {str(e)}")
            return False
    
    def get_answer(self, question: str) -> Tuple[str, float]:
        """
        Get a detailed answer to a question based on document content.
        
        Args:
            question: The user's question
            
        Returns:
            tuple: (answer, confidence score)
        """
        if not self.vector_store:
            logger.warning("Vector store not initialized - call process_text first")
            return "", 0.0
            
        try:
            # Check if this is a value extraction query
            value_extraction = any(kw in question.lower() for kw in [
                "what is the value", "how much", "what was the", "tell me the value",
                "amount", "provide the figure", "number for", "value of"
            ])
            
            # Determine optimal number of chunks based on query complexity
            k = 3 if value_extraction else 5
            
            # Get relevant chunks from vector store
            docs = self.vector_store.similarity_search(question, k=k)
            if not docs:
                logger.warning(f"No relevant content found for question: {question}")
                return "", 0.0
            
            # Combine context
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Create appropriate prompt based on query type
            if value_extraction:
                prompt = f"""
                Based on the following document excerpt, answer the question precisely.
                If the document contains an exact value, provide only that specific value as your answer.
                If multiple values exist, clearly state which one answers the question and why.
                
                DOCUMENT CONTENT:
                {context}
                
                QUESTION: {question}
                
                ANSWER (provide only the exact value if possible):
                """
            else:
                prompt = f"""
                You are an expert financial analyst. Based on the following document excerpt, 
                provide a detailed, informative, and accurate answer to the question.
                
                DOCUMENT CONTENT:
                {context}
                
                QUESTION: {question}
                
                Your answer should be comprehensive and well-structured, citing specific numbers, 
                percentages, and facts from the document. If the information is not available 
                in the document, clearly state that fact rather than speculating.
                
                DETAILED ANSWER:
                """
            
            # Generate response
            response = self.llm_pipeline(prompt)
            response = response.strip()
            
            # Calculate confidence
            confidence = self._calculate_confidence(question, context, response)
            
            return response, confidence
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            return "", 0.0
    
    def _calculate_confidence(self, question: str, context: str, response: str) -> float:
        """
        Calculate confidence score for the response based on multiple factors
        
        Args:
            question: The query
            context: The retrieved context
            response: The generated response
            
        Returns:
            float: Confidence score between 0 and 1
        """
        # Base confidence
        confidence = 0.7
        
        # Factor 1: Question terms in context
        question_terms = set(re.findall(r'\b\w{4,}\b', question.lower()))
        context_terms = set(re.findall(r'\b\w{4,}\b', context.lower()))
        term_overlap = len(question_terms.intersection(context_terms)) / max(len(question_terms), 1)
        confidence += min(term_overlap * 0.2, 0.2)  # Up to 0.2 boost
        
        # Factor 2: Response length
        if 50 <= len(response) <= 500:
            confidence += 0.05  # Optimal length
        elif len(response) < 20:
            confidence -= 0.1  # Too short
        elif len(response) > 1000:
            confidence -= 0.05  # Too verbose
        
        # Factor 3: Contains numbers (important for financial documents)
        if re.search(r'\d[\d,.]*', response):
            confidence += 0.05
        
        return min(confidence, 0.98)  # Cap at 0.98

    def generate_document_summary(self) -> str:
        """
        Generates a comprehensive document summary using RAG techniques.
        
        Returns:
            str: Detailed document summary or empty string if generation fails
        """
        if not self.vector_store:
            logger.warning("Vector store not initialized - call process_text first")
            return ""
        
        try:
            # Extract key sections for comprehensive summary
            key_topics = [
                "What is this document about?",
                "What are the main financial highlights?",
                "What are the key metrics and figures mentioned?",
                "What is the company's performance?",
                "What time periods are covered?",
                "What are the important trends or year-over-year changes?",
                "What are the business outlook and future projections?"
            ]
            
            # Collect information on each topic
            sections = []
            for topic in key_topics:
                docs = self.vector_store.similarity_search(topic, k=3)
                if docs:
                    context = "\n".join([doc.page_content for doc in docs])
                    
                    # Create a detailed prompt for this section
                    prompt = f"""
                    Based on the following document excerpt, provide a detailed and accurate response to: "{topic}"
                    
                    DOCUMENT CONTENT:
                    {context}
                    
                    Provide a thorough, well-structured response with specific numbers and details from the document.
                    If the document doesn't contain relevant information for this question, respond with "Insufficient information".
                    """
                    
                    # Get response using the LLM
                    response = self.llm_pipeline(prompt)
                    if response and len(response.strip()) > 20 and "insufficient information" not in response.lower():
                        sections.append(response)
            
            if not sections:
                logger.warning("No meaningful sections could be generated for summary")
                return "Could not generate a meaningful summary. The document may not contain sufficient extractable information."
            
            # Create comprehensive summary from collected sections
            comprehensive_prompt = f"""
            Create a detailed, well-structured summary of this financial document based on the following extracted information.
            Present the information in a coherent narrative with clear sections.
            
            EXTRACTED INFORMATION:
            {' '.join(sections)}
            
            Your summary should:
            1. Start with an overview of what the document is about
            2. Present key financial metrics with their exact values
            3. Organize information by time periods and business segments
            4. Include any notable trends or comparisons mentioned
            5. End with any forward-looking statements or projections
            
            Focus on being comprehensive, accurate, and well-structured.
            """
            
            final_summary = self.llm_pipeline(comprehensive_prompt)
            return final_summary.strip()
            
        except Exception as e:
            logger.error(f"Error generating document summary: {str(e)}")
            return ""

    def generate_custom_response(self, question: str, document_name: str) -> Dict[str, Any]:
        """
        Generate response in the custom format the client wants with timing
        """
        start_time = time.time()
        
        if not self.vector_store:
            logger.warning("Vector store not initialized - call process_text first")
            return {
                "reference": "",
                "ans": "Unable to process document",
                "documentName": document_name,
                "responseTime": 0.0
            }
        
        try:
            # Get relevant chunks for reference
            docs = self.vector_store.similarity_search(question, k=5)
            reference_text = "\n".join([doc.page_content for doc in docs])
            
            # Create a specialized prompt for their format
            prompt = f"""
            Based on the following document content, answer the question in a detailed, structured format.
            
            DOCUMENT CONTENT:
            {reference_text}
            
            QUESTION: {question}
            
            Provide a comprehensive answer with:
            1. Clear headings and subheadings
            2. Bullet points for key information
            3. Specific details and examples from the document
            4. Professional financial document formatting
            5. Structured sections for easy reading
            
            Format your response with clear organization and professional language.
            """
            
            # Get the model response
            response = self.llm_pipeline(prompt)
            
            # Calculate response time
            end_time = time.time()
            response_time = round(end_time - start_time, 2)
            
            # Convert to HTML format with response time
            # html_response = self.convert_to_html_with_timing(response, response_time)
            
            return {
                "reference": reference_text,
                "ans": response,
                "documentName": document_name,
                "responseTime": response_time
            }
            
        except Exception as e:
            end_time = time.time()
            response_time = round(end_time - start_time, 2)
            logger.error(f"Error generating custom response: {str(e)}")
            return {
                "reference": "",
                "ans": f"Error processing request: {str(e)}",
                "documentName": document_name,
                "responseTime": response_time
            }

   