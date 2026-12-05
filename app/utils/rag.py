from typing import List, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer, util
import torch
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging
import re
import faiss  # Add FAISS import
import gc     # Add garbage collection

class RAGSystem:
    def __init__(self):
        # Add device selection
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.model = SentenceTransformer('all-MiniLM-L6-v2').to(self.device)
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            self.model = None
            
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=50,
            length_function=len,
        )
        self.logger = logging.getLogger(__name__)
        
        # Add FAISS index
        self.use_faiss = True
        try:
            # Initialize FAISS index with proper dimension
            sample_embedding = self.model.encode("test text") if self.model else np.zeros(384)
            self.embedding_dim = len(sample_embedding)
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.stored_chunks = []  # To store chunks corresponding to index
        except Exception as e:
            self.logger.error(f"Failed to initialize FAISS: {str(e)}")
            self.use_faiss = False
            self.index = None
            
    # Add resource cleanup method
    def __del__(self):
        """Clean up resources when object is destroyed"""
        try:
            # Clear CUDA cache if it was used
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Clear stored chunks
            if hasattr(self, 'stored_chunks'):
                self.stored_chunks = []
            
            # Force garbage collection
            gc.collect()
        except Exception:
            pass

    # Keep existing preprocess_document unchanged
    def preprocess_document(self, text: str) -> List[str]:
        """
        Preprocess and chunk document with proper context preservation
        """
        try:
            # Add size check to prevent memory issues
            if text and len(text) > 1_000_000:  # If text is over 1MB
                self.logger.warning(f"Large document detected ({len(text)} chars), truncating")
                text = text[:1_000_000]
                
            # Clean text
            text = re.sub(r'\s+', ' ', text).strip()
            
            # Split into chunks with overlap
            chunks = self.text_splitter.split_text(text)
            
            self.logger.info(f"Document split into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            self.logger.error(f"Error in document preprocessing: {str(e)}")
            # Return empty list instead of raising
            return []

    # Keep create_embeddings with slight improvements
    def create_embeddings(self, chunks: List[str]) -> Tuple[torch.Tensor, List[str]]:
        """
        Create embeddings for document chunks
        """
        try:
            if not chunks or not self.model:
                return torch.tensor([]), []
                
            embeddings = self.model.encode(chunks, convert_to_tensor=True)
            
            # Add to FAISS index if enabled
            if self.use_faiss and self.index is not None:
                numpy_embeddings = embeddings.cpu().numpy()
                self.index.add(numpy_embeddings)
                self.stored_chunks.extend(chunks)
                self.logger.info(f"Added {len(chunks)} chunks to FAISS index")
                
            return embeddings, chunks
            
        except Exception as e:
            self.logger.error(f"Error creating embeddings: {str(e)}")
            return torch.tensor([]), []

    # Keep retrieve_relevant_chunks with FAISS option
    def retrieve_relevant_chunks(self, query: str, chunks: List[str], 
                               embeddings: torch.Tensor, k: int = 3) -> List[Tuple[str, float]]:
        """
        Retrieve most relevant chunks with similarity scores
        """
        try:
            if not query or not chunks or not self.model:
                return []
                
            query_embedding = self.model.encode(query, convert_to_tensor=True)
            
            # Use FAISS if available and loaded with data
            if self.use_faiss and self.index is not None and self.index.ntotal > 0:
                # Convert to numpy for FAISS
                query_numpy = query_embedding.cpu().numpy().reshape(1, -1)
                distances, indices = self.index.search(query_numpy, min(k, self.index.ntotal))
                
                results = []
                for i, idx in enumerate(indices[0]):
                    if 0 <= idx < len(self.stored_chunks):
                        # Convert distance to similarity score (lower distance = higher similarity)
                        similarity = 1.0 / (1.0 + distances[0][i])
                        results.append((self.stored_chunks[idx], similarity))
                return results
            
            # Fallback to original cosine similarity if FAISS not available
            cosine_scores = util.pytorch_cos_sim(query_embedding, embeddings)[0]
            
            top_k = min(k, len(chunks))
            top_indices = torch.topk(cosine_scores, k=top_k)[1]
            
            results = []
            for idx in top_indices:
                results.append((chunks[idx], float(cosine_scores[idx])))
                
            self.logger.info(f"Retrieved {len(results)} relevant chunks")
            return results
            
        except Exception as e:
            self.logger.error(f"Error in chunk retrieval: {str(e)}")
            return []  # Return empty list instead of raising

    # Keep validate_context_relevance with adaptive threshold
    def validate_context_relevance(self, context: str, query: str, threshold: float = 0.7) -> bool:
        """
        Validate if retrieved context is relevant to the query
        """
        try:
            if not context or not query or not self.model:
                return True  # Default to True if we can't validate
                
            # Add adaptive threshold based on query length
            adaptive_threshold = max(0.5, min(0.8, threshold - (len(query) / 200)))
            
            context_embedding = self.model.encode(context, convert_to_tensor=True)
            query_embedding = self.model.encode(query, convert_to_tensor=True)
            
            similarity = util.pytorch_cos_sim(query_embedding, context_embedding)[0][0]
            return float(similarity) >= adaptive_threshold
            
        except Exception as e:
            self.logger.error(f"Error in context validation: {str(e)}")
            return True  # Default to True to avoid blocking extraction

    # Keep format_context unchanged
    def format_context(self, chunks: List[Tuple[str, float]], max_length: int = 2000) -> str:
        """
        Format retrieved chunks into context with length limit
        """
        try:
            context = ""
            current_length = 0
            
            for chunk, score in chunks:
                chunk_length = len(chunk.split())
                if current_length + chunk_length > max_length:
                    break
                    
                context += f"[Score: {score:.2f}] {chunk}\n\n"
                current_length += chunk_length
                
            return context.strip()
            
        except Exception as e:
            self.logger.error(f"Error formatting context: {str(e)}")
            return ""  # Return empty string instead of raising

    # Keep extract_answer with better error handling
    def extract_answer(self, query: str, document_text: str) -> Tuple[Optional[str], float]:
        """
        Main function to extract answer from document
        """
        try:
            # Preprocess document
            chunks = self.preprocess_document(document_text)
            if not chunks:
                return None, 0.0
                
            # Create embeddings
            embeddings, chunks = self.create_embeddings(chunks)
            if len(embeddings) == 0:
                return None, 0.0
                
            # Retrieve relevant chunks
            relevant_chunks = self.retrieve_relevant_chunks(query, chunks, embeddings)
            if not relevant_chunks:
                return None, 0.0
                
            # Format context
            context = self.format_context(relevant_chunks)
            
            # Validate context relevance
            if not self.validate_context_relevance(context, query):
                return None, 0.0
                
            # Return the most relevant chunk as answer
            best_chunk, score = relevant_chunks[0]
            return best_chunk, score
            
        except Exception as e:
            self.logger.error(f"Error in answer extraction: {str(e)}")
            return None, 0.0

    # Add search method for consistency with unified_extraction_decision
    def search(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
        """
        Search for relevant chunks using existing FAISS index
        """
        try:
            if not query or not self.model or (self.use_faiss and (not self.index or self.index.ntotal == 0)):
                return []
                
            query_embedding = self.model.encode(query, convert_to_tensor=True)
            
            # Use FAISS for search
            if self.use_faiss and self.index and self.index.ntotal > 0:
                query_numpy = query_embedding.cpu().numpy().reshape(1, -1)
                k = min(k, self.index.ntotal)
                distances, indices = self.index.search(query_numpy, k)
                
                results = []
                for i, idx in enumerate(indices[0]):
                    if 0 <= idx < len(self.stored_chunks):
                        results.append((self.stored_chunks[idx], float(distances[0][i])))
                return results
                
            # If FAISS not available or no chunks indexed
            return []
            
        except Exception as e:
            self.logger.error(f"Error in search: {str(e)}")
            return []

# Keep singleton instance for backward compatibility
rag_system = RAGSystem()