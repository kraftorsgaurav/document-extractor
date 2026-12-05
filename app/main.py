from fastapi import FastAPI
from app.routers.extraction import router
# from app.utils.learning import ExtractionLearner
from app.monitoring.metrics import ExtractionMetrics
from contextlib import asynccontextmanager
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load the ML model
    metrics = ExtractionMetrics()
    # learner = ExtractionLearner()
    
    # Make them available to routes
    app.state.metrics = metrics
    # app.state.learner = learner
    
    yield  # Run the application
    
    # Shutdown: Save learned patterns
    try:
        # learner.save_patterns()
        metrics.log_performance()
        logging.info("Successfully saved learned patterns and metrics")
    except Exception as e:
        logging.error(f"Error saving patterns on shutdown: {e}")

# Create FastAPI app with lifespan
app = FastAPI(
    title="Financial Document Analysis API",
    description="API for analyzing financial documents and extracting relevant information",
    lifespan=lifespan
)

# Include router
app.include_router(router, tags=["extraction"])

@app.get("/")
def read_root():
    return {"message": "Document Extraction API is running!"}
