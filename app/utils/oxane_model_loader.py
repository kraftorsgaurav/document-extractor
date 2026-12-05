import logging
from app.utils.oxane_extractor import OxaneExtractor
from app.config.config import MODEL_PATHS  # Import from existing config

# Global variable to hold the oxane model instance
_oxane_model = None

def initialize_oxane_model(model_path=None):
    """
    Initialize the oxane model for table header extraction."""
    global _oxane_model

    if model_path is None:
        model_path = MODEL_PATHS["oxane_model"]

    try:
        _oxane_model = OxaneExtractor(model_path)
        logging.info(f"Oxane model initialized successfully from {model_path}")
        print(f"Oxane model initialized successfully from {model_path}")
        return _oxane_model
    except Exception as e:
        logging.error(f"Error initializing Oxane model: {e}")
        print(f"Error initializing Oxae model: {e}")
        _oxane_model = None
        return None

def get_oxane_model():
    """
    Get the initialized oxane model instance.
    
    Returns:
        OxaneExtractor: The Oxane model instance or None if not initialized
    """
    global _oxane_model
    if _oxane_model is None:
        return initialize_oxane_model()

    return _oxane_model

# Initialize the model when the module is imported
initialize_oxane_model() 