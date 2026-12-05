from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

app = FastAPI()

# Load model and tokenizer at startup
model_name = "Oxane_model"
tokenizer = T5Tokenizer.from_pretrained(model_name, use_fast=False)
model = T5ForConditionalGeneration.from_pretrained(model_name)

class GenerateRequest(BaseModel):
    input_text: str

@app.post("/generate")
async def new_pipeline(request: GenerateRequest):
    try:
        prompt = request.input_text
        formatted_input = f"Question: {prompt}"
        inputs = tokenizer(formatted_input, return_tensors="pt", truncation=True)
        outputs = model.generate(**inputs, max_length=128)
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return {"extracted_value": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) 