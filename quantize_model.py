"""
Quantize an LLM model using bitsandbytes or AutoGPTQ
This script demonstrates quantizing a Hugging Face LLM model to 4-bit or 8-bit precision
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os

# Configuration
MODEL_NAME = "gpt2"  # You can use "meta-llama/Llama-2-7b-hf", "mistralai/Mistral-7B-v0.1", etc.
OUTPUT_DIR = "./quantized_llm_model"
QUANTIZATION_TYPE = "4bit"  # Options: "4bit" or "8bit"

print(f"Starting quantization of {MODEL_NAME}...")
print(f"Quantization type: {QUANTIZATION_TYPE}")

# Configure quantization
if QUANTIZATION_TYPE == "4bit":
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",  # Normal Float 4-bit
        bnb_4bit_use_double_quant=True,  # Nested quantization for better memory efficiency
    )
elif QUANTIZATION_TYPE == "8bit":
    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,
    )
else:
    raise ValueError("QUANTIZATION_TYPE must be '4bit' or '8bit'")

# Load tokenizer
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load model with quantization
print("Loading and quantizing model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto",  # Automatically distribute model across available devices
    trust_remote_code=True,
)

# Save quantized model
print(f"Saving quantized model to {OUTPUT_DIR}...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"✓ Quantized model saved successfully!")
print(f"Model size comparison:")
print(f"  Original model: Check on Hugging Face")
print(f"  Quantized model location: {OUTPUT_DIR}")

# Test inference with quantized model
print("\n" + "="*50)
print("Testing quantized model inference...")
print("="*50)

test_prompt = "The future of artificial intelligence is"
inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)

print(f"\nPrompt: {test_prompt}")
print("Generating response...")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"\nGenerated text:\n{generated_text}")

print("\n" + "="*50)
print("Quantization complete!")
print(f"Next steps:")
print(f"1. Upload to Hugging Face using: python upload_to_huggingface.py")
print(f"2. Run inference using API: python inference_api.py")
print("="*50)