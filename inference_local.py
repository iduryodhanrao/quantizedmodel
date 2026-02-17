"""
Local inference script - Load and run the quantized model locally
Alternative to API-based inference
"""
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# Configuration
MODEL_PATH = "./quantized_llm_model"  # Local path to your quantized model
# OR use from Hugging Face Hub:
# MODEL_PATH = "your-username/my-quantized-llm"

print("="*60)
print("Local Inference with Quantized Model")
print("="*60)

# Load tokenizer
print(f"\nLoading tokenizer from {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Load quantized model
print(f"Loading quantized model from {MODEL_PATH}...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    trust_remote_code=True,
)

print("✓ Model loaded successfully!")
print(f"Device: {model.device}")
print(f"Model dtype: {model.dtype}")

# Interactive inference loop
print("\n" + "="*60)
print("Interactive Inference Mode")
print("Type 'quit' or 'exit' to stop")
print("="*60 + "\n")

while True:
    # Get user input
    prompt = input("Enter your prompt: ").strip()
    
    if prompt.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break
    
    if not prompt:
        continue
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate response
    print("\nGenerating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode and print response
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("\n" + "-"*60)
    print("Generated Text:")
    print("-"*60)
    print(generated_text)
    print("-"*60 + "\n")
