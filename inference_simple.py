"""
Simple working inference example using Hugging Face models
This demonstrates local inference without API complications
"""
from transformers import pipeline
import warnings
warnings.filterwarnings('ignore')

# Configuration
MODEL_ID = "iduryodhanrao/my-quantized-llm" # Change to your model ID on Hugging Face Hub

print("="*60)
print("Hugging Face Local Inference - Examples")
print("="*60)
print(f"\nModel: {MODEL_ID}")
print("Loading model (this may take a moment)...\n")

# Initialize the text generation pipeline
generator = pipeline('text-generation', model=MODEL_ID, device=-1)  # device=-1 for CPU

print("✓ Model loaded successfully!\n")

# Example 1: Simple text generation
print("="*60)
print("Example 1: Simple Text Generation")
print("="*60)

prompt1 = "The future of artificial intelligence is"
print(f"Prompt: {prompt1}")
print("Generating...\n")

result1 = generator(
    prompt1,
    max_new_tokens=50,
    num_return_sequences=1,
    temperature=0.7,
    top_p=0.9,
    do_sample=True
)

print(f"Generated text:\n{result1[0]['generated_text']}\n")

# Example 2: Code generation
print("="*60)
print("Example 2: Code Generation")
print("="*60)

prompt2 = "def fibonacci(n):\n    "
print(f"Prompt: {prompt2}")
print("Generating...\n")

result2 = generator(
    prompt2,
    max_new_tokens=100,
    num_return_sequences=1,
    temperature=0.5,
    do_sample=True
)

print(f"Generated code:\n{result2[0]['generated_text']}\n")

# Example 3: Multiple completions
print("="*60)
print("Example 3: Creative Writing")
print("="*60)

prompt3 = "Once upon a time"
print(f"Prompt: {prompt3}")
print("Generating...\n")

result3 = generator(
    prompt3,
    max_new_tokens=60,
    num_return_sequences=1,
    temperature=0.8,
    do_sample=True
)

print(f"Story:\n{result3[0]['generated_text']}\n")

print("="*60)
print("Examples Complete!")
print("="*60)
print("\n💡 This is local inference - no API needed!")
print("  - Works offline after model is downloaded")
print("  - No rate limits or authentication required")
print("  - Change MODEL_ID to use your uploaded model")
print("="*60)
