"""
Upload quantized model to Hugging Face Hub
Make sure you are logged in: hf auth login
"""
from huggingface_hub import HfApi, create_repo
import os

# Configuration
LOCAL_MODEL_PATH = "./quantized_llm_model"  # Path to your quantized model
REPO_NAME = "my-quantized-llm"  # Name for your repository on Hugging Face
REPO_TYPE = "model"  # Type of repository (model, dataset, or space)
PRIVATE = False  # Set to True if you want a private repository

print("="*60)
print("Uploading Quantized Model to Hugging Face Hub")
print("="*60)

# Initialize Hugging Face API
api = HfApi()

# Get user information
try:
    user_info = api.whoami()
    username = user_info["name"]
    print(f"✓ Logged in as: {username}")
except Exception as e:
    print(f"✗ Error: Not logged in to Hugging Face")
    print(f"  Please run: hf auth login")
    exit(1)

# Create repository (or get existing one)
repo_id = f"{username}/{REPO_NAME}"
print(f"\nRepository ID: {repo_id}")

try:
    print(f"Creating repository '{REPO_NAME}'...")
    create_repo(
        repo_id=repo_id,
        repo_type=REPO_TYPE,
        private=PRIVATE,
        exist_ok=True  # Don't fail if repository already exists
    )
    print(f"✓ Repository created/verified: {repo_id}")
except Exception as e:
    print(f"✗ Error creating repository: {e}")
    exit(1)

# Upload the model files
print(f"\nUploading model from {LOCAL_MODEL_PATH}...")
try:
    api.upload_folder(
        folder_path=LOCAL_MODEL_PATH,
        repo_id=repo_id,
        repo_type=REPO_TYPE,
        commit_message="Upload quantized LLM model"
    )
    print(f"✓ Model uploaded successfully!")
except Exception as e:
    print(f"✗ Error uploading model: {e}")
    exit(1)

# Create a model card (README.md)
model_card_content = f"""---
language: en
license: apache-2.0
tags:
- quantized
- transformers
- text-generation
---

# {REPO_NAME}

This is a quantized version of an LLM model, optimized for efficient inference.

## Model Details

- **Quantization**: 4-bit or 8-bit using bitsandbytes
- **Framework**: Transformers
- **Use Case**: Text generation with reduced memory footprint

## Usage

### Load the model locally

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "{repo_id}"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    trust_remote_code=True
)

prompt = "Hello, how are you?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Inference API

You can also use the Hugging Face Inference API:

```python
import requests

API_URL = "https://router.huggingface.co/models/{repo_id}"
headers = {{"Authorization": "Bearer YOUR_HF_TOKEN"}}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

output = query({{"inputs": "The future of AI is"}})
print(output)
```

## Limitations

- This model is quantized and may have slightly reduced accuracy compared to the original model
- Designed for efficient inference rather than fine-tuning

## License

Licensed under Apache 2.0
"""

print("\nCreating model card (README.md)...")
try:
    api.upload_file(
        path_or_fileobj=model_card_content.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type=REPO_TYPE,
        commit_message="Add model card"
    )
    print(f"✓ Model card created")
except Exception as e:
    print(f"⚠ Warning: Could not create model card: {e}")

print("\n" + "="*60)
print("Upload Complete!")
print("="*60)
print(f"\n📦 Your model is now available at:")
print(f"   https://huggingface.co/{repo_id}")
print(f"\n💡 Next steps:")
print(f"   1. Visit the model page to verify the upload")
print(f"   2. Use the Inference API with: python inference_api.py")
print(f"   3. Share your model with the community!")
print("="*60)
