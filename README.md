# LLM Quantization and Deployment Guide

Complete guide to quantize an LLM model, upload to Hugging Face, and use it for inference via API.

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Quantize the Model](#step-1-quantize-the-model)
4. [Upload to Hugging Face](#step-2-upload-to-hugging-face)
5. [Run Inference via API](#step-3-run-inference-via-api)
6. [Advanced Options](#advanced-options)

---

## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for quantization)
- Hugging Face account ([sign up here](https://huggingface.co/join))
- Hugging Face token ([get one here](https://huggingface.co/settings/tokens))

---

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Login to Hugging Face

```bash
hf auth login
```

Enter your Hugging Face token when prompted.

---

## Step 1: Quantize the Model

### Edit Configuration

Open `quantize_model.py` and configure:

```python
MODEL_NAME = "gpt2"  # Change to your desired model
QUANTIZATION_TYPE = "4bit"  # Options: "4bit" or "8bit"
OUTPUT_DIR = "./quantized_llm_model"
```

### Supported Models

- **GPT-2**: `gpt2`, `gpt2-medium`, `gpt2-large`
- **LLaMA**: `meta-llama/Llama-2-7b-hf` (requires approval)
- **Mistral**: `mistralai/Mistral-7B-v0.1`
- **Phi**: `microsoft/phi-2`
- Any compatible Hugging Face model

### Run Quantization

```bash
python quantize_model.py
```

**Expected Output:**
```
Starting quantization of gpt2...
Quantization type: 4bit
Loading tokenizer...
Loading and quantizing model...
Saving quantized model to ./quantized_llm_model...
✓ Quantized model saved successfully!

Testing quantized model inference...
Prompt: The future of artificial intelligence is
Generated text: The future of artificial intelligence is...
```

### What Happens During Quantization?

1. **Loads** the original model from Hugging Face
2. **Applies** 4-bit or 8-bit quantization using bitsandbytes
3. **Saves** the quantized model locally
4. **Tests** inference to verify the model works

### Memory Requirements

| Model Size | Original RAM | 4-bit Quantized | 8-bit Quantized |
|-----------|--------------|-----------------|-----------------|
| 7B params | ~28 GB       | ~4-5 GB         | ~7-8 GB         |
| 13B params| ~52 GB       | ~8-9 GB         | ~13-14 GB       |

---

## Step 2: Upload to Hugging Face

### Edit Configuration

Open `upload_to_huggingface.py` and configure:

```python
LOCAL_MODEL_PATH = "./quantized_llm_model"
REPO_NAME = "my-quantized-llm"  # Choose a unique name
PRIVATE = False  # Set True for private repo
```

### Run Upload

```bash
python upload_to_huggingface.py
```

**Expected Output:**
```
============================================================
Uploading Quantized Model to Hugging Face Hub
============================================================
✓ Logged in as: your-username
Repository ID: your-username/my-quantized-llm
Creating repository 'my-quantized-llm'...
✓ Repository created/verified
Uploading model from ./quantized_llm_model...
✓ Model uploaded successfully!
✓ Model card created

============================================================
Upload Complete!
============================================================

📦 Your model is now available at:
   https://huggingface.co/your-username/my-quantized-llm
```

### What Gets Uploaded?

- ✅ Model weights (quantized)
- ✅ Tokenizer files
- ✅ Configuration files
- ✅ README (model card)

---

## Step 3: Run Inference via API

### Option A: Using Inference API (Serverless)

#### Configure the Script

Open `inference_api.py` and update:

```python
MODEL_ID = "your-username/my-quantized-llm"  # Your uploaded model
```

#### Set Your Token

**Option 1: Environment Variable (Recommended)**
```bash
# Windows PowerShell
$env:HF_TOKEN = "hf_your_token_here"

# Linux/Mac
export HF_TOKEN="hf_your_token_here"
```

**Option 2: Directly in Script**
```python
HF_TOKEN = "hf_your_token_here"  # In inference_api.py
```

#### Run Inference

```bash
python inference_api.py
```

**Expected Output:**
```
============================================================
Hugging Face Inference API - Examples
============================================================
Model: your-username/my-quantized-llm

============================================================
Example 1: Simple Text Generation
============================================================
Prompt: The future of artificial intelligence is
Generating...

Response:
[
  {
    "generated_text": "bright and full of possibilities..."
  }
]
```

### Option B: Using Python Directly

```python
import requests

API_URL = "https://router.huggingface.co/models/your-username/my-quantized-llm"
headers = {"Authorization": "Bearer YOUR_HF_TOKEN"}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

output = query({"inputs": "Hello, how are you?"})
print(output)
```

### Option C: Load Model Locally

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "your-username/my-quantized-llm"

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

---

## Advanced Options

### 1. Different Quantization Methods

#### GPTQ Quantization (More Accurate)

```python
from transformers import AutoModelForCausalLM, GPTQConfig

quantization_config = GPTQConfig(bits=4, dataset="c4", tokenizer=tokenizer)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto"
)
```

#### AWQ Quantization (Faster Inference)

```bash
pip install autoawq
```

```python
from awq import AutoAWQForCausalLM

model = AutoAWQForCausalLM.from_pretrained(MODEL_NAME)
model.quantize(tokenizer, quant_config={"zero_point": True, "q_group_size": 128})
```

### 2. Custom Inference Parameters

Adjust these in `inference_api.py`:

```python
result = query_inference_api(
    prompt="Your prompt here",
    max_new_tokens=200,      # More tokens = longer output
    temperature=0.7,         # 0.1-0.5: focused, 0.7-1.0: creative
    top_p=0.9,              # Nucleus sampling threshold
    top_k=50,               # Top-k sampling
    repetition_penalty=1.2  # Prevent repetition (>1.0)
)
```

### 3. Batch Inference

```python
prompts = [
    "Translate to French: Hello",
    "Summarize: Long text here...",
    "Generate code: fibonacci function"
]

for prompt in prompts:
    result = query_inference_api(prompt)
    print(result)
```

### 4. Monitor API Usage

Check your usage at: https://huggingface.co/settings/billing

---

## Troubleshooting

### Issue: "Model not found"
- Make sure you're logged in: `hf auth login`
- Verify the model ID is correct
- Check if the model is private (need token)

### Issue: "CUDA out of memory"
- Use 4-bit quantization instead of 8-bit
- Reduce batch size
- Use a smaller model

### Issue: "bitsandbytes not working"
- Windows users: Install from [here](https://github.com/jllllll/bitsandbytes-windows-webui/releases)
- Linux: `pip install bitsandbytes`

### Issue: "API rate limited"
- Wait a few minutes between requests
- Consider using local inference
- Upgrade to Pro plan for higher limits

---

## 📚 Resources

- [Hugging Face Documentation](https://huggingface.co/docs)
- [Transformers Quantization Guide](https://huggingface.co/docs/transformers/quantization)
- [bitsandbytes Documentation](https://github.com/TimDettmers/bitsandbytes)
- [Inference API Documentation](https://huggingface.co/docs/api-inference)

---

## 🎯 Quick Start Summary

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Login to Hugging Face
hf auth login

# 3. Quantize model
python quantize_model.py

# 4. Upload to Hugging Face
python upload_to_huggingface.py

# 5. Run inference
python inference_api.py
```

---

## License

This project is licensed under the MIT License.
