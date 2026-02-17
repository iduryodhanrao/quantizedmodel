# LLM Quantization and Inference

Quantize large language models to reduce memory usage and run local inference.

## Requirements

- Python 3.8+
- Hugging Face account (optional, for uploading models)

## Quick Start

### 1. Setup Environment

```bash
# Install dependencies
pip install -r requirements.txt

# Login to Hugging Face (optional, only needed for uploading)
hf auth login
```

### 2. Run Inference (Simplest Method)

```bash
python inference_simple.py
```

This uses the pre-quantized GPT-2 model and runs 3 examples.

## Usage Guide

### Quantize a Model

Edit `quantize_model.py` to set your model:

```python
MODEL_NAME = "gpt2"  # Options: gpt2, mistralai/Mistral-7B-v0.1, etc.
QUANTIZATION_TYPE = "4bit"  # Options: "4bit" or "8bit"
```

Run quantization:

```bash
python quantize_model.py
```

**Supported Models:**
- GPT-2 family: `gpt2`, `gpt2-medium`, `gpt2-large`
- Mistral: `mistralai/Mistral-7B-v0.1`
- Llama: `meta-llama/Llama-2-7b-hf`
- Phi: `microsoft/phi-2`
- Any Hugging Face causal LM model

### Upload to Hugging Face

Edit `upload_to_huggingface.py` to set your repository name:

```python
REPO_NAME = "my-quantized-llm"  # Your repository name
```

Run upload:

```bash
python upload_to_huggingface.py
```

### Run Inference

#### Local Inference (Recommended)

```bash
python inference_simple.py
```

This runs three examples using the quantized model locally.

#### Interactive Mode

```bash
python inference_local.py
```

Type prompts interactively and get AI responses.

#### Custom Inference

```python
from transformers import pipeline

generator = pipeline('text-generation', model='./quantized_llm_model')
result = generator("Your prompt here", max_new_tokens=50)
print(result[0]['generated_text'])
```

## Files

- **`quantize_model.py`** - Quantize models to 4-bit/8-bit
- **`upload_to_huggingface.py`** - Upload quantized models to HF Hub
- **`inference_simple.py`** - Simple inference examples
- **`inference_local.py`** - Interactive inference mode
- **`requirements.txt`** - Python dependencies

## Configuration

### Quantization Settings

In `quantize_model.py`:
- `MODEL_NAME`: Hugging Face model ID
- `QUANTIZATION_TYPE`: "4bit" or "8bit"
- `OUTPUT_DIR`: Where to save quantized model

### Memory Usage

| Model Size | Original | 4-bit | 8-bit |
|-----------|----------|-------|-------|
| 7B params | ~28 GB   | ~5 GB | ~8 GB |
| 13B params| ~52 GB   | ~9 GB | ~14 GB|

## Examples

### Load Local Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained('./quantized_llm_model')
tokenizer = AutoTokenizer.from_pretrained('./quantized_llm_model')

inputs = tokenizer("Hello", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0]))
```

### Load from Hugging Face Hub

```python
from transformers import pipeline

generator = pipeline('text-generation', model='username/model-name')
result = generator("Prompt", max_new_tokens=50)
print(result[0]['generated_text'])
```

## Troubleshooting

**CUDA out of memory:** Use 4-bit quantization or smaller model

**bitsandbytes error:** Ensure compatible version installed

**Model not found:** Check model ID and authentication


