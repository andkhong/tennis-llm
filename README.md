# 🎾 Mistral-7B Tennis LLM

A fine-tuned Mistral-7B language model specialized in tennis match data using QLoRA (Quantized Low-Rank Adaptation).

## 📋 Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Modes](#usage-modes)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Model Details](#model-details)

---

## 🎯 Overview

This project provides a fine-tuned Mistral-7B model trained on tennis ATP match data. The model can answer questions about tennis matches, players, tournaments, surfaces, and scores.

**What makes this special:**
- ✅ Fine-tuned on real ATP tennis match data
- ✅ Uses QLoRA for efficient training (only 0.06% of parameters trained)
- ✅ Runs on consumer GPUs with 4-bit quantization
- ✅ Interactive chat interface included

---

## 💻 Requirements

### Hardware
- **Minimum**: 8GB GPU VRAM (e.g., RTX 3070, RTX 4060 Ti)
- **Recommended**: 12GB+ GPU VRAM (e.g., RTX 3090, RTX 4080)
- **CPU Alternative**: 32GB+ RAM (slower inference)

### Software
- Python 3.8 or higher
- CUDA 11.8+ (for GPU support)
- pip package manager

---

## 🚀 Installation

### Step 1: Clone or Download

Make sure you have these files:
```
mistral-tennis-finetuned/    # Your fine-tuned model directory
run_tennis_llm.py            # The inference script
README.md                     # This file
```

### Step 2: Install Dependencies

```bash
pip install torch transformers accelerate bitsandbytes
```

**Detailed package list:**
```bash
pip install torch>=2.0.0
pip install transformers>=4.35.0
pip install accelerate>=0.24.0
pip install bitsandbytes>=0.41.0  # For 4-bit quantization
```

### Step 3: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

Expected output:
```
PyTorch: 2.x.x
CUDA Available: True
```

---

## 🎮 Quick Start

### Basic Usage (Interactive Mode)

```bash
python run_tennis_llm.py
```

This launches an interactive chat where you can ask tennis questions:

```
You: Who won the match between Rafael Nadal and Roger Federer?
Model: Rafael Nadal won the match against Roger Federer...

You: What surface was it played on?
Model: The match was played on clay surface...
```

**Exit commands**: Type `quit`, `exit`, or `q` to end the session.

---

## 📖 Usage Modes

### 1. Interactive Chat Mode (Default)

**Perfect for**: Exploring the model, casual Q&A

```bash
python run_tennis_llm.py
```

**Features:**
- Real-time conversation
- Adjustable settings during runtime (type `settings`)
- Continuous back-and-forth dialogue

**Example session:**
```
You: Tell me about Wimbledon matches.
Model: [Response about Wimbledon]

You: settings
Current settings:
  max_new_tokens: 256
  temperature: 0.7
  ...

You: What about the French Open?
Model: [Response about French Open]
```

---

### 2. Single Query Mode

**Perfect for**: Scripting, automation, one-off questions

```bash
python run_tennis_llm.py --query "Who won the US Open final?"
```

**Output:**
```
Query: Who won the US Open final?
Response: [Model's answer]
```

**Use cases:**
- Testing the model
- Integrating with other scripts
- Batch processing via shell scripts

---

### 3. Batch Mode

**Perfect for**: Evaluating multiple questions at once

```bash
python run_tennis_llm.py --batch
```

Runs through predefined example questions and displays all results.

---

## ⚙️ Configuration

### Command-Line Arguments

```bash
python run_tennis_llm.py [OPTIONS]
```

| Option | Description | Default |
|--------|-------------|---------|
| `--model-path PATH` | Path to fine-tuned model | `./mistral-tennis-finetuned` |
| `--query "TEXT"` | Single query mode | None (interactive) |
| `--batch` | Run batch mode | False |
| `--max-tokens N` | Max tokens to generate | 256 |
| `--temperature F` | Sampling temperature (0.0-2.0) | 0.7 |

### Examples

**Custom model path:**
```bash
python run_tennis_llm.py --model-path /path/to/my/model
```

**Longer responses:**
```bash
python run_tennis_llm.py --max-tokens 512
```

**More creative responses:**
```bash
python run_tennis_llm.py --temperature 0.9
```

**More deterministic responses:**
```bash
python run_tennis_llm.py --temperature 0.3
```

---

### Generation Parameters Explained

#### Temperature (0.0 - 2.0)
- **0.1-0.3**: Very focused, deterministic, factual
- **0.7** (default): Balanced creativity and accuracy
- **1.0-1.5**: More creative and diverse responses
- **1.5+**: Very random, potentially incoherent

#### Max Tokens
- **128**: Short, concise answers
- **256** (default): Standard responses
- **512+**: Detailed, comprehensive answers

#### Top-p (0.0 - 1.0)
- Controls diversity via nucleus sampling
- Default: 0.9 (good balance)

---

## 🐛 Troubleshooting

### Issue: "CUDA out of memory"

**Solution 1** - Use CPU inference (slower):
```bash
CUDA_VISIBLE_DEVICES="" python run_tennis_llm.py
```

**Solution 2** - Reduce batch size in generation:
Edit `run_tennis_llm.py` and add `batch_size=1` parameter.

**Solution 3** - Use 8-bit quantization:
```python
# In load_model function, change to:
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    load_in_8bit=True,  # More memory efficient
)
```

---

### Issue: "No module named 'transformers'"

**Solution:**
```bash
pip install transformers accelerate
```

If still failing:
```bash
pip install --upgrade pip
pip install transformers==4.36.0 accelerate==0.25.0
```

---

### Issue: Model loads but gives nonsense responses

**Possible causes:**
1. **Training didn't complete** - Check if checkpoint exists
2. **Wrong model path** - Verify `--model-path` points to correct directory
3. **Corrupted model files** - Re-run training script

**Verify model files exist:**
```bash
ls -la mistral-tennis-finetuned/
```

Should contain:
- `adapter_config.json`
- `adapter_model.safetensors` (or `.bin`)
- `config.json`
- `tokenizer_config.json`
- `tokenizer.json`

---

### Issue: "ModuleNotFoundError: No module named 'bitsandbytes'"

**Solution for Linux:**
```bash
pip install bitsandbytes
```

**Solution for Windows:**
```bash
pip install bitsandbytes-windows
```

Or remove quantization (uses more VRAM):
```python
# Edit load_model() to remove quantization config
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
)
```

---

### Issue: Very slow inference

**Solutions:**

1. **Verify GPU usage:**
```python
python -c "import torch; print(torch.cuda.is_available())"
```

2. **Force GPU usage:**
```bash
CUDA_VISIBLE_DEVICES=0 python run_tennis_llm.py
```

3. **Check model device:**
In interactive mode, it prints: `Device: cuda:0` (should be cuda, not cpu)

---

## 📊 Model Details

### Architecture
- **Base Model**: Mistral-7B-v0.1
- **Fine-tuning Method**: QLoRA (4-bit quantization + LoRA adapters)
- **Parameters**: 7 billion (base) + ~4 million (trainable LoRA)
- **Rank**: 16
- **Target Modules**: q_proj, k_proj, v_proj, o_proj

### Training Data
- **Source**: ATP tennis match data
- **Format**: Instruction-following pairs
- **Examples**: ~5,000 match records
- **Topics**: Match results, surfaces, tournaments, scores

### Performance Characteristics
- **Memory**: ~7-8GB VRAM (with 4-bit quantization)
- **Inference Speed**: ~20-50 tokens/second (GPU dependent)
- **Context Length**: 512 tokens (configurable)

---

## 🎯 Example Queries

Great questions to ask the model:

```
Who won the match between Rafael Nadal and Roger Federer?
What surface was the match played on at Wimbledon?
Tell me about tennis matches at the French Open.
What was the score of the final?
Who are some famous tennis players?
Describe a match between Djokovic and Murray.
What tournaments are played on clay courts?
```

---

## 📁 Project Structure

```
.
├── mistral-tennis-finetuned/      # Fine-tuned model directory
│   ├── adapter_config.json        # LoRA configuration
│   ├── adapter_model.safetensors  # Trained LoRA weights
│   ├── config.json                # Model configuration
│   ├── tokenizer_config.json      # Tokenizer settings
│   └── tokenizer.json             # Tokenizer vocabulary
├── run_tennis_llm.py              # Main inference script
├── README.md                       # This file
└── train_mistral_tennis.py        # Training script (optional)
```

---

## 🔧 Advanced Usage

### Programmatic Usage

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load model
model = AutoModelForCausalLM.from_pretrained(
    "./mistral-tennis-finetuned",
    device_map="auto",
    torch_dtype=torch.float16
)
tokenizer = AutoTokenizer.from_pretrained("./mistral-tennis-finetuned")

# Generate response
prompt = "<s>[INST] Who won Wimbledon? [/INST]"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=128)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

### Integration with Web Apps

Use Flask or FastAPI to create an API:

```python
from flask import Flask, request, jsonify
# ... load model ...

app = Flask(__name__)

@app.route("/generate", methods=["POST"])
def generate():
    query = request.json["query"]
    response = generate_response(query, model, tokenizer)
    return jsonify({"response": response})

app.run(port=5000)
```

---

## 📝 Notes

- **First run**: Model loading takes 30-60 seconds
- **Warm-up**: First query may be slower
- **Context**: Model remembers conversation context within the session
- **Limitations**: Model is specialized for tennis data seen during training

---

## 🆘 Getting Help

If you encounter issues:

1. Check the [Troubleshooting](#troubleshooting) section
2. Verify all requirements are installed
3. Check GPU/CUDA availability
4. Review error messages carefully

---

## 📜 License

This project uses:
- **Mistral-7B**: Apache 2.0 License
- **Training code**: MIT License

---

## 🎉 Credits

- **Model**: Mistral AI (Mistral-7B-v0.1)
- **Fine-tuning**: QLoRA by Tim Dettmers et al.
- **Training Framework**: Hugging Face Transformers + TRL

---

**Enjoy chatting with your tennis LLM! 🎾🤖**
