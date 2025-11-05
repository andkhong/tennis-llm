"""
Fine-tune Mistral-7B-v0.1 on Tennis Sports Data
Using QLoRA (Quantized Low-Rank Adaptation) for efficient training

Requirements:
pip install transformers datasets peft bitsandbytes accelerate pandas torch trl
"""

import os
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    pipeline
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
import json


def prepare_tennis_dataset(csv_files_pattern="tennis_atp_data/atp_matches_*.csv"):
    """
    Load and prepare tennis match data for training.
    Creates instruction-following format from match data.
    """
    import glob
    
    print("Loading tennis match data...")
    
    # Load all match CSV files
    csv_files = glob.glob(csv_files_pattern)
    
    if not csv_files:
        print(f"No CSV files found matching pattern: {csv_files_pattern}")
        print("Make sure to download the tennis data first!")
        return None
    
    all_matches = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            all_matches.append(df)
            print(f"✓ Loaded {csv_file}: {len(df)} matches")
        except Exception as e:
            print(f"✗ Error loading {csv_file}: {e}")
    
    if not all_matches:
        return None
    
    df = pd.concat(all_matches, ignore_index=True)
    print(f"\nTotal matches loaded: {len(df):,}")
    
    # Create training examples in instruction format
    training_data = []
    
    # Example 1: Match result queries
    for idx, row in df.iterrows():
        if idx >= 5000:  # Limit dataset size for faster training
            break
        
        # Skip rows with missing data
        if pd.isna(row.get('winner_name')) or pd.isna(row.get('loser_name')):
            continue
        
        # Format tournament and date info
        tournament = row.get('tourney_name', 'Unknown Tournament')
        date = row.get('tourney_date', 'Unknown Date')
        surface = row.get('surface', 'Unknown')
        score = row.get('score', 'Not available')
        
        # Create instruction-response pairs
        instruction = f"Who won the match between {row['winner_name']} and {row['loser_name']} at {tournament}?"
        response = f"{row['winner_name']} won the match against {row['loser_name']} at {tournament} on {date}. The match was played on {surface} surface. Final score: {score}."
        
        # FIX 1: Create the 'text' field that the trainer expects
        text = f"<s>[INST] {instruction} [/INST] {response}</s>"
        
        training_data.append({
            "instruction": instruction,
            "response": response,
            "text": text  # Added the formatted text field
        })
        
        # Add variation: surface query
        if idx % 3 == 0:  # Add variety
            instruction2 = f"What surface was the match between {row['winner_name']} and {row['loser_name']} played on at {tournament}?"
            response2 = f"The match was played on {surface} surface at {tournament}."
            text2 = f"<s>[INST] {instruction2} [/INST] {response2}</s>"
            
            training_data.append({
                "instruction": instruction2,
                "response": response2,
                "text": text2  # Added the formatted text field
            })
    
    print(f"Created {len(training_data)} training examples")
    
    # Convert to Hugging Face Dataset
    dataset = Dataset.from_list(training_data)
    
    return dataset


def format_instruction(sample):
    """
    Format the training sample as an instruction-following prompt.
    Uses Mistral's chat template format.
    """
    return f"""<s>[INST] {sample['instruction']} [/INST] {sample['response']}</s>"""


def train_mistral_on_tennis(
    model_name="mistralai/Mistral-7B-v0.1",
    dataset=None,
    output_dir="./mistral-tennis-finetuned",
    num_epochs=3,
    batch_size=4,
    learning_rate=2e-4,
    max_seq_length=512
):
    """
    Fine-tune Mistral-7B-v0.1 on tennis data using QLoRA.
    
    Parameters:
    -----------
    model_name : str
        Hugging Face model identifier
    dataset : Dataset
        Prepared training dataset
    output_dir : str
        Directory to save the fine-tuned model
    num_epochs : int
        Number of training epochs
    batch_size : int
        Training batch size (per device)
    learning_rate : float
        Learning rate for training
    max_seq_length : int
        Maximum sequence length
    """
    
    print("\n" + "="*60)
    print("MISTRAL-7B FINE-TUNING ON TENNIS DATA")
    print("="*60 + "\n")
    
    # Configure 4-bit quantization for memory efficiency
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    print("Step 1: Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    print("Step 2: Loading base model with 4-bit quantization...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    print("Step 3: Preparing model for training...")
    model = prepare_model_for_kbit_training(model)
    
    # Configure LoRA
    peft_config = LoraConfig(
        r=16,  # Rank
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    model = get_peft_model(model, peft_config)
    
    print("\nTrainable parameters:")
    model.print_trainable_parameters()
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        fp16=True,
        save_total_limit=3,
        logging_steps=10,
        save_strategy="epoch",
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        report_to="none",  # Change to "wandb" if you want to log to Weights & Biases
    )
    
    print("\nStep 4: Setting up trainer...")
    
    # FIX 2: Remove the problematic formatting function that was accessing 'text' as a list
    # The dataset already has the 'text' field properly formatted
    
    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        dataset_text_field="text",  # FIX 3: Specify the text field name directly
        max_seq_length=max_seq_length,  # FIX 4: Use the max_seq_length parameter
        tokenizer=tokenizer,  # FIX 5: Pass tokenizer explicitly
    )

    print("\nStep 5: Starting training...")
    print(f"Training on {len(dataset)} examples for {num_epochs} epochs")
    print(f"Total steps: {len(dataset) * num_epochs // (batch_size * 4)}\n")
    
    # Train the model
    trainer.train()
    
    print("\nStep 6: Saving fine-tuned model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n✓ Model saved to {output_dir}")
    print("="*60)
    
    return model, tokenizer


def test_model(model_path, tokenizer_path=None):
    """
    Load and test the fine-tuned model.
    """
    if tokenizer_path is None:
        tokenizer_path = model_path
    
    print("\nLoading fine-tuned model for testing...")
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    
    # Create pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=128,
        temperature=0.7,
    )
    
    # Test queries
    test_queries = [
        "Who won the match between Rafael Nadal and Roger Federer?",
        "What surface was the match played on?",
        "Tell me about recent tennis matches.",
    ]
    
    print("\nTesting the model:")
    print("="*60)
    
    for query in test_queries:
        prompt = f"<s>[INST] {query} [/INST]"
        result = pipe(prompt)
        print(f"\nQuery: {query}")
        print(f"Response: {result[0]['generated_text'][len(prompt):]}")
        print("-"*60)


def main():
    """
    Main execution function.
    """
    print("MISTRAL-7B TENNIS DATA FINE-TUNING")
    print("="*60)
    
    # Step 1: Prepare dataset
    print("\n1. PREPARING DATASET")
    print("-"*60)
    dataset = prepare_tennis_dataset()
    
    if dataset is None:
        print("\n❌ Failed to load dataset. Please ensure tennis CSV files are available.")
        print("Run the data download script first!")
        return
    
    print(f"\n✓ Dataset ready: {len(dataset)} examples")
    print(f"Sample: {dataset[0]}\n")
    
    # Step 2: Train the model
    print("\n2. TRAINING MODEL")
    print("-"*60)
    
    model, tokenizer = train_mistral_on_tennis(
        dataset=dataset,
        num_epochs=1,  # Start with 1 epoch for testing
        batch_size=2,  # Adjust based on your GPU memory
        output_dir="./mistral-tennis-finetuned"
    )
    
    # Step 3: Test the model
    print("\n3. TESTING MODEL")
    print("-"*60)
    test_model("./mistral-tennis-finetuned")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nYour fine-tuned model is saved in: ./mistral-tennis-finetuned")
    print("\nTo use it later:")
    print("  from transformers import AutoModelForCausalLM, AutoTokenizer")
    print("  model = AutoModelForCausalLM.from_pretrained('./mistral-tennis-finetuned')")
    print("  tokenizer = AutoTokenizer.from_pretrained('./mistral-tennis-finetuned')")

if __name__ == "__main__":
    main()