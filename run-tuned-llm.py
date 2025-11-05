"""
Run Fine-tuned Mistral-7B Tennis Model
Interactive script to chat with your tennis-trained LLM

Usage:
    python run_tennis_llm.py
    python run_tennis_llm.py --model-path ./custom-path
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import argparse
import sys


def load_model(model_path="./mistral-tennis-finetuned"):
    """
    Load the fine-tuned model and tokenizer.
    
    Parameters:
    -----------
    model_path : str
        Path to the fine-tuned model directory
    
    Returns:
    --------
    model, tokenizer : tuple
        Loaded model and tokenizer
    """
    print(f"\n{'='*60}")
    print("LOADING FINE-TUNED MISTRAL TENNIS MODEL")
    print(f"{'='*60}\n")
    
    print(f"Loading from: {model_path}")
    
    try:
        # Load tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load model with appropriate settings
        print("Loading model (this may take a moment)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        
        print("✓ Model loaded successfully!\n")
        
        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}")
        print(f"Device: {next(model.parameters()).device}")
        
        return model, tokenizer
    
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        print("\nMake sure:")
        print("  1. The model path is correct")
        print("  2. The model was saved properly after training")
        print("  3. You have enough memory/VRAM")
        sys.exit(1)


def generate_response(
    prompt, 
    model, 
    tokenizer, 
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    do_sample=True
):
    """
    Generate a response from the model.
    
    Parameters:
    -----------
    prompt : str
        User's question/prompt
    model : AutoModelForCausalLM
        The loaded model
    tokenizer : AutoTokenizer
        The loaded tokenizer
    max_new_tokens : int
        Maximum number of tokens to generate
    temperature : float
        Sampling temperature (higher = more random)
    top_p : float
        Nucleus sampling parameter
    do_sample : bool
        Whether to use sampling (vs greedy decoding)
    
    Returns:
    --------
    str : Generated response
    """
    # Format prompt in Mistral instruction format
    formatted_prompt = f"<s>[INST] {prompt} [/INST]"
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode and extract response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the model's response (after [/INST])
    if "[/INST]" in full_response:
        response = full_response.split("[/INST]")[-1].strip()
    else:
        response = full_response
    
    return response


def interactive_mode(model, tokenizer):
    """
    Run the model in interactive chat mode.
    """
    print(f"\n{'='*60}")
    print("INTERACTIVE TENNIS LLM CHAT")
    print(f"{'='*60}\n")
    print("Ask questions about tennis matches!")
    print("Type 'quit', 'exit', or 'q' to end the session.")
    print("Type 'settings' to adjust generation parameters.")
    print(f"{'-'*60}\n")
    
    # Default generation settings
    settings = {
        'max_new_tokens': 256,
        'temperature': 0.7,
        'top_p': 0.9,
        'do_sample': True
    }
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Check for exit commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye! 👋")
                break
            
            # Settings menu
            if user_input.lower() == 'settings':
                print(f"\nCurrent settings:")
                print(f"  max_new_tokens: {settings['max_new_tokens']}")
                print(f"  temperature: {settings['temperature']}")
                print(f"  top_p: {settings['top_p']}")
                print(f"  do_sample: {settings['do_sample']}")
                print("\nPress Enter to keep current settings or type new values.")
                
                # Update settings
                try:
                    new_max = input(f"  max_new_tokens [{settings['max_new_tokens']}]: ").strip()
                    if new_max:
                        settings['max_new_tokens'] = int(new_max)
                    
                    new_temp = input(f"  temperature [{settings['temperature']}]: ").strip()
                    if new_temp:
                        settings['temperature'] = float(new_temp)
                    
                    new_top_p = input(f"  top_p [{settings['top_p']}]: ").strip()
                    if new_top_p:
                        settings['top_p'] = float(new_top_p)
                    
                    print("\n✓ Settings updated!")
                except ValueError:
                    print("\n❌ Invalid input. Settings unchanged.")
                continue
            
            # Generate response
            print("\nModel: ", end="", flush=True)
            response = generate_response(
                user_input,
                model,
                tokenizer,
                **settings
            )
            print(response)
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error generating response: {e}\n")


def batch_mode(model, tokenizer, questions):
    """
    Run the model on a batch of predefined questions.
    """
    print(f"\n{'='*60}")
    print("BATCH INFERENCE MODE")
    print(f"{'='*60}\n")
    
    for i, question in enumerate(questions, 1):
        print(f"Question {i}: {question}")
        response = generate_response(question, model, tokenizer)
        print(f"Response: {response}")
        print(f"{'-'*60}\n")


def single_query_mode(model, tokenizer, query):
    """
    Run a single query and exit.
    """
    response = generate_response(query, model, tokenizer)
    print(f"\nQuery: {query}")
    print(f"Response: {response}\n")


def main():
    """
    Main execution function.
    """
    parser = argparse.ArgumentParser(
        description="Run fine-tuned Mistral tennis model"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./mistral-tennis-finetuned",
        help="Path to fine-tuned model directory"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Single query to run (non-interactive mode)"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run in batch mode with example questions"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model(args.model_path)
    print('model', model)
    
    # Run appropriate mode
    if args.query:
        # Single query mode
        single_query_mode(model, tokenizer, args.query)
    
    elif args.batch:
        # Batch mode with example questions
        example_questions = [
            "Who won the match between Rafael Nadal and Roger Federer?",
            "What surface was the match played on?",
            "Tell me about a tennis match at the US Open.",
            "Who are some famous tennis players?",
            "What's the score of the match?",
        ]
        batch_mode(model, tokenizer, example_questions)
    
    else:
        # Interactive mode (default)
        interactive_mode(model, tokenizer)


if __name__ == "__main__":
    main()