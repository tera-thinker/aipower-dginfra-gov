#!/usr/bin/env python3
"""
LLaMA-Factory Training Script

This script provides a flexible interface for training language models using LLaMA-Factory.
It supports various training methods including LoRA, QLoRA, and full fine-tuning.
"""

import argparse
import os
import yaml
from llamafactory.train.tuner import run_exp


def create_config(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    dataset: str = "alpaca_en_demo",
    training_method: str = "lora",
    output_dir: str = "./saves",
    learning_rate: float = 1e-4,
    num_epochs: int = 3,
    batch_size: int = 1,
    max_length: int = 2048,
    lora_rank: int = 8,
) -> dict:
    """Create training configuration dictionary."""
    
    config = {
        # Model configuration
        "model_name_or_path": model_name,
        "trust_remote_code": True,
        
        # Method configuration
        "stage": "sft",
        "do_train": True,
        "finetuning_type": training_method,
        
        # Dataset configuration
        "dataset": dataset,
        "template": "llama3",
        "cutoff_len": max_length,
        "max_samples": 1000,
        "overwrite_cache": True,
        "preprocessing_num_workers": 16,
        
        # Training arguments
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": 8,
        "lr_scheduler_type": "cosine",
        "logging_steps": 10,
        "warmup_steps": 0,
        "save_steps": 500,
        "learning_rate": learning_rate,
        "num_train_epochs": num_epochs,
        "max_grad_norm": 1.0,
        "quantization_bit": None,
        
        # Output configuration
        "output_dir": output_dir,
        "logging_dir": f"{output_dir}/logs",
        "save_strategy": "steps",
        "report_to": "none",
        
        # Performance optimization
        "bf16": True,
        "ddp_timeout": 180000000,
        "include_num_input_tokens_seen": True,
        
        # Evaluation
        "val_size": 0.1,
        "per_device_eval_batch_size": 1,
        "eval_strategy": "steps",
        "eval_steps": 500,
    }
    
    # Add LoRA specific configuration
    if training_method in ["lora", "qlora"]:
        config.update({
            "lora_rank": lora_rank,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "lora_target": "all",
        })
    
    # Add QLoRA specific configuration
    if training_method == "qlora":
        config.update({
            "quantization_bit": 4,
            "quantization_type": "nf4",
            "double_quantization": True,
        })
    
    return config


def main():
    parser = argparse.ArgumentParser(description="Train a language model using LLaMA-Factory")
    
    # Model arguments
    parser.add_argument(
        "--model", 
        type=str, 
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="Model name or path"
    )
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="alpaca_en_demo",
        help="Dataset name or path"
    )
    
    # Training arguments
    parser.add_argument(
        "--method", 
        type=str, 
        choices=["full", "freeze", "lora", "qlora"],
        default="lora",
        help="Training method"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="./saves/training_output",
        help="Output directory for model and logs"
    )
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=1,
        help="Per device training batch size"
    )
    parser.add_argument(
        "--max_length", 
        type=int, 
        default=2048,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--lora_rank", 
        type=int, 
        default=8,
        help="LoRA rank (only used with LoRA methods)"
    )
    
    # Configuration file
    parser.add_argument(
        "--config", 
        type=str,
        help="Path to YAML configuration file (overrides command line args)"
    )
    parser.add_argument(
        "--save_config", 
        type=str,
        help="Save configuration to YAML file"
    )
    
    args = parser.parse_args()
    
    # Load configuration from file if provided
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Loaded configuration from {args.config}")
    else:
        # Create configuration from command line arguments
        config = create_config(
            model_name=args.model,
            dataset=args.dataset,
            training_method=args.method,
            output_dir=args.output_dir,
            learning_rate=args.learning_rate,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            max_length=args.max_length,
            lora_rank=args.lora_rank,
        )
    
    # Save configuration if requested
    if args.save_config:
        os.makedirs(os.path.dirname(args.save_config) if os.path.dirname(args.save_config) else ".", exist_ok=True)
        with open(args.save_config, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"Configuration saved to {args.save_config}")
    
    # Create output directory
    os.makedirs(config["output_dir"], exist_ok=True)
    
    # Print configuration summary
    print("=" * 50)
    print("Training Configuration Summary")
    print("=" * 50)
    print(f"Model: {config['model_name_or_path']}")
    print(f"Dataset: {config['dataset']}")
    print(f"Method: {config['finetuning_type']}")
    print(f"Learning Rate: {config['learning_rate']}")
    print(f"Epochs: {config['num_train_epochs']}")
    print(f"Batch Size: {config['per_device_train_batch_size']}")
    print(f"Max Length: {config['cutoff_len']}")
    if config['finetuning_type'] in ['lora', 'qlora']:
        print(f"LoRA Rank: {config['lora_rank']}")
    print(f"Output Directory: {config['output_dir']}")
    print("=" * 50)
    
    try:
        # Start training
        run_exp(config)
        print("Training completed successfully!")
    except Exception as e:
        print(f"Training failed with error: {e}")
        raise


if __name__ == "__main__":
    main()