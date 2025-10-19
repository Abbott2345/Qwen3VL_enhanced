import os
import argparse
import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import (
    TrainingArguments,
    Trainer,
    HfArgumentParser,
)

# Import our custom components
from src.models import CustomQwen3VLForConditionalGeneration, TSLANet
from src.data_utils import (
    VQwen3VLProcessor_from_pretrained,
    VideoInstructionDataset,
    DataCollatorForVideo,
)
from src.utils import set_seed, setup_logging, load_config

logger = logging.getLogger(__name__)

@dataclass
class CustomTrainingArguments(TrainingArguments):
    """
    Custom arguments for training script.
    """
    config_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the experiment configuration YAML file (required)."}
    )
    base_config_path: str = field(
        default="configs/base_config.yaml",
        metadata={"help": "Path to the base configuration YAML file."}
    )

def train():
    # 1. Parse arguments and load configurations
    parser = HfArgumentParser(CustomTrainingArguments)
    training_args, = parser.parse_args_into_dataclasses()

    if training_args.config_path is None:
        raise ValueError(
            "Error: You must provide the --config_path argument. "
            "Example: python train.py --config_path configs/experiments/tslanet_finetune_v1.yaml"
        )

    config = load_config(training_args.base_config_path)
    exp_config = load_config(training_args.config_path)
    config.update(exp_config)

    for key, value in config.items():
        if hasattr(training_args, key):
            setattr(training_args, key, value)
    
    # 2. Setup logging and seeding
    os.makedirs(training_args.output_dir, exist_ok=True)
    setup_logging(training_args.output_dir, log_level=config.get("log_level", "info"))
    set_seed(training_args.seed)

    logger.info("Starting training process with the following configuration:")
    logger.info(config)

    # 3. Initialize Processor and Model
    logger.info(f"Loading custom processor and base tokenizer from {config['model_name_or_path']}...")
    processor = VQwen3VLProcessor_from_pretrained(config['model_name_or_path'])
    
    logger.info(f"Loading custom model from {config['model_name_or_path']}...")
    model = CustomQwen3VLForConditionalGeneration.from_pretrained(
        config['model_name_or_path'],
        torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float32,
    )

    model.resize_token_embeddings(len(processor.tokenizer))

    if 'model_custom_params' in config:
        tslanet_cfg = config['model_custom_params']['tslanet']
        model.tslanet_compressor = TSLANet(
            input_dim=model.config.vision_config.out_hidden_size,
            num_layers=tslanet_cfg['num_layers'],
            compression_ratio=tslanet_cfg['compression_ratio']
        )
        logger.info(f"Re-initialized TSLANet compressor with config: {tslanet_cfg}")

    # 4. Initialize Dataset and Data Collator
    logger.info("Loading dataset...")
    # MODIFICATION: Pass the 'output_dir' from training_args to the dataset.
    # This allows the dataset to know where to save the missing videos report.
    train_dataset = VideoInstructionDataset(
        data_root_dir=config['data_root'],
        annotation_files=config['annotation_files'],
        num_frames=config['data_loader_params']['num_frames_to_sample'],
        output_dir=training_args.output_dir
    )
    data_collator = DataCollatorForVideo(processor=processor)

    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=processor.tokenizer
    )

    # 6. Start Training
    logger.info("Starting model training...")
    trainer.train()

    # 7. Save the final model
    logger.info("Training complete. Saving the final model...")
    trainer.save_model(os.path.join(training_args.output_dir, "final_checkpoint"))
    logger.info("Final model saved successfully.")

if __name__ == "__main__":
    train()