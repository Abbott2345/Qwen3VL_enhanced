# src/utils/helpers.py

import os
import random
import logging
import yaml
import numpy as np
import torch

def set_seed(seed: int):
    """
    Sets the random seed for reproducibility across different libraries.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def setup_logging(log_dir: str, log_level: str = 'INFO') -> logging.Logger:
    """
    Configures the logging for the project to output to both console and a file.
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_file_path = os.path.join(log_dir, 'training.log')
    
    # MODIFICATION: Convert the log level to uppercase to satisfy the standard logging library.
    # This makes our function compatible with the lowercase format required by the transformers Trainer.
    log_level_upper = log_level.upper()
    
    logger = logging.getLogger()
    try:
        logger.setLevel(log_level_upper)
    except ValueError:
        logging.warning(f"Invalid log level '{log_level}'. Defaulting to 'INFO'.")
        logger.setLevel("INFO")
        log_level_upper = "INFO"

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler = logging.FileHandler(log_file_path, mode='a')
    file_handler.setLevel(log_level_upper)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level_upper)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    logging.info(f"Logging configured. Log file will be saved to: {log_file_path}")
    return logger


def load_config(config_path: str) -> dict:
    """
    Loads a YAML configuration file.
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logging.info(f"Successfully loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        logging.error(f"Configuration file not found at: {config_path}")
        raise
    except Exception as e:
        logging.error(f"Error loading configuration file: {e}")
        raise

def save_model(model: torch.nn.Module, save_dir: str, model_name: str = "final_model"):
    """
    Saves the model's state dictionary.
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{model_name}.pt")
    
    model_to_save = model.module if hasattr(model, 'module') else model
    
    torch.save(model_to_save.state_dict(), save_path)
    logging.info(f"Model state dictionary saved to {save_path}")