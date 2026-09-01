import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.insert(0, root_dir)

import yaml
import torch

from src.data_loader import load_data
from src.model import GCN
from src.train import train_model_with_cv

def main():
    try:
        with open(os.path.join(root_dir, 'config.yaml'), 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print("Configuration file loaded successfully.")
    except FileNotFoundError:
        print("Error: 'config.yaml' configuration file not found.")
        return

    data = load_data(config)
    if data is None:
        return

    train_model_with_cv(GCN, data, config)

    print("\n" + "=" * 60)

if __name__ == '__main__':
    main()