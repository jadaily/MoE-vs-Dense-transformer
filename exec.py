#!/bin/bash
echo "Installing requirements..."
pip install -r requirements.txt

echo "Running GSM8K comparison..."
python train_gsm8k.py

echo "Done! Check gsm8k_dense_vs_moe.png for results."