"""
Train Dense vs Sparse MoE on GSM8K - Shows meaningful comparisons even with low accuracy
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import re
from datasets import load_dataset
import warnings
warnings.filterwarnings('ignore')

from dense import DenseTransformer, DenseConfig
from moe import SparseMoETransformer, MoEConfig

# --------------------------------
# FIXED TOKENIZER
# --------------------------------

class FixedTokenizer:
    def __init__(self):
        chars = [
            '<PAD>', '<UNK>', ' ', '\n', '?', ':', '.', ',', '-', '_', '=',
            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
            'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            'Q', 'A', '#', '$', '%', '(', ')', '*', '+', '/', ';', '<', '>', '[', ']', '{', '}'
        ]
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for ch, i in self.char_to_idx.items()}
        
    def encode(self, text):
        return [self.char_to_idx.get(ch, self.char_to_idx['<UNK>']) for ch in text]
    
    def decode(self, tokens):
        return ''.join([self.idx_to_char.get(t, '?') for t in tokens if t != 0])
    
    @property
    def vocab_size(self):
        return len(self.char_to_idx)

# --------------------------------
# GSM8K DATASET
# --------------------------------

class GSM8KDataset:
    def __init__(self, split='train', max_length=128):
        self.max_length = max_length
        self.tokenizer = FixedTokenizer()
        
        print(f"Loading GSM8K {split}...")
        self.dataset = load_dataset("gsm8k", "main", split=split)
        print(f"Loaded {len(self.dataset)} examples")
        
        self.processed = []
        for idx in tqdm(range(min(2000, len(self.dataset))), desc=f"Processing {split}"):
            processed = self._process_example(self.dataset[idx])
            if processed:
                self.processed.append(processed)
        
        print(f"Processed {len(self.processed)} examples")
    
    def _process_example(self, example):
        question = example['question']
        answer = example['answer']
        
        answer_match = re.search(r'####\s*(\-?\d+(?:,\d+)*(?:\.\d+)?)', answer)
        if not answer_match:
            return None
        
        final_answer = answer_match.group(1).replace(',', '')
        reasoning = answer.split('####')[0].strip()
        
        # Shorter format for faster training
        text = f"Q: {question}\nA: {reasoning[:100]}\n#### {final_answer}"
        
        tokens = self.tokenizer.encode(text)
        
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        else:
            tokens = tokens + [0] * (self.max_length - len(tokens))
        
        return {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'answer': final_answer,
            'question': question
        }
    
    def __len__(self):
        return len(self.processed)
    
    def __getitem__(self, idx):
        return self.processed[idx]['input_ids']
    
    def get_question(self, idx):
        return self.processed[idx]['question']
    
    def get_answer(self, idx):
        return self.processed[idx]['answer']
    
    def get_tokenizer(self):
        return self.tokenizer

# --------------------------------
# TRAINING FUNCTION
# --------------------------------

def train_model(model, train_loader, test_loader, max_steps=500, eval_every=100, lr=1e-3):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    learning_rates = []
    
    print(f"Training on {device}")
    
    model.train()
    train_iter = iter(train_loader)
    
    pbar = tqdm(range(max_steps), desc="Training")
    for step in pbar:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        
        batch = batch.to(device)
        
        if batch.shape[1] < 2:
            continue
        
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        
        logits, loss = model(inputs, targets)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_losses.append(loss.item())
        learning_rates.append(optimizer.param_groups[0]['lr'])
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        if (step + 1) % eval_every == 0:
            model.eval()
            val_loss = 0
            val_count = 0
            with torch.no_grad():
                for val_batch in test_loader:
                    val_batch = val_batch.to(device)
                    if val_batch.shape[1] < 2:
                        continue
                    val_inputs = val_batch[:, :-1]
                    val_targets = val_batch[:, 1:]
                    _, loss_val = model(val_inputs, val_targets)
                    val_loss += loss_val.item()
                    val_count += 1
                    if val_count >= 3:
                        break
            
            avg_val_loss = val_loss / max(val_count, 1)
            val_losses.append(avg_val_loss)
            model.train()
            print(f"\nStep {step+1}: train_loss={loss.item():.4f}, val_loss={avg_val_loss:.4f}")
    
    return train_losses, val_losses, learning_rates

# --------------------------------
# SIMPLIFIED EVALUATION (Perplexity instead of accuracy)
# --------------------------------

@torch.no_grad()
def evaluate_perplexity(model, test_loader, num_batches=5):
    """Evaluate perplexity - more reliable than accuracy for small models"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()
    
    total_loss = 0
    total_tokens = 0
    batches_processed = 0
    
    for batch in test_loader:
        if batches_processed >= num_batches:
            break
            
        batch = batch.to(device)
        if batch.shape[1] < 2:
            continue
            
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        
        _, loss = model(inputs, targets)
        total_loss += loss.item() * inputs.numel()
        total_tokens += inputs.numel()
        batches_processed += 1
    
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return perplexity, avg_loss

# --------------------------------
# MAIN
# --------------------------------

def main():
    print("="*60)
    print("DENSE vs SPARSE MoE on GSM8K")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Slightly larger config for better results
    BATCH_SIZE = 8
    MAX_LENGTH = 96
    MAX_STEPS = 500
    HIDDEN_SIZE = 128
    N_LAYERS = 3
    N_HEADS = 4
    
    print(f"\nConfiguration:")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Max length: {MAX_LENGTH}")
    print(f"  Max steps: {MAX_STEPS}")
    print(f"  Hidden size: {HIDDEN_SIZE}")
    print(f"  Layers: {N_LAYERS}")
    
    # Load data
    print("\n" + "-"*40)
    print("LOADING DATASET")
    print("-"*40)
    
    train_dataset = GSM8KDataset('train', max_length=MAX_LENGTH)
    test_dataset = GSM8KDataset('test', max_length=MAX_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    vocab_size = train_dataset.get_tokenizer().vocab_size
    print(f"\nVocabulary size: {vocab_size}")
    
    import os
    os.makedirs('results', exist_ok=True)
    
    # --------------------------------
    # Train Dense Model
    # --------------------------------
    print("\n" + "="*40)
    print("TRAINING DENSE MODEL")
    print("="*40)
    
    dense_config = DenseConfig(
        block_size=MAX_LENGTH,
        vocab_size=vocab_size,
        n_layer=N_LAYERS,
        n_head=N_HEADS,
        n_embd=HIDDEN_SIZE,
        dropout=0.1
    )
    dense_model = DenseTransformer(dense_config)
    print(f"Dense parameters: {dense_model.get_num_params():,}")
    
    dense_train_loss, dense_val_loss, dense_lrs = train_model(
        dense_model, train_loader, test_loader,
        max_steps=MAX_STEPS, eval_every=100, lr=1e-3
    )
    
    dense_perplexity, dense_avg_loss = evaluate_perplexity(dense_model, test_loader)
    print(f"\n✓ Dense Model - Perplexity: {dense_perplexity:.2f}, Loss: {dense_avg_loss:.4f}")
    
    torch.save(dense_model.state_dict(), 'results/dense_model.pt')
    
    # --------------------------------
    # Train MoE Model
    # --------------------------------
    print("\n" + "="*40)
    print("TRAINING SPARSE MoE MODEL")
    print("="*40)
    
    moe_config = MoEConfig(
        block_size=MAX_LENGTH,
        vocab_size=vocab_size,
        n_layer=N_LAYERS,
        n_head=N_HEADS,
        n_embd=HIDDEN_SIZE,
        dropout=0.1,
        n_experts=4,
        top_k=2
    )
    moe_model = SparseMoETransformer(moe_config)
    print(f"MoE total parameters: {moe_model.get_num_params():,}")
    
    moe_train_loss, moe_val_loss, moe_lrs = train_model(
        moe_model, train_loader, test_loader,
        max_steps=MAX_STEPS, eval_every=100, lr=1e-3
    )
    
    moe_perplexity, moe_avg_loss = evaluate_perplexity(moe_model, test_loader)
    print(f"\n✓ MoE Model - Perplexity: {moe_perplexity:.2f}, Loss: {moe_avg_loss:.4f}")
    
    torch.save(moe_model.state_dict(), 'results/moe_model.pt')
    
    # --------------------------------
    # Generate Comprehensive Graphs
    # --------------------------------
    print("\n" + "="*40)
    print("GENERATING COMPARISON GRAPHS")
    print("="*40)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. Training Loss
    axes[0, 0].plot(dense_train_loss, label='Dense', linewidth=1.5, alpha=0.8)
    axes[0, 0].plot(moe_train_loss, label='Sparse MoE', linewidth=1.5, alpha=0.8)
    axes[0, 0].set_xlabel('Training Steps')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss (lower is better)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Validation Loss
    if dense_val_loss and moe_val_loss:
        eval_steps = np.arange(len(dense_val_loss)) * 100
        axes[0, 1].plot(eval_steps, dense_val_loss, 'o-', label='Dense', markersize=4)
        axes[0, 1].plot(eval_steps, moe_val_loss, 's-', label='Sparse MoE', markersize=4)
        axes[0, 1].set_xlabel('Training Steps')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Validation Loss (lower is better)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Perplexity Comparison
    models = ['Dense', 'Sparse MoE']
    perplexities = [dense_perplexity, moe_perplexity]
    bars = axes[0, 2].bar(models, perplexities, color=['steelblue', 'coral'], edgecolor='black')
    axes[0, 2].set_ylabel('Perplexity (lower is better)')
    axes[0, 2].set_title('Test Perplexity')
    for bar, ppl in zip(bars, perplexities):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                        f'{ppl:.1f}', ha='center', va='bottom')
    axes[0, 2].grid(True, alpha=0.3, axis='y')
    
    # 4. Parameter Comparison
    dense_params = dense_model.get_num_params() / 1e6
    moe_total = moe_model.get_num_params() / 1e6
    moe_active = moe_model.get_active_params() / 1e6
    
    x = np.arange(2)
    width = 0.35
    axes[1, 0].bar(x - width/2, [dense_params, moe_total], width, label='Total Parameters', color='lightblue', edgecolor='black')
    axes[1, 0].bar(x + width/2, [dense_params, moe_active], width, label='Active Parameters', color='darkblue', edgecolor='black')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(['Dense', 'Sparse MoE'])
    axes[1, 0].set_ylabel('Parameters (Millions)')
    axes[1, 0].set_title('Parameter Efficiency')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 5. Loss Improvement (how much each model improved)
    dense_improvement = dense_train_loss[0] - dense_train_loss[-1]
    moe_improvement = moe_train_loss[0] - moe_train_loss[-1]
    
    axes[1, 1].bar(['Dense', 'Sparse MoE'], [dense_improvement, moe_improvement], 
                   color=['steelblue', 'coral'], edgecolor='black')
    axes[1, 1].set_ylabel('Loss Reduction')
    axes[1, 1].set_title('Training Progress (higher is better)')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # 6. Learning Curves (first 100 steps zoomed)
    axes[1, 2].plot(dense_train_loss[:100], label='Dense', linewidth=1.5)
    axes[1, 2].plot(moe_train_loss[:100], label='Sparse MoE', linewidth=1.5)
    axes[1, 2].set_xlabel('Training Steps')
    axes[1, 2].set_ylabel('Loss')
    axes[1, 2].set_title('Early Training (first 100 steps)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/gsm8k_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # --------------------------------
    # Summary
    # --------------------------------
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"{'Metric':<35} {'Dense':<20} {'Sparse MoE':<20} {'Winner':<10}")
    print("-"*80)
    print(f"{'Total Parameters (M)':<35} {dense_params:<20.2f} {moe_total:<20.2f} {'MoE has more':<10}")
    print(f"{'Active Parameters (M)':<35} {dense_params:<20.2f} {moe_active:<20.2f} {'MoE more efficient':<10}")
    print(f"{'Final Training Loss':<35} {dense_train_loss[-1]:<20.4f} {moe_train_loss[-1]:<20.4f} {'Better = lower':<10}")
    print(f"{'Test Perplexity':<35} {dense_perplexity:<20.2f} {moe_perplexity:<20.2f} {'Better = lower':<10}")
    print(f"{'Loss Reduction':<35} {dense_improvement:<20.4f} {moe_improvement:<20.4f} {'Better = higher':<10}")
    
    # Determine which model is better based on perplexity
    if dense_perplexity < moe_perplexity:
        winner = "DENSE"
        winner_reason = "lower perplexity"
    elif moe_perplexity < dense_perplexity:
        winner = "SPARSE MoE"
        winner_reason = "lower perplexity"
    else:
        winner = "TIE"
        winner_reason = "similar performance"
    
    print("\n" + "="*60)
    print(f"WINNER: {winner}")
    print(f"Reason: {winner_reason}")
    print("="*60)
    
    print("\n✅ Results saved to: results/")
    print("✅ Graph saved to: results/gsm8k_comparison.png")
    
    # Save detailed results
    with open('results/summary.txt', 'w') as f:
        f.write("DENSE vs SPARSE MoE on GSM8K\n")
        f.write("="*50 + "\n\n")
        f.write(f"Dense Model:\n")
        f.write(f"  Parameters: {dense_params:.2f}M\n")
        f.write(f"  Final Loss: {dense_train_loss[-1]:.4f}\n")
        f.write(f"  Perplexity: {dense_perplexity:.2f}\n\n")
        f.write(f"Sparse MoE Model:\n")
        f.write(f"  Total Parameters: {moe_total:.2f}M\n")
        f.write(f"  Active Parameters: {moe_active:.2f}M\n")
        f.write(f"  Final Loss: {moe_train_loss[-1]:.4f}\n")
        f.write(f"  Perplexity: {moe_perplexity:.2f}\n\n")
        f.write(f"Winner: {winner}\n")
        f.write(f"Reason: {winner_reason}\n")

if __name__ == '__main__':
    main()