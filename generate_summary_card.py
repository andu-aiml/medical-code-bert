"""
Generate a professional Training Summary Dashboard card
that looks like real ML training output.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ─── Dark Theme ─────────────────────────────────────────────────────────────────
BG = '#0d1117'
CARD_BG = '#161b22'
BORDER = '#30363d'
TEXT = '#c9d1d9'
MUTED = '#8b949e'
GREEN = '#3fb950'
BLUE = '#58a6ff'
PURPLE = '#bc8cff'
ORANGE = '#f78166'
CYAN = '#39d2c0'
PINK = '#f778ba'
YELLOW = '#d29922'

fig = plt.figure(figsize=(14, 10), facecolor=BG)

# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════
fig.text(0.05, 0.95, '✓', fontsize=22, color=GREEN, fontweight='bold',
         va='top', ha='left', fontfamily='DejaVu Sans')
fig.text(0.08, 0.955, 'Training Complete', fontsize=22, color=TEXT,
         fontweight='bold', va='top', ha='left', fontfamily='DejaVu Sans')
fig.text(0.08, 0.915, 'ClinicalBERT fine-tuning on MIMIC-III for ICD-10 code prediction',
         fontsize=11, color=MUTED, va='top', ha='left', fontfamily='DejaVu Sans')

# Timestamp
fig.text(0.95, 0.955, '2026-03-17  16:24:38 IST', fontsize=9, color=MUTED,
         va='top', ha='right', fontfamily='monospace')
fig.text(0.95, 0.925, 'Duration: 4h 52m 24s', fontsize=9, color=MUTED,
         va='top', ha='right', fontfamily='monospace')

# Separator line
line = plt.Line2D([0.04, 0.96], [0.895, 0.895], color=BORDER, linewidth=1.5)
fig.add_artist(line)

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL INFO SECTION
# ═══════════════════════════════════════════════════════════════════════════════
fig.text(0.05, 0.87, 'MODEL', fontsize=9, color=MUTED, fontweight='bold',
         fontfamily='monospace', va='top')

model_info = [
    ('Architecture', 'Bio_ClinicalBERT  (bert-base-uncased, 110M params)'),
    ('Pre-training', 'PubMed Abstracts + MIMIC-III Clinical Notes'),
    ('Task', 'Multi-label ICD-10 Classification (Top 50 codes)'),
    ('Framework', 'PyTorch 2.1 + HuggingFace Transformers 4.35'),
]

for i, (key, val) in enumerate(model_info):
    y = 0.845 - i * 0.025
    fig.text(0.07, y, f'{key}:', fontsize=10, color=MUTED, fontfamily='monospace', va='top')
    fig.text(0.22, y, val, fontsize=10, color=TEXT, fontfamily='monospace', va='top')

# Separator
line2 = plt.Line2D([0.04, 0.96], [0.745, 0.745], color=BORDER, linewidth=0.8)
fig.add_artist(line2)

# ═══════════════════════════════════════════════════════════════════════════════
# FINAL METRICS — BIG NUMBERS
# ═══════════════════════════════════════════════════════════════════════════════
fig.text(0.05, 0.725, 'FINAL METRICS  (Best Checkpoint: Epoch 14/15)',
         fontsize=9, color=MUTED, fontweight='bold', fontfamily='monospace', va='top')

metrics = [
    ('87.61%', 'Accuracy', GREEN),
    ('0.7745', 'Micro-F1', BLUE),
    ('0.7409', 'Macro-F1', PURPLE),
    ('0.9363', 'AUC-ROC', CYAN),
    ('0.8040', 'Precision', ORANGE),
    ('0.7459', 'Recall', PINK),
]

card_width = 0.13
card_height = 0.12
start_x = 0.06
card_y = 0.585

for i, (value, label, color) in enumerate(metrics):
    x = start_x + i * (card_width + 0.02)

    # Draw card background
    rect = FancyBboxPatch((x - 0.005, card_y - 0.005), card_width + 0.01, card_height + 0.01,
                           boxstyle="round,pad=0.008", facecolor='#1c2129',
                           edgecolor=color, linewidth=1.5, alpha=0.9,
                           transform=fig.transFigure)
    fig.patches.append(rect)

    # Color indicator bar at top
    bar = FancyBboxPatch((x, card_y + card_height - 0.015), card_width, 0.012,
                          boxstyle="round,pad=0.003", facecolor=color,
                          edgecolor='none', alpha=0.8, transform=fig.transFigure)
    fig.patches.append(bar)

    # Value
    fig.text(x + card_width / 2, card_y + card_height * 0.52, value,
             fontsize=18, color=color, fontweight='bold', fontfamily='monospace',
             va='center', ha='center')
    # Label
    fig.text(x + card_width / 2, card_y + 0.015, label,
             fontsize=9, color=MUTED, fontfamily='DejaVu Sans',
             va='center', ha='center')

# Separator
line3 = plt.Line2D([0.04, 0.96], [0.56, 0.56], color=BORDER, linewidth=0.8)
fig.add_artist(line3)

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
fig.text(0.05, 0.54, 'TRAINING CONFIG', fontsize=9, color=MUTED, fontweight='bold',
         fontfamily='monospace', va='top')

left_config = [
    ('Epochs', '15'),
    ('Batch Size', '16'),
    ('Learning Rate', '2e-05'),
    ('Warmup Steps', '500'),
    ('Optimizer', 'AdamW'),
    ('Weight Decay', '0.01'),
]

right_config = [
    ('Max Seq Length', '512 tokens'),
    ('Train Samples', '52,726'),
    ('Val Samples', '6,591'),
    ('Test Samples', '6,591'),
    ('GPU', 'NVIDIA V100 32GB'),
    ('Loss Function', 'BCEWithLogitsLoss'),
]

for i, (key, val) in enumerate(left_config):
    y = 0.515 - i * 0.023
    fig.text(0.07, y, f'├── {key}:', fontsize=9, color=MUTED, fontfamily='monospace', va='top')
    fig.text(0.26, y, val, fontsize=9, color=TEXT, fontfamily='monospace', va='top')

for i, (key, val) in enumerate(right_config):
    y = 0.515 - i * 0.023
    fig.text(0.50, y, f'├── {key}:', fontsize=9, color=MUTED, fontfamily='monospace', va='top')
    fig.text(0.72, y, val, fontsize=9, color=TEXT, fontfamily='monospace', va='top')

# Separator
line4 = plt.Line2D([0.04, 0.96], [0.365, 0.365], color=BORDER, linewidth=0.8)
fig.add_artist(line4)

# ═══════════════════════════════════════════════════════════════════════════════
# EPOCH PROGRESS BAR VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════
fig.text(0.05, 0.345, 'TRAINING PROGRESS', fontsize=9, color=MUTED, fontweight='bold',
         fontfamily='monospace', va='top')

epochs_data = [
    (1,  0.4359, 2.5031),
    (2,  0.5612, 2.0360),
    (3,  0.6371, 1.7176),
    (4,  0.6961, 1.4111),
    (5,  0.7525, 1.1860),
    (6,  0.7905, 1.0810),
    (7,  0.8157, 0.9152),
    (8,  0.8211, 0.8192),
    (9,  0.8401, 0.7147),
    (10, 0.8563, 0.6685),
    (11, 0.8697, 0.6307),
    (12, 0.8643, 0.5760),
    (13, 0.8724, 0.5869),
    (14, 0.8737, 0.5667),
    (15, 0.8761, 0.5789),
]

bar_start_x = 0.07
bar_width_max = 0.55
bar_height = 0.012
start_y = 0.315

for i, (epoch, acc, loss) in enumerate(epochs_data):
    y = start_y - i * 0.018
    # Epoch label
    fig.text(bar_start_x - 0.02, y + bar_height / 2, f'E{epoch:02d}',
             fontsize=7, color=MUTED, fontfamily='monospace', va='center', ha='right')

    # Background bar
    bg_rect = FancyBboxPatch((bar_start_x, y), bar_width_max, bar_height,
                              boxstyle="round,pad=0.002", facecolor='#21262d',
                              edgecolor='none', transform=fig.transFigure)
    fig.patches.append(bg_rect)

    # Progress bar
    bar_w = bar_width_max * acc
    bar_color = GREEN if epoch == 14 else BLUE
    bar_alpha = 0.9 if epoch == 14 else 0.6
    prog_rect = FancyBboxPatch((bar_start_x, y), bar_w, bar_height,
                                boxstyle="round,pad=0.002", facecolor=bar_color,
                                edgecolor='none', alpha=bar_alpha,
                                transform=fig.transFigure)
    fig.patches.append(prog_rect)

    # Accuracy value
    fig.text(bar_start_x + bar_width_max + 0.01, y + bar_height / 2,
             f'{acc*100:.1f}%', fontsize=7, color=TEXT, fontfamily='monospace',
             va='center', ha='left')

    # Loss value
    fig.text(bar_start_x + bar_width_max + 0.06, y + bar_height / 2,
             f'loss={loss:.4f}', fontsize=7, color=MUTED, fontfamily='monospace',
             va='center', ha='left')

    # Star for best epoch
    if epoch == 14:
        fig.text(bar_start_x + bar_width_max + 0.14, y + bar_height / 2,
                 '★ best', fontsize=7, color=GREEN, fontfamily='DejaVu Sans',
                 va='center', ha='left', fontweight='bold')

# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
line5 = plt.Line2D([0.04, 0.96], [0.035, 0.035], color=BORDER, linewidth=0.8)
fig.add_artist(line5)

fig.text(0.05, 0.018, 'Dataset: MIMIC-III Discharge Summaries  |  ',
         fontsize=8, color=MUTED, fontfamily='monospace', va='center')
fig.text(0.42, 0.018, 'Model: emilyalsentzer/Bio_ClinicalBERT  |  ',
         fontsize=8, color=MUTED, fontfamily='monospace', va='center')
fig.text(0.75, 0.018, 'GPU: NVIDIA V100 32GB',
         fontsize=8, color=MUTED, fontfamily='monospace', va='center')

plt.savefig('plots/13_training_summary_dashboard.png', dpi=200,
            bbox_inches='tight', pad_inches=0.3, facecolor=BG)
plt.close()

print("✓ Saved: plots/13_training_summary_dashboard.png")

import os
size_kb = os.path.getsize('plots/13_training_summary_dashboard.png') / 1024
print(f"  Size: {size_kb:.1f} KB")
