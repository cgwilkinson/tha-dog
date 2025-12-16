"""
Utility for visualizing convolutional layer activations during training.

This module provides functions to:
1. Extract feature maps from each conv layer
2. Visualize and save them as images
3. Track how the network "sees" the input at different layers
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
from pathlib import Path


def visualize_conv_layers(model, image, device, save_path, epoch, batch_idx):
    """
    Visualize activations from all convolutional layers.
    
    Args:
        model: The trained model
        image: Single image tensor (C, H, W)
        device: Device to run on
        save_path: Directory to save visualizations
        epoch: Current epoch number
        batch_idx: Current batch index
    """
    model.eval()
    
    # Create directory if it doesn't exist
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Add batch dimension if needed
    if len(image.shape) == 3:
        image = image.unsqueeze(0)
    
    image = image.to(device)
    
    # Create figure with subplots for each conv layer (4 layers for 2 conv blocks)
    fig = plt.figure(figsize=(20, 8))
    
    with torch.no_grad():
        # === CONV BLOCK 1 ===
        x1 = model.conv1(image)
        x1 = model.bn1(x1)
        x1 = F.relu(x1)
        x1_pooled = F.max_pool2d(x1, 2)
        
        # === CONV BLOCK 2 ===
        x2 = model.conv2(x1_pooled)
        x2 = model.bn2(x2)
        x2 = F.relu(x2)
        x2_pooled = F.max_pool2d(x2, 2)
    
    # Store all activations (only 2 conv blocks now)
    activations = [
        (x1, "Conv1 (32 channels, 224x224)"),
        (x1_pooled, "Conv1 + MaxPool (32 channels, 112x112)"),
        (x2, "Conv2 (64 channels, 112x112)"),
        (x2_pooled, "Conv2 + MaxPool (64 channels, 56x56)")
    ]
    
    # Visualize first 8 channels of each layer
    for idx, (activation, title) in enumerate(activations):
        ax = plt.subplot(2, 4, idx + 1)
        
        # Get first 8 channels (or fewer if layer has less)
        num_channels = min(8, activation.shape[1])
        
        # Create a grid of the first 8 channels
        grid = torch.zeros(activation.shape[2] * 2, activation.shape[3] * 4)
        
        for i in range(num_channels):
            row = i // 4
            col = i % 4
            channel = activation[0, i].cpu()
            
            # Normalize channel for better visualization
            channel = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)
            
            start_row = row * activation.shape[2]
            start_col = col * activation.shape[3]
            grid[start_row:start_row + activation.shape[2], 
                 start_col:start_col + activation.shape[3]] = channel
        
        ax.imshow(grid, cmap='viridis')
        ax.set_title(f'{title}\n(showing first 8 filters)', fontsize=8)
        ax.axis('off')
    
    plt.suptitle(f'Conv Layer Activations - Epoch {epoch}, Batch {batch_idx}', fontsize=14)
    plt.tight_layout()
    
    # Save the figure
    save_file = os.path.join(save_path, f'conv_layers_epoch{epoch}_batch{batch_idx}.png')
    plt.savefig(save_file, dpi=100, bbox_inches='tight')
    plt.close()
    
    model.train()
    return save_file


def visualize_single_layer_grid(model, image, device, save_path, epoch, batch_idx, layer_name='conv1'):
    """
    Visualize ALL channels of a single conv layer in a large grid.
    
    Args:
        model: The trained model
        image: Single image tensor (C, H, W)
        device: Device to run on
        save_path: Directory to save visualizations
        epoch: Current epoch number
        batch_idx: Current batch index
        layer_name: Which layer to visualize ('conv1', 'conv2', 'conv3', 'conv4')
    """
    model.eval()
    
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    if len(image.shape) == 3:
        image = image.unsqueeze(0)
    
    image = image.to(device)
    
    with torch.no_grad():
        x = image
        
        # Forward through layers until we reach the target
        if layer_name in ['conv1', 'conv2', 'conv3', 'conv4']:
            x = model.conv1(x)
            x = model.bn1(x)
            x = F.relu(x)
            activation = x
            num_channels = 32
            
            if layer_name in ['conv2', 'conv3', 'conv4']:
                x = F.max_pool2d(x, 2)
                x = model.conv2(x)
                x = model.bn2(x)
                x = F.relu(x)
                activation = x
                num_channels = 64
            
            if layer_name in ['conv3', 'conv4']:
                x = F.max_pool2d(x, 2)
                x = model.conv3(x)
                x = model.bn3(x)
                x = F.relu(x)
                activation = x
                num_channels = 128
            
            if layer_name == 'conv4':
                x = F.max_pool2d(x, 2)
                x = model.conv4(x)
                x = model.bn4(x)
                x = F.relu(x)
                activation = x
                num_channels = 256
    
    # Calculate grid dimensions
    cols = 16  # 16 columns
    rows = (num_channels + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 1.5))
    axes = axes.flatten() if rows > 1 else [axes]
    
    for i in range(num_channels):
        channel = activation[0, i].cpu()
        channel = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)
        
        axes[i].imshow(channel, cmap='viridis')
        axes[i].set_title(f'Ch {i}', fontsize=6)
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(num_channels, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'{layer_name.upper()} - All {num_channels} Channels - Epoch {epoch}, Batch {batch_idx}', fontsize=14)
    plt.tight_layout()
    
    save_file = os.path.join(save_path, f'{layer_name}_all_channels_epoch{epoch}_batch{batch_idx}.png')
    plt.savefig(save_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    model.train()
    return save_file
