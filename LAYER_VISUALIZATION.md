# Conv Layer Visualization Guide

This project now includes tools to visualize what your convolutional layers are learning during training!

## 🎯 What Gets Visualized

The visualization shows the **activation maps** (feature maps) from each convolutional layer:

- **Conv1** (32 channels, 224x224) - Basic features like edges, colors, textures
- **Conv2** (64 channels, 112x112) - More complex patterns like curves, shapes
- **Conv3** (128 channels, 56x56) - Object parts like bun texture, meat patterns
- **Conv4** (256 channels, 28x28) - High-level features specific to hotdog detection

## 🚀 Quick Start

### Option 1: During Training (Automatic)

The training script now automatically saves visualizations every 500 batches:

```bash
python train.py
```

Visualizations will be saved to `visualizations/` directory:
- `conv_layers_epochX_batchY.png` - Overview of all layers

You can adjust the frequency by editing `viz_interval` in `train.py`:
```python
train(model, device, train_loader, optimizer, epoch, 
      visualize=True, viz_interval=100)  # Save every 100 batches instead
```

To disable visualizations during training:
```python
train(model, device, train_loader, optimizer, epoch, 
      visualize=False)
```

### Option 2: Inspect Saved Model (Manual)

Visualize layers for any trained model:

```bash
# Visualize all layers for first test image
python inspect_layers.py

# Visualize specific test image
python inspect_layers.py --image-idx 42

# Focus on a specific layer
python inspect_layers.py --layer conv2

# Use custom model file
python inspect_layers.py --model my_model.pt --image-idx 10
```

Output goes to `layer_inspection/` directory by default.

## 📊 Understanding the Visualizations

### Overview Visualization (`conv_layers_epochX_batchY.png`)
Shows first 8 channels from each layer in a grid:
- **Bright areas** = Neurons are highly activated (detected a feature)
- **Dark areas** = Low activation (feature not present)
- **Each layer shows different scales** - deeper layers see smaller, more abstract features

### Detailed Layer Visualization (`conv1_all_channels_epochX_batchY.png`)
Shows ALL channels for a specific layer:
- Each small image is one "filter" or "feature detector"
- You can see exactly what patterns each neuron learned to detect

### What to Look For:

**Early Training:**
- Random noise patterns
- Very similar looking channels (not learning diverse features yet)

**Mid Training:**
- Distinct patterns emerging
- Different channels detecting different features
- Some specialization visible

**Well-Trained:**
- Clear, distinct activation patterns
- Different channels specialized for different features
- Conv1: edges, colors, basic textures
- Conv2: curves, shapes, patterns
- Conv3: object parts (bun texture, meat patterns)
- Conv4: high-level concepts (hotdog-specific features)

## 🔧 Advanced Usage

### Custom Visualization Intervals

Edit `train.py` to change when visualizations are saved:

```python
# Save every 200 batches
train(model, device, train_loader, optimizer, epoch, 
      visualize=True, viz_interval=200)

# Save every 1000 batches (less frequent, saves disk space)
train(model, device, train_loader, optimizer, epoch, 
      visualize=True, viz_interval=1000)
```

### Using the Visualization Functions Directly

In your own code:

```python
from visualize_layers import visualize_conv_layers, visualize_single_layer_grid

# All layers overview
visualize_conv_layers(model, image_tensor, device, 
                      'output_dir', epoch=1, batch_idx=0)

# Single layer in detail
visualize_single_layer_grid(model, image_tensor, device,
                            'output_dir', epoch=1, batch_idx=0,
                            layer_name='conv3')
```

## 💡 Tips

1. **Disk Space**: Visualizations can add up! Consider:
   - Increasing `viz_interval` to save less frequently
   - Deleting old visualizations after reviewing
   - Only visualizing at end of each epoch

2. **Performance**: Visualization adds ~1-2 seconds per save
   - Minimal impact with `viz_interval=500`
   - Set `visualize=False` for fastest training

3. **Debugging**: If your model isn't learning well:
   - Check if channels look too similar (not enough diversity)
   - Look for dead channels (all black - neurons not activating)
   - Compare early vs late epochs to see learning progress

4. **Cool Observations**:
   - Watch how random noise becomes structured patterns
   - See how different channels specialize
   - Early layers detect edges, later layers detect concepts!

## 📁 File Structure

```
mnist/
├── train.py                    # Training with auto-visualization
├── inspect_layers.py           # Standalone inspection tool
├── visualize_layers.py         # Visualization functions
├── visualizations/             # Auto-saved during training
│   ├── conv_layers_epoch1_batch0.png
│   ├── conv_layers_epoch1_batch500.png
│   └── ...
└── layer_inspection/           # Manual inspection output
    ├── conv_layers_epoch0_batch0.png
    ├── conv1_all_channels_epoch0_batch0.png
    └── ...
```

## 🎓 Learning Resources

**What are conv layer activations?**
- Each channel in a conv layer is a "feature detector"
- Bright areas show where that feature was detected in the image
- The network learns these features automatically during training

**Why visualize?**
- Understand what your model "sees"
- Debug learning issues
- Confirm the network is learning meaningful features
- It's just really cool to watch! 🤓

Happy visualizing! 🎨
