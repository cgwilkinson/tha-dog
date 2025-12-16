# Quick Reference Guide

## Project Structure
```
mnist/
├── model.py           # Neural network architecture
├── train.py           # Training script
├── predict.py         # Prediction & visualization
├── requirements.txt   # Python dependencies
├── README.md          # Project overview
├── TUTORIAL.md        # Detailed explanations
├── RESULTS.md         # Training results summary
├── venv/              # Virtual environment
├── data/              # MNIST dataset (auto-downloaded)
├── mnist_model.pt     # Trained model weights
└── predictions.png    # Sample predictions visualization
```

## Essential Commands

### Setup (one time)
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Daily Usage
```bash
# Activate virtual environment (do this each time)
source venv/bin/activate

# Train the model
python train.py

# Make predictions
python predict.py

# Deactivate when done
deactivate
```

## Key Concepts Cheat Sheet

### Neural Network Components
| Component | Purpose | Location |
|-----------|---------|----------|
| `Conv2d` | Extract spatial features | model.py line 20-21 |
| `ReLU` | Add non-linearity | model.py line 47, 51 |
| `MaxPool2d` | Reduce dimensions | model.py line 54 |
| `Dropout` | Prevent overfitting | model.py line 23-24, 57, 63 |
| `Linear` | Final classification | model.py line 29-30 |
| `LogSoftmax` | Output probabilities | model.py line 69 |

### Training Components
| Component | Purpose | Value |
|-----------|---------|-------|
| Optimizer | SGD | Updates weights |
| Learning Rate | 0.01 | Step size for updates |
| Batch Size | 64 | Images per iteration |
| Epochs | 10 | Full passes through data |
| Loss Function | NLLLoss | Measures error |

### Data Flow
```
Input Image (28×28 pixels)
    ↓
Conv Layer 1 → ReLU (26×26×32 features)
    ↓
Conv Layer 2 → ReLU (24×24×64 features)
    ↓
MaxPool (12×12×64 features)
    ↓
Dropout (regularization)
    ↓
Flatten (9216 values)
    ↓
FC Layer 1 → ReLU (128 neurons)
    ↓
Dropout (regularization)
    ↓
FC Layer 2 (10 outputs)
    ↓
LogSoftmax (probabilities for digits 0-9)
    ↓
Prediction (highest probability)
```

## Important Code Snippets

### Loading the Model
```python
from model import DigitRecognitionNet
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitRecognitionNet().to(device)
model.load_state_dict(torch.load("mnist_model.pt"))
model.eval()
```

### Making a Single Prediction
```python
# Assuming 'image' is a tensor of shape (1, 28, 28)
with torch.no_grad():
    output = model(image.unsqueeze(0))
    prediction = output.argmax(dim=1).item()
    print(f"Predicted digit: {prediction}")
```

### Training Loop Pattern
```python
for epoch in range(epochs):
    # Training phase
    model.train()
    for data, target in train_loader:
        optimizer.zero_grad()       # Clear gradients
        output = model(data)         # Forward pass
        loss = criterion(output, target)  # Compute loss
        loss.backward()              # Compute gradients
        optimizer.step()             # Update weights
    
    # Evaluation phase
    model.eval()
    with torch.no_grad():
        # Test the model...
```

## Hyperparameters to Experiment With

### In train.py (main function)
```python
batch_size = 64          # Try: 32, 128, 256
test_batch_size = 1000   # Doesn't affect training
epochs = 10              # Try: 5, 20, 50
learning_rate = 0.01     # Try: 0.001, 0.1
```

### Optimizer Options
```python
# Current (SGD)
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

# Alternative: Adam (often better)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Alternative: SGD with momentum
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

### In model.py (architecture)
```python
# Convolutional layers
self.conv1 = nn.Conv2d(1, 32, 3)   # Try different filter counts: 16, 64
self.conv2 = nn.Conv2d(32, 64, 3)  # Try: 64→128

# Dropout rates
self.dropout1 = nn.Dropout(0.25)   # Try: 0.1, 0.5
self.dropout2 = nn.Dropout(0.5)    # Try: 0.3, 0.7

# Fully connected layers
self.fc1 = nn.Linear(9216, 128)    # Try: 64, 256, 512
self.fc2 = nn.Linear(128, 10)      # Don't change! (10 digits)
```

## Common Issues & Solutions

### Problem: "pip: command not found"
**Solution:** Use `pip3` instead of `pip`

### Problem: "externally-managed-environment"
**Solution:** Use virtual environment (already done with `venv/`)

### Problem: Training is slow
**Solution:** 
- Normal on CPU (2-3 minutes per epoch)
- Use smaller batch size to see progress faster
- Or get a GPU!

### Problem: Accuracy stuck at ~10%
**Solution:**
- Check learning rate (might be too low or too high)
- Verify model architecture is correct
- Make sure optimizer.step() is being called

### Problem: Loss becomes NaN
**Solution:**
- Lower learning rate (try 0.001)
- Check for bugs in model architecture
- Verify data normalization

### Problem: Overfitting (train accuracy >> test accuracy)
**Solution:**
- Increase dropout rates
- Reduce model complexity
- Add more training data
- Use data augmentation

## Performance Expectations

| Scenario | Expected Accuracy |
|----------|-------------------|
| Random guessing | ~10% |
| Simple linear model | ~92% |
| This CNN (our model) | ~98-99% |
| Deep CNN (ResNet-like) | ~99.5%+ |
| Ensemble of models | ~99.7%+ |

## Keyboard Shortcuts (if using Jupyter)

- `Shift + Enter`: Run cell and move to next
- `Ctrl + Enter`: Run cell and stay
- `Esc`: Enter command mode
- `A`: Insert cell above
- `B`: Insert cell below
- `DD`: Delete cell

## Resources for Learning More

### PyTorch Documentation
- Official tutorial: https://pytorch.org/tutorials/
- nn.Module guide: https://pytorch.org/docs/stable/nn.html

### Next Challenges
1. CIFAR-10 (color images, 10 classes)
2. Fashion-MNIST (clothing instead of digits)
3. Custom dataset (your own images)

### Advanced Topics to Explore
- Data augmentation
- Learning rate scheduling
- Batch normalization
- Residual connections
- Transfer learning

## Quick Test Commands

```bash
# Check if model file exists
ls -lh mnist_model.pt

# Check virtual environment is active
which python  # Should show path to venv

# View training data size
du -sh data/

# Count model parameters (from Python)
python -c "from model import DigitRecognitionNet; import torch; \
m = DigitRecognitionNet(); \
print(f'Parameters: {sum(p.numel() for p in m.parameters()):,}')"
```

## Remember

1. **Always activate venv first:** `source venv/bin/activate`
2. **Model must be trained before prediction:** Run `train.py` before `predict.py`
3. **Experiment freely:** You can't break anything permanently
4. **Read the output:** Training prints tell you what's happening
5. **Start simple, then add complexity:** Begin with fewer epochs, smaller models

---

**Happy Learning!** 🎓
