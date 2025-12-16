# Available Commands

## Setup (First Time Only)
```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Daily Workflow

### 1. Activate Virtual Environment
**Always run this first in a new terminal:**
```bash
source venv/bin/activate
```
You'll see `(venv)` appear in your prompt when it's active.

### 2. Train the Model
```bash
python train.py
```
**What it does:**
- Downloads MNIST dataset (first time only)
- Trains neural network for 10 epochs (~2-3 minutes on CPU)
- Shows progress and accuracy after each epoch
- Saves trained model to `mnist_model.pt`

**Expected output:**
```
Using device: cpu
Loading MNIST dataset...
Training samples: 60000
Test samples: 10000

Starting training...

Train Epoch: 1 [0/60000 (0%)]	Loss: 2.320557
...
Test set: Average loss: 0.0399, Accuracy: 9864/10000 (98.64%)

Model saved to mnist_model.pt
```

### 3. Make Predictions & Visualize
```bash
python predict.py
```
**What it does:**
- Loads your trained model from `mnist_model.pt`
- Gets 10 random test images
- Makes predictions
- Creates `predictions.png` showing results

**Expected output:**
```
Model loaded successfully!
Predictions saved to predictions.png
```

**View the results:**
```bash
# On macOS
open predictions.png

# On Linux
xdg-open predictions.png

# Or just find it in your file browser
```

### 4. View the Prediction Image
```bash
# macOS
open predictions.png

# Linux
xdg-open predictions.png

# Windows (if using WSL)
explorer.exe predictions.png
```

## One-Line Commands

### Train (all in one)
```bash
source venv/bin/activate && python train.py
```

### Predict (all in one)
```bash
source venv/bin/activate && python predict.py
```

### Train then immediately predict
```bash
source venv/bin/activate && python train.py && python predict.py
```

### Train, predict, and open the image
```bash
source venv/bin/activate && python train.py && python predict.py && open predictions.png
```

## Other Useful Commands

### Check if virtual environment is active
```bash
which python
# Should show: /Users/caseywilkinson/Development/dev-time/mnist/venv/bin/python
```

### Check installed packages
```bash
pip list
```

### Check model file exists
```bash
ls -lh mnist_model.pt
```

### View training/test data size
```bash
du -sh data/
```

### Deactivate virtual environment (when done)
```bash
deactivate
```

## Troubleshooting Commands

### Model not found error?
Make sure you've run `train.py` first:
```bash
python train.py
```

### Virtual environment not working?
Recreate it:
```bash
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Want to retrain from scratch?
Delete the model file:
```bash
rm mnist_model.pt
python train.py
```

### Clear downloaded data and start fresh?
```bash
rm -rf data/
python train.py  # Will re-download
```

## Summary

| Command | Purpose | Time | Requires |
|---------|---------|------|----------|
| `python train.py` | Train the model | ~2-3 min | Nothing |
| `python predict.py` | Make predictions | ~5 sec | mnist_model.pt |
| `open predictions.png` | View results | Instant | predictions.png |

**Remember:** Always activate the virtual environment first!
