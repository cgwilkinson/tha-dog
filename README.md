# MNIST Digit Recognition with PyTorch

A beginner-friendly project for learning machine learning by building a digit recognition network using PyTorch and the MNIST dataset.

## Project Structure

- `model.py` - Define your neural network architecture here
- `train.py` - Training loop and evaluation code
- `predict.py` - Make predictions and visualize results
- `requirements.txt` - Python dependencies

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. The MNIST dataset will be automatically downloaded when you run the training script.

## Getting Started

### Step 1: Define Your Model

Open `model.py` and implement your neural network architecture in the `DigitRecognitionNet` class. You can start with:
- Convolutional layers for feature extraction
- Fully connected layers for classification
- Activation functions (ReLU, etc.)

### Step 2: Implement Training

Open `train.py` and complete the TODO sections:
- Fill in the training loop (forward pass, loss calculation, backpropagation)
- Fill in the test loop (evaluation)
- Uncomment the main training loop

### Step 3: Train Your Model

Run the training script:
```bash
python train.py
```

### Step 4: Make Predictions

After training, use `predict.py` to visualize predictions:
```bash
python predict.py
```

## Learning Resources

- MNIST images are 28x28 grayscale images of handwritten digits (0-9)
- Input shape: (batch_size, 1, 28, 28)
- Output shape: (batch_size, 10) - one probability for each digit class
- Common loss function: CrossEntropyLoss or NLLLoss
- Common optimizer: SGD or Adam

## Tips

- Start simple: Try a basic fully connected network first
- Then experiment with convolutional layers for better accuracy
- Monitor your training and test accuracy to detect overfitting
- Try different hyperparameters: learning rate, batch size, network depth
