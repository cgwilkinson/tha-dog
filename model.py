import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitRecognitionNet(nn.Module):
    """
    Simplified CNN for hotdog/not-hotdog binary classification.

    Architecture (SIMPLIFIED for small dataset):
    - Conv Block 1: 3 -> 32 channels, with pooling (reduces to 112x112)
    - Conv Block 2: 32 -> 64 channels, with pooling (reduces to 56x56)
    - Adaptive pooling to 7x7 (reduces to 7x7)
    - Fully connected: 64*7*7=3136 -> 64 -> 2

    Key Changes:
    - Only 2 conv blocks (was 4) - fewer parameters to overfit
    - Smaller FC layers (64 instead of 512, 128) - less overfitting
    - Larger adaptive pool (7x7 instead of 4x4) - preserve more spatial info
    - Reduced dropout - model is simpler now
    """
    def __init__(self):
        """
        Initialize the neural network layers.

        This constructor sets up all the layers that will be used in the network.
        Think of this as defining the "building blocks" of your neural network.
        """
        # Call the parent class constructor (required for PyTorch nn.Module)
        super(DigitRecognitionNet, self).__init__()

        # === CONVOLUTIONAL BLOCK 1 ===
        # First conv layer: 3 RGB channels -> 32 feature maps
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # === CONVOLUTIONAL BLOCK 2 ===
        # Second conv layer: 32 -> 64 feature maps
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # === ADAPTIVE POOLING ===
        # Larger pooling size preserves more spatial information
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))

        # === DROPOUT LAYERS ===
        # Light dropout since model is much simpler
        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout(0.3)

        # === FULLY CONNECTED LAYERS ===
        # Simplified: After adaptive pooling: 64 channels * 7 * 7 = 3,136 values
        
        # First FC layer: 3,136 -> 64 (much smaller!)
        self.fc1 = nn.Linear(64 * 7 * 7, 64)

        # Output layer: 64 -> 2 classes
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        """
        Forward pass of the network.

        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)

        Returns:
            Output tensor of shape (batch_size, 2) with log probabilities
        """
        # === CONVOLUTIONAL BLOCK 1 ===
        # Input: (batch_size, 3, 224, 224)
        x = self.conv1(x)       # Conv: (batch_size, 32, 224, 224)
        x = self.bn1(x)         # Batch norm
        x = F.relu(x)           # Activation
        x = F.max_pool2d(x, 2)  # Pool: (batch_size, 32, 112, 112)

        # === CONVOLUTIONAL BLOCK 2 ===
        x = self.conv2(x)       # Conv: (batch_size, 64, 112, 112)
        x = self.bn2(x)         # Batch norm
        x = F.relu(x)           # Activation
        x = F.max_pool2d(x, 2)  # Pool: (batch_size, 64, 56, 56)

        # === ADAPTIVE POOLING ===
        # Reduce to fixed 7x7 size
        x = self.adaptive_pool(x)  # (batch_size, 64, 7, 7)

        # === DROPOUT ===
        x = self.dropout1(x)

        # === FLATTEN ===
        # Convert 3D to 1D: (batch_size, 64, 7, 7) -> (batch_size, 3136)
        x = torch.flatten(x, 1)

        # === FULLY CONNECTED LAYER 1 ===
        x = self.fc1(x)         # (batch_size, 64)
        x = F.relu(x)           # Activation
        x = self.dropout2(x)    # Dropout

        # === OUTPUT LAYER ===
        x = self.fc2(x)         # (batch_size, 2)

        # === LOG SOFTMAX ===
        return F.log_softmax(x, dim=1)
