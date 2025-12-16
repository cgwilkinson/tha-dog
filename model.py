import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class DigitRecognitionNet(nn.Module):
    """
    Transfer Learning model for hotdog/not-hotdog binary classification.
    
    Uses ResNet18 pre-trained on ImageNet (1.2M images, 1000 classes).
    We freeze the early layers and only train the final classification layer.
    
    Architecture:
    - ResNet18 backbone (pre-trained, frozen) - extracts image features
    - Final FC layer: 512 -> 2 classes (trainable)
    
    Why this works:
    - ResNet18 already knows edges, textures, shapes, objects from ImageNet
    - We only teach it to distinguish hotdogs from other objects
    - Needs much less data (your 200 images is enough!)
    - Much better accuracy on small datasets
    """
    def __init__(self, freeze_backbone=True):
        """
        Initialize the transfer learning model.
        
        Args:
            freeze_backbone: If True, freeze ResNet layers (recommended for small datasets)
        """
        super(DigitRecognitionNet, self).__init__()
        
        # Load pre-trained ResNet18
        # weights='IMAGENET1K_V1' is the newer way to specify pre-trained weights
        # This will download ~45MB on first run (cached for future runs)
        print("Loading pre-trained ResNet18...")
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # Freeze all layers in the backbone if requested
        if freeze_backbone:
            print("Freezing ResNet18 backbone layers...")
            for param in self.resnet.parameters():
                param.requires_grad = False
        
        # Replace the final fully connected layer
        # ResNet18's fc layer: 512 input features -> 1000 classes (ImageNet)
        # Our fc layer: 512 input features -> 2 classes (hotdog/not-hotdog)
        num_features = self.resnet.fc.in_features  # 512
        self.resnet.fc = nn.Linear(num_features, 2)
        
        print(f"Replaced final layer: {num_features} -> 2 classes")
        print(f"Trainable parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")

    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
        
        Returns:
            Output tensor of shape (batch_size, 2) with log probabilities
        """
        # Pass through ResNet18 (returns raw logits)
        x = self.resnet(x)
        
        # Apply log_softmax for classification
        return F.log_softmax(x, dim=1)
