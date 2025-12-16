"""
Training script for hotdog/not-hotdog classifier using PyTorch.

This script:
1. Loads the hotdog dataset from Hugging Face
2. Trains a Convolutional Neural Network to classify images
3. Evaluates the model on test data after each epoch
4. Saves the trained model to disk
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import load_dataset
from model import DigitRecognitionNet
from visualize_layers import visualize_conv_layers, visualize_single_layer_grid


class HotdogDataset(Dataset):
    """
    Custom Dataset wrapper for hotdog dataset.

    This class adapts the Hugging Face dataset format to work with PyTorch's
    DataLoader. It handles loading images, converting them to RGB, and applying
    transformations.
    """
    def __init__(self, hf_dataset, transform=None):
        """
        Initialize the dataset.

        Args:
            hf_dataset: The Hugging Face dataset object
            transform: Optional transformations to apply to images (resize, normalize, etc.)
        """
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.dataset)

    def __getitem__(self, idx):
        """
        Get a single image and its label.

        This method is called by the DataLoader to fetch individual samples.

        Args:
            idx: Index of the image to retrieve

        Returns:
            tuple: (image_tensor, label) where label is 0 (not hotdog) or 1 (hotdog)
        """
        # Get the item from Hugging Face dataset
        item = self.dataset[idx]
        image = item['image']

        # Ensure image is RGB (3 channels)
        # Some images might be grayscale or have an alpha channel
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Get the label (0 or 1)
        # Note: antareepdey dataset uses 0='hotdog', 1='others'
        # We flip it to match standard: 0='not hotdog', 1='hotdog'
        label = 1 - item['label']

        # Apply transformations if provided (resize, normalize, convert to tensor)
        if self.transform:
            image = self.transform(image)

        return image, label


def train(model, device, train_loader, optimizer, epoch, visualize=False, viz_interval=500):
    """
    Train the model for one epoch.

    An "epoch" is one complete pass through all training data.
    During training, the model learns by:
    1. Making predictions
    2. Comparing predictions to actual labels
    3. Adjusting weights to improve accuracy

    Args:
        model: The neural network model
        device: Device to train on (cuda or cpu)
        train_loader: DataLoader that provides batches of training images
        optimizer: Algorithm that updates model weights (we use Adam)
        epoch: Current epoch number (for logging)
        visualize: Whether to save layer visualizations (default: False)
        viz_interval: Save visualizations every N batches (default: 500)
    """
    # Set model to training mode
    # This enables dropout and batch normalization training behavior
    model.train()

    # Iterate through batches of training data
    # batch_idx: current batch number
    # data: batch of images (shape: batch_size x 3 x 224 x 224)
    # target: batch of labels (shape: batch_size)
    for batch_idx, (data, target) in enumerate(train_loader):
        # Move data to the device (GPU or CPU)
        # If you have a GPU, this transfers data to GPU memory for faster processing
        data, target = data.to(device), target.to(device)

        # === STEP 1: ZERO GRADIENTS ===
        # Clear gradients from the previous iteration
        # Gradients accumulate by default, so we need to reset them
        optimizer.zero_grad()

        # === STEP 2: FORWARD PASS ===
        # Pass images through the network to get predictions
        # output shape: (batch_size, 2) - contains log probabilities for each class
        output = model(data)

        # === STEP 3: COMPUTE LOSS ===
        # Calculate how wrong the predictions are
        # nll_loss = Negative Log Likelihood Loss
        # This measures the difference between predictions and actual labels
        # Lower loss = better predictions
        loss = F.nll_loss(output, target)

        # === STEP 4: BACKWARD PASS ===
        # Compute gradients using backpropagation
        # This calculates how much each weight contributed to the error
        loss.backward()

        # === STEP 5: UPDATE WEIGHTS ===
        # Use the optimizer to adjust model weights based on gradients
        # The optimizer (Adam) uses a smart algorithm to take steps toward better weights
        optimizer.step()

        # === LOGGING ===
        # Print training progress every 100 batches
        # This helps you monitor training without overwhelming the console
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

        # === VISUALIZATION ===
        # Save conv layer visualizations at specified intervals
        if visualize and batch_idx % viz_interval == 0:
            sample_image = data[0]  # Use first image in batch
            viz_file = visualize_conv_layers(model, sample_image, device,
                                            'visualizations', epoch, batch_idx)
            print(f'  └─ Saved visualization: {viz_file}')


def test(model, device, test_loader):
    """
    Evaluate the model on test data.

    Testing checks how well the model
    performs on images it hasn't seen during training. This tells us if the
    model has learned to generalize or just memorized the training data.

    Args:
        model: The neural network model
        device: Device to test on (cuda or cpu)
        test_loader: DataLoader that provides batches of test images
    """
    # Set model to evaluation mode
    # This disables dropout and changes batch normalization behavior
    # We want consistent predictions during testing
    model.eval()

    # Initialize counters
    test_loss = 0  # Accumulates total loss across all test samples
    correct = 0    # Counts number of correct predictions

    # Disable gradient computation for testing
    # We're not training, so we don't need gradients
    # This saves memory and speeds up computation
    with torch.no_grad():
        # Iterate through batches of test data
        for data, target in test_loader:
            # Move data to the device (GPU or CPU)
            data, target = data.to(device), target.to(device)

            # === STEP 1: FORWARD PASS ===
            # Get model predictions
            output = model(data)

            # === STEP 2: ACCUMULATE LOSS ===
            # Sum up batch loss (don't average, we'll do that later)
            # reduction='sum' means we add up losses instead of averaging
            test_loss += F.nll_loss(output, target, reduction='sum').item()

            # === STEP 3: GET PREDICTIONS ===
            # Get the index of the max log-probability
            # argmax finds which class has the highest score
            # dim=1 means we look across the 2 class scores
            # For each image: [score_not_hotdog, score_hotdog] -> pick the higher one
            pred = output.argmax(dim=1, keepdim=True)

            # === STEP 4: COUNT CORRECT PREDICTIONS ===
            # Compare predictions to actual labels
            # .eq() checks if prediction equals target (returns True/False)
            # .sum() counts how many are True (correct)
            correct += pred.eq(target.view_as(pred)).sum().item()

    # === CALCULATE METRICS ===
    # Average loss: divide total loss by number of samples
    test_loss /= len(test_loader.dataset)

    # Calculate accuracy as a percentage
    accuracy = 100. * correct / len(test_loader.dataset)

    # Print results
    print(f'\nTest set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{len(test_loader.dataset)} '
          f'({accuracy:.2f}%)\n')


def main():
    """
    Main training function that orchestrates the entire training process.

    This function:
    1. Sets up training parameters (hyperparameters)
    2. Loads and prepares the dataset
    3. Creates the model
    4. Trains the model for multiple epochs
    5. Saves the trained model
    """

    # === HYPERPARAMETERS ===
    # These are settings that control the training process
    # You can experiment with different values to improve performance

    batch_size = 32          # Number of images to process at once during training
                             # Larger = faster but uses more memory

    test_batch_size = 100    # Batch size for testing (can be larger since we don't compute gradients)

    epochs = 30              # How many times to go through the entire training dataset
                             # Reduced to 30 since simpler model learns faster

    learning_rate = 0.001    # How big of steps to take when updating weights
                             # Back to 0.001 - simpler model can handle larger steps

    # === DEVICE SETUP ===
    # Check if CUDA (NVIDIA GPU) is available
    # Training on GPU is much faster than CPU for deep learning
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")

    # === DATA PREPROCESSING ===
    # Define transformations to apply to each image
    # These transformations prepare images for the neural network

    # === TRAINING TRANSFORMS (WITH AUGMENTATION) ===
    # Data augmentation artificially increases the size of your training dataset
    # by creating modified versions of images. This helps prevent overfitting
    # by forcing the model to learn more robust features that work on variations
    # of the images (rotated, flipped, color-shifted, etc.)
    train_transform = transforms.Compose([
        # 1. Resize to slightly larger than target size
        transforms.Resize((256, 256)),

        # 2. AUGMENTATION: Random crop back to 224x224
        #    This means each epoch sees slightly different parts of each image
        transforms.RandomCrop((224, 224)),

        # 3. AUGMENTATION: Random horizontal flip (50% chance)
        #    Hotdogs look the same whether flipped or not
        transforms.RandomHorizontalFlip(p=0.5),

        # 4. AUGMENTATION: Random rotation (up to 15 degrees)
        #    Simulates photos taken at different angles
        transforms.RandomRotation(degrees=15),

        # 5. AUGMENTATION: Random color adjustments
        #    Simulates different lighting conditions
        #    - brightness: ±20% brightness variation
        #    - contrast: ±20% contrast variation
        #    - saturation: ±20% saturation variation
        #    - hue: ±10% hue shift
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),

        # 6. Convert PIL image to PyTorch tensor
        #    Scales pixel values from [0, 255] to [0, 1]
        transforms.ToTensor(),

        # 7. Normalize using ImageNet statistics
        #    Standardizes input to have mean=0 and std=1 for each color channel
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    # === TEST/VALIDATION TRANSFORMS (NO AUGMENTATION) ===
    # For testing, we DON'T want augmentation - we want consistent results
    # Only apply the necessary preprocessing (resize, normalize)
    test_transform = transforms.Compose([
        # 1. Resize all images to 224x224 pixels (our model expects this size)
        transforms.Resize((224, 224)),

        # 2. Convert PIL image to PyTorch tensor (converts pixels to numbers)
        #    This also scales pixel values from [0, 255] to [0, 1]
        transforms.ToTensor(),

        # 3. Normalize using ImageNet statistics
        #    This standardizes the input to have mean=0 and std=1 for each color channel
        #    These specific values (mean and std) are standard for pre-trained models
        #    and help the network learn better
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # RGB channel means
                           std=[0.229, 0.224, 0.225])      # RGB channel standard deviations
    ])

    # === LOAD DATASET ===
    # Download the hotdog dataset from Hugging Face
    # This will download on first run and use cached data on subsequent runs
    # Using antareepdey dataset - better quality and balanced labels
    print("Loading hotdog dataset from Hugging Face...")
    dataset = load_dataset("antareepdey/Hotdog-or-not-a-hotdog")

    # Wrap the Hugging Face dataset with our custom Dataset class
    # This applies our transforms and makes it compatible with PyTorch DataLoader
    # IMPORTANT: Use train_transform for training (with augmentation)
    #            Use test_transform for validation (without augmentation)
    # Note: This dataset uses 'test' split for training and 'validation' for testing
    train_dataset = HotdogDataset(dataset['test'], transform=train_transform)
    test_dataset = HotdogDataset(dataset['validation'], transform=test_transform)

    # === CREATE DATA LOADERS ===
    # DataLoaders handle batching, shuffling, and loading data efficiently

    # Training DataLoader:
    # - shuffle=True: randomize order each epoch (helps learning)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Test DataLoader:
    # - shuffle=False: we don't need to shuffle for testing
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # === CREATE MODEL ===
    # Initialize the neural network and move it to the device (GPU or CPU)
    model = DigitRecognitionNet().to(device)

    # === CREATE OPTIMIZER ===
    # The optimizer updates model weights during training
    # Adam is a popular choice - it adapts the learning rate automatically
    # model.parameters() gives the optimizer access to all trainable weights
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("\nStarting training...\n")

    # === TRAINING LOOP ===
    # Train for the specified number of epochs
    for epoch in range(1, epochs + 1):
        # Train for one epoch (one pass through all training data)
        # Set visualize=True to save conv layer activations during training
        # viz_interval controls how often to save (every N batches)
        train(model, device, train_loader, optimizer, epoch,
              visualize=True, viz_interval=500)

        # Evaluate on test data to see how well we're doing
        test(model, device, test_loader)

    # === SAVE MODEL ===
    # Save the trained model weights to disk
    # state_dict() contains all the learned parameters
    torch.save(model.state_dict(), "hotdog_model.pt")
    print("Model saved to hotdog_model.pt")


if __name__ == '__main__':
    main()
