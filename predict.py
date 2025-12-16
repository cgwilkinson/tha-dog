"""
Prediction script for hotdog/not-hotdog classifier.

This script:
1. Loads a trained model from disk
2. Loads test images from the dataset
3. Makes predictions on those images
4. Creates a visualization showing predictions vs. actual labels
"""

import torch
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from datasets import load_dataset
from model import DigitRecognitionNet
from train import HotdogDataset


def predict_single_image(model, device, image_tensor):
    """
    Predict whether a single image is a hotdog or not.
    
    This function takes a single image and runs it through the trained model
    to get a prediction.
    
    Args:
        model: Trained neural network model
        device: Device to run on (cuda or cpu)
        image_tensor: Image tensor of shape (3, 224, 224)
                     - 3 color channels (RGB)
                     - 224x224 pixels
    
    Returns:
        Predicted class as an integer:
        - 0 = not hotdog
        - 1 = hotdog
    """
    # Set model to evaluation mode (disables dropout, etc.)
    model.eval()
    
    # Disable gradient computation (we're not training, just predicting)
    with torch.no_grad():
        # Add batch dimension: (3, 224, 224) -> (1, 3, 224, 224)
        # The model expects a batch, even if it's just one image
        image_tensor = image_tensor.unsqueeze(0).to(device)
        
        # Run the image through the model
        # output shape: (1, 2) - two scores, one for each class
        output = model(image_tensor)
        
        # Get the class with the highest score
        # argmax returns the index (0 or 1) of the maximum value
        prediction = output.argmax(dim=1, keepdim=True)
        
        # Convert from tensor to Python integer
        return prediction.item()


def visualize_predictions(model, device, test_loader, num_images=10):
    """
    Visualize predictions on test images.
    
    This function creates a grid of images showing the model's predictions
    compared to the actual labels. Correct predictions are shown in green,
    incorrect predictions in red.
    
    Args:
        model: Trained neural network model
        device: Device to run on (cuda or cpu)
        test_loader: DataLoader that provides batches of test images
        num_images: Number of images to visualize (default: 10)
    """
    # Set model to evaluation mode
    model.eval()
    
    # Define human-readable class names
    # 0 = Not Hotdog, 1 = Hotdog
    class_names = ['Not Hotdog', 'Hotdog']
    
    # === GET TEST IMAGES ===
    # Get one batch of test images from the DataLoader
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    
    # === MAKE PREDICTIONS ===
    with torch.no_grad():
        # Move images to device (GPU or CPU)
        images = images.to(device)
        
        # Run images through the model
        # outputs shape: (batch_size, 2) - scores for each class
        outputs = model(images)
        
        # Get the predicted class for each image
        # argmax finds which class (0 or 1) has the higher score
        predictions = outputs.argmax(dim=1)
    
    # === CREATE VISUALIZATION ===
    # Create a 2x5 grid of subplots (10 images total)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()  # Flatten 2D array of axes to 1D for easier indexing
    
    # Plot each image with its prediction
    for i in range(min(num_images, len(images))):
        # === DENORMALIZE IMAGE FOR DISPLAY ===
        # The model uses normalized images (mean=0, std=1)
        # We need to reverse this to show the original colors
        img = images[i].cpu()  # Move to CPU for plotting
        
        # Reverse the normalization:
        # 1. Multiply by standard deviation
        img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        
        # 2. Add back the mean
        img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        
        # 3. Clamp values to [0, 1] range (in case of small numerical errors)
        img = torch.clamp(img, 0, 1)
        
        # === DISPLAY IMAGE ===
        # Convert from (3, 224, 224) to (224, 224, 3) for matplotlib
        # matplotlib expects (height, width, channels)
        axes[i].imshow(img.permute(1, 2, 0))
        
        # === CREATE TITLE ===
        # Convert numeric labels to text
        pred_label = class_names[predictions[i].item()]
        true_label = class_names[labels[i].item()]
        
        # Color code: green if correct, red if wrong
        color = 'green' if predictions[i] == labels[i] else 'red'
        
        # Set title showing prediction and actual label
        axes[i].set_title(f'Pred: {pred_label}\nTrue: {true_label}', color=color)
        
        # Hide axis ticks for cleaner look
        axes[i].axis('off')
    
    # === SAVE FIGURE ===
    # Adjust spacing and save to file
    plt.tight_layout()
    plt.savefig('hotdog_predictions.png', dpi=100, bbox_inches='tight')
    print("Predictions saved to hotdog_predictions.png")


def main():
    """
    Main prediction function.
    
    This function:
    1. Loads the trained model from disk
    2. Loads test images
    3. Makes predictions
    4. Creates a visualization
    """
    
    # === SETUP DEVICE ===
    # Check if GPU is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # === LOAD MODEL ===
    # Create the model architecture (empty, untrained)
    model = DigitRecognitionNet().to(device)
    
    # Load the trained weights from disk
    try:
        # state_dict contains all the learned parameters
        # map_location ensures weights are loaded to the correct device (CPU/GPU)
        model.load_state_dict(torch.load("hotdog_model.pt", map_location=device))
        print("Model loaded successfully!")
    except FileNotFoundError:
        print("Error: hotdog_model.pt not found. Please train the model first using train.py")
        return
    
    # === PREPARE TEST DATA ===
    # Use the SAME transforms as training
    # This is critical - the model expects normalized 224x224 images
    transform = transforms.Compose([
        transforms.Resize((224, 224)),          # Resize to model input size
        transforms.ToTensor(),                  # Convert to tensor
        transforms.Normalize(                   # Normalize using ImageNet stats
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Load the test dataset from Hugging Face
    print("Loading hotdog dataset from Hugging Face...")
    dataset = load_dataset("antareepdey/Hotdog-or-not-a-hotdog")
    
    # Wrap with our custom Dataset class
    test_dataset = HotdogDataset(dataset['validation'], transform=transform)
    
    # Create DataLoader for batching
    # shuffle=True gives us random images each time we run
    test_loader = DataLoader(test_dataset, batch_size=10, shuffle=True)
    
    print(f"Test samples: {len(test_dataset)}")
    
    # === MAKE PREDICTIONS AND VISUALIZE ===
    # This will create and save hotdog_predictions.png
    visualize_predictions(model, device, test_loader)


if __name__ == '__main__':
    main()
