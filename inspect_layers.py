"""
Standalone script to inspect conv layers of a trained model.

Usage:
    python inspect_layers.py                        # Uses first test image
    python inspect_layers.py --image-idx 5          # Uses 6th test image
    python inspect_layers.py --layer conv2          # Focus on specific layer
"""

import torch
from torchvision import transforms
from datasets import load_dataset
from model import DigitRecognitionNet
from visualize_layers import visualize_conv_layers, visualize_single_layer_grid
import argparse


def main():
    parser = argparse.ArgumentParser(description='Visualize conv layers of trained model')
    parser.add_argument('--model', type=str, default='hotdog_model.pt',
                        help='Path to model file (default: hotdog_model.pt)')
    parser.add_argument('--image-idx', type=int, default=0,
                        help='Index of test image to use (default: 0)')
    parser.add_argument('--layer', type=str, choices=['all', 'conv1', 'conv2', 'conv3', 'conv4'],
                        default='all', help='Which layer to visualize (default: all)')
    parser.add_argument('--output-dir', type=str, default='layer_inspection',
                        help='Output directory (default: layer_inspection)')
    args = parser.parse_args()
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = DigitRecognitionNet().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    print("Model loaded successfully!")
    
    # Load test data
    print("Loading test dataset...")
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    dataset = load_dataset("antareepdey/Hotdog-or-not-a-hotdog")
    test_dataset = dataset['validation']
    
    # Get sample image
    sample = test_dataset[args.image_idx]
    image = sample['image']
    label = sample['label']
    label_name = 'hotdog' if label == 1 else 'not hotdog'
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image_tensor = test_transform(image)
    
    print(f"\nVisualizing image {args.image_idx} (label: {label_name})")
    print(f"Image shape: {image_tensor.shape}")
    
    # Visualize layers
    if args.layer == 'all':
        print(f"\nGenerating visualization for all conv layers...")
        save_file = visualize_conv_layers(model, image_tensor, device,
                                          args.output_dir, epoch=0, batch_idx=args.image_idx)
        print(f"✓ Saved overview: {save_file}")
        
        # Also create detailed views for each layer
        for layer in ['conv1', 'conv2', 'conv3', 'conv4']:
            save_file = visualize_single_layer_grid(model, image_tensor, device,
                                                     args.output_dir, epoch=0, 
                                                     batch_idx=args.image_idx, 
                                                     layer_name=layer)
            print(f"✓ Saved {layer} detail: {save_file}")
    else:
        print(f"\nGenerating detailed visualization for {args.layer}...")
        save_file = visualize_single_layer_grid(model, image_tensor, device,
                                                 args.output_dir, epoch=0, 
                                                 batch_idx=args.image_idx, 
                                                 layer_name=args.layer)
        print(f"✓ Saved: {save_file}")
    
    print(f"\nDone! Check the '{args.output_dir}/' directory for visualizations.")


if __name__ == '__main__':
    main()
