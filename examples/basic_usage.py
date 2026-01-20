"""
Basic usage examples for the face detection system
"""
import os
import sys
import cv2
import numpy as np

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_detector import create_detector
from utils import load_image_safe, save_image_safe
from config import get_config

def example_single_image_detection():
    """Example: Detect faces in a single image"""
    print("=== Single Image Detection Example ===")
    
    # Create detector
    detector = create_detector(method='opencv')
    
    # Create a sample image with a simple face-like pattern
    # In real usage, you would load an actual image
    sample_image = create_sample_image()
    
    # Detect faces
    faces = detector.detect_faces(sample_image)
    
    print(f"Detected {len(faces)} faces")
    for i, face in enumerate(faces):
        bbox = face['bbox']
        print(f"Face {i+1}: x={bbox['x']}, y={bbox['y']}, "
              f"width={bbox['width']}, height={bbox['height']}, "
              f"confidence={face['confidence']:.2f}")
    
    # Draw bounding boxes
    if faces:
        result_image = detector.draw_faces(sample_image, faces)
        save_image_safe(result_image, 'output/example_result.jpg')
        print("Result saved to: output/example_result.jpg")

def example_batch_processing():
    """Example: Process multiple images"""
    print("\n=== Batch Processing Example ===")
    
    # Create detector
    detector = create_detector(method='face_recognition')
    
    # Create sample images
    sample_images = [
        ('sample1.jpg', create_sample_image()),
        ('sample2.jpg', create_sample_image(add_noise=True)),
        ('sample3.jpg', create_sample_image(scale=0.5))
    ]
    
    results = []
    for filename, image in sample_images:
        faces = detector.detect_faces(image)
        result = {
            'filename': filename,
            'faces_detected': len(faces),
            'faces': faces
        }
        results.append(result)
        print(f"{filename}: {len(faces)} faces detected")
    
    # Summary
    total_faces = sum(r['faces_detected'] for r in results)
    print(f"\nTotal faces detected across all images: {total_faces}")

def example_method_comparison():
    """Example: Compare different detection methods"""
    print("\n=== Method Comparison Example ===")
    
    sample_image = create_sample_image()
    methods = ['opencv', 'face_recognition']
    
    for method in methods:
        try:
            detector = create_detector(method=method)
            faces = detector.detect_faces(sample_image)
            print(f"{method.upper()}: {len(faces)} faces detected")
            
            for i, face in enumerate(faces):
                print(f"  Face {i+1}: confidence={face['confidence']:.2f}")
                
        except Exception as e:
            print(f"{method.upper()}: Error - {e}")

def example_configuration():
    """Example: Using custom configuration"""
    print("\n=== Custom Configuration Example ===")
    
    # Get default config
    config = get_config()
    
    # Modify settings
    config.CONFIDENCE_THRESHOLD = 0.3
    config.MIN_FACE_SIZE = 20
    config.RECTANGLE_COLOR = (255, 0, 0)  # Red rectangles
    
    # Create detector with custom config
    detector = create_detector(method='opencv', config=config)
    
    sample_image = create_sample_image()
    faces = detector.detect_faces(sample_image)
    
    print(f"With custom config: {len(faces)} faces detected")
    print(f"Confidence threshold: {config.CONFIDENCE_THRESHOLD}")
    print(f"Min face size: {config.MIN_FACE_SIZE}")

def create_sample_image(width=400, height=300, add_noise=False, scale=1.0):
    """
    Create a sample image for testing
    
    Args:
        width: Image width
        height: Image height
        add_noise: Add random noise
        scale: Scale factor
        
    Returns:
        Sample image as numpy array
    """
    # Create blank image
    image = np.zeros((int(height * scale), int(width * scale), 3), dtype=np.uint8)
    image.fill(128)  # Gray background
    
    # Add some simple shapes that might be detected as faces
    center_x, center_y = int(width * scale // 2), int(height * scale // 2)
    
    # Draw a circle (face-like shape)
    cv2.circle(image, (center_x, center_y), int(50 * scale), (200, 200, 200), -1)
    
    # Add "eyes"
    eye_offset = int(20 * scale)
    cv2.circle(image, (center_x - eye_offset, center_y - int(10 * scale)), 
               int(5 * scale), (0, 0, 0), -1)
    cv2.circle(image, (center_x + eye_offset, center_y - int(10 * scale)), 
               int(5 * scale), (0, 0, 0), -1)
    
    # Add "mouth"
    cv2.ellipse(image, (center_x, center_y + int(20 * scale)), 
                (int(15 * scale), int(8 * scale)), 0, 0, 180, (0, 0, 0), 2)
    
    # Add noise if requested
    if add_noise:
        noise = np.random.randint(0, 50, image.shape, dtype=np.uint8)
        image = cv2.add(image, noise)
    
    return image

def main():
    """Run all examples"""
    print("Face Detection System - Basic Usage Examples")
    print("=" * 50)
    
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    try:
        example_single_image_detection()
        example_batch_processing()
        example_method_comparison()
        example_configuration()
        
        print("\n✅ All examples completed successfully!")
        print("Check the 'output' directory for generated images.")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()

