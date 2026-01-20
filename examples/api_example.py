"""
API usage examples for the face detection system
"""
import requests
import json
import base64
import os
import sys
from io import BytesIO
from PIL import Image
import numpy as np

# Configuration
API_BASE_URL = 'http://localhost:5000/api/v1'

def test_api_health():
    """Test API health endpoint"""
    print("=== Testing API Health ===")
    
    try:
        response = requests.get(f'{API_BASE_URL}/health')
        if response.status_code == 200:
            data = response.json()
            print(f"✅ API is healthy")
            print(f"Service: {data['service']}")
            print(f"Version: {data['version']}")
            print(f"Detector method: {data['detector_method']}")
        else:
            print(f"❌ API health check failed: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running.")
        print("Start the server with: python app.py")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

def test_single_image_detection():
    """Test single image detection endpoint"""
    print("\n=== Testing Single Image Detection ===")
    
    # Create a sample image
    sample_image = create_sample_image()
    
    # Convert to bytes
    _, buffer = cv2.imencode('.jpg', sample_image)
    image_bytes = BytesIO(buffer.tobytes())
    
    try:
        # Send request
        files = {'image': ('test.jpg', image_bytes, 'image/jpeg')}
        data = {
            'draw_boxes': 'true',
            'return_image': 'true'
        }
        
        response = requests.post(f'{API_BASE_URL}/detect', files=files, data=data)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Detection successful")
            print(f"Faces detected: {result['faces_detected']}")
            print(f"Image size: {result['image_size']['width']}x{result['image_size']['height']}")
            print(f"Method used: {result['method']}")
            
            # Save returned image if available
            if 'processed_image' in result:
                # Decode base64 image
                image_data = result['processed_image'].split(',')[1]
                image_bytes = base64.b64decode(image_data)
                
                with open('output/api_result.jpg', 'wb') as f:
                    f.write(image_bytes)
                print("📸 Processed image saved to: output/api_result.jpg")
            
            # Print face details
            for i, face in enumerate(result['faces']):
                bbox = face['bbox']
                print(f"Face {i+1}: ({bbox['x']}, {bbox['y']}) "
                      f"{bbox['width']}x{bbox['height']} "
                      f"confidence: {face['confidence']:.2f}")
        else:
            print(f"❌ Detection failed: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"❌ Error: {e}")

def test_batch_detection():
    """Test batch detection endpoint"""
    print("\n=== Testing Batch Detection ===")
    
    # Create multiple sample images
    images = []
    for i in range(3):
        sample_image = create_sample_image(add_noise=(i % 2 == 0))
        _, buffer = cv2.imencode('.jpg', sample_image)
        images.append(('images', (f'test_{i}.jpg', BytesIO(buffer.tobytes()), 'image/jpeg')))
    
    try:
        response = requests.post(f'{API_BASE_URL}/batch', files=images)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Batch detection successful")
            
            # Print summary
            summary = result['summary']
            print(f"Total images: {summary['total_images_processed']}")
            print(f"Successful: {summary['successful_detections']}")
            print(f"Total faces: {summary['total_faces_detected']}")
            print(f"Average faces per image: {summary['average_faces_per_image']}")
            
            # Print individual results
            for i, img_result in enumerate(result['results']):
                print(f"Image {i+1} ({img_result['filename']}): "
                      f"{img_result['faces_detected']} faces")
        else:
            print(f"❌ Batch detection failed: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"❌ Error: {e}")

def test_config_endpoints():
    """Test configuration endpoints"""
    print("\n=== Testing Configuration Endpoints ===")
    
    try:
        # Get current config
        response = requests.get(f'{API_BASE_URL}/config')
        if response.status_code == 200:
            config = response.json()
            print("✅ Current configuration:")
            for key, value in config.items():
                print(f"  {key}: {value}")
        
        # Get available methods
        response = requests.get(f'{API_BASE_URL}/methods')
        if response.status_code == 200:
            methods = response.json()
            print(f"\n✅ Available methods: {methods['available_methods']}")
            print(f"Current method: {methods['current_method']}")
            
            for method, desc in methods['descriptions'].items():
                print(f"  {method}: {desc}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def test_method_switching():
    """Test switching detection methods"""
    print("\n=== Testing Method Switching ===")
    
    methods_to_test = ['opencv', 'face_recognition']
    
    for method in methods_to_test:
        try:
            # Switch method
            response = requests.post(f'{API_BASE_URL}/switch_method', 
                                   json={'method': method})
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Switched to {method}: {result['message']}")
                
                # Test detection with new method
                sample_image = create_sample_image()
                _, buffer = cv2.imencode('.jpg', sample_image)
                image_bytes = BytesIO(buffer.tobytes())
                
                files = {'image': ('test.jpg', image_bytes, 'image/jpeg')}
                detect_response = requests.post(f'{API_BASE_URL}/detect', files=files)
                
                if detect_response.status_code == 200:
                    detect_result = detect_response.json()
                    print(f"  Detection with {method}: {detect_result['faces_detected']} faces")
                else:
                    print(f"  ❌ Detection failed with {method}")
            else:
                print(f"❌ Failed to switch to {method}: {response.status_code}")
                
        except Exception as e:
            print(f"❌ Error testing {method}: {e}")

def create_sample_image(width=300, height=200, add_noise=False):
    """Create a sample image for testing"""
    import cv2
    import numpy as np
    
    # Create blank image
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image.fill(128)  # Gray background
    
    # Add a simple face-like pattern
    center_x, center_y = width // 2, height // 2
    
    # Face outline
    cv2.circle(image, (center_x, center_y), 60, (200, 200, 200), -1)
    
    # Eyes
    cv2.circle(image, (center_x - 20, center_y - 15), 5, (0, 0, 0), -1)
    cv2.circle(image, (center_x + 20, center_y - 15), 5, (0, 0, 0), -1)
    
    # Mouth
    cv2.ellipse(image, (center_x, center_y + 20), (15, 8), 0, 0, 180, (0, 0, 0), 2)
    
    # Add noise if requested
    if add_noise:
        noise = np.random.randint(0, 30, image.shape, dtype=np.uint8)
        image = cv2.add(image, noise)
    
    return image

def main():
    """Run all API examples"""
    print("Face Detection API - Usage Examples")
    print("=" * 50)
    
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    # Test API availability first
    if not test_api_health():
        print("\n❌ API is not available. Please start the server first:")
        print("python app.py")
        return
    
    try:
        test_single_image_detection()
        test_batch_detection()
        test_config_endpoints()
        test_method_switching()
        
        print("\n✅ All API examples completed successfully!")
        print("Check the 'output' directory for generated images.")
        
    except Exception as e:
        print(f"\n❌ Error running API examples: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    # Import cv2 here to avoid import issues
    try:
        import cv2
        main()
    except ImportError:
        print("❌ OpenCV not installed. Install with: pip install opencv-python")
        sys.exit(1)

