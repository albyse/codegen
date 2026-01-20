"""
Utility functions for the face detection system
"""
import os
import cv2
import numpy as np
from PIL import Image
import logging
from typing import List, Dict, Tuple, Optional, Union
import json
import xml.etree.ElementTree as ET
from datetime import datetime

logger = logging.getLogger(__name__)

def validate_image_format(filename: str, supported_formats: List[str]) -> bool:
    """
    Validate if image format is supported
    
    Args:
        filename: Image filename
        supported_formats: List of supported file extensions
        
    Returns:
        True if format is supported
    """
    ext = filename.lower().split('.')[-1]
    return ext in [fmt.lower() for fmt in supported_formats]

def resize_image(image: np.ndarray, max_size: int) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: Input image
        max_size: Maximum dimension size
        
    Returns:
        Resized image
    """
    height, width = image.shape[:2]
    
    if max(height, width) <= max_size:
        return image
    
    # Calculate scaling factor
    scale = max_size / max(height, width)
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

def load_image_safe(image_path: str, max_size: Optional[int] = None) -> Optional[np.ndarray]:
    """
    Safely load an image with error handling
    
    Args:
        image_path: Path to image file
        max_size: Optional maximum size for resizing
        
    Returns:
        Loaded image or None if failed
    """
    try:
        # Check if file exists
        if not os.path.exists(image_path):
            logger.error(f"Image file not found: {image_path}")
            return None
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            # Try with PIL as fallback
            pil_image = Image.open(image_path)
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return None
        
        # Resize if needed
        if max_size:
            image = resize_image(image, max_size)
        
        return image
        
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None

def save_image_safe(image: np.ndarray, output_path: str) -> bool:
    """
    Safely save an image with error handling
    
    Args:
        image: Image to save
        output_path: Output file path
        
    Returns:
        True if successful
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save image
        success = cv2.imwrite(output_path, image)
        if success:
            logger.info(f"Image saved successfully: {output_path}")
            return True
        else:
            logger.error(f"Failed to save image: {output_path}")
            return False
            
    except Exception as e:
        logger.error(f"Error saving image {output_path}: {e}")
        return False

def get_image_files(directory: str, supported_formats: List[str]) -> List[str]:
    """
    Get all image files from a directory
    
    Args:
        directory: Directory path
        supported_formats: List of supported file extensions
        
    Returns:
        List of image file paths
    """
    image_files = []
    
    try:
        for root, dirs, files in os.walk(directory):
            for file in files:
                if validate_image_format(file, supported_formats):
                    image_files.append(os.path.join(root, file))
        
        logger.info(f"Found {len(image_files)} image files in {directory}")
        return sorted(image_files)
        
    except Exception as e:
        logger.error(f"Error scanning directory {directory}: {e}")
        return []

def format_detection_results(results: Dict, output_format: str = 'json') -> str:
    """
    Format detection results in specified format
    
    Args:
        results: Detection results dictionary
        output_format: Output format ('json' or 'xml')
        
    Returns:
        Formatted results string
    """
    if output_format.lower() == 'json':
        return json.dumps(results, indent=2, default=str)
    
    elif output_format.lower() == 'xml':
        return dict_to_xml(results)
    
    else:
        raise ValueError(f"Unsupported output format: {output_format}")

def dict_to_xml(data: Dict, root_name: str = 'detection_results') -> str:
    """
    Convert dictionary to XML string
    
    Args:
        data: Dictionary to convert
        root_name: Root element name
        
    Returns:
        XML string
    """
    def _dict_to_xml_element(parent, data):
        if isinstance(data, dict):
            for key, value in data.items():
                child = ET.SubElement(parent, str(key))
                _dict_to_xml_element(child, value)
        elif isinstance(data, list):
            for i, item in enumerate(data):
                child = ET.SubElement(parent, f'item_{i}')
                _dict_to_xml_element(child, item)
        else:
            parent.text = str(data)
    
    root = ET.Element(root_name)
    _dict_to_xml_element(root, data)
    
    # Pretty print XML
    ET.indent(root, space="  ", level=0)
    return ET.tostring(root, encoding='unicode')

def calculate_face_area(bbox: Dict) -> int:
    """
    Calculate face area from bounding box
    
    Args:
        bbox: Bounding box dictionary with x, y, width, height
        
    Returns:
        Face area in pixels
    """
    return bbox['width'] * bbox['height']

def calculate_face_center(bbox: Dict) -> Tuple[int, int]:
    """
    Calculate face center coordinates
    
    Args:
        bbox: Bounding box dictionary
        
    Returns:
        Tuple of (center_x, center_y)
    """
    center_x = bbox['x'] + bbox['width'] // 2
    center_y = bbox['y'] + bbox['height'] // 2
    return (center_x, center_y)

def filter_faces_by_size(faces: List[Dict], min_area: int = 900) -> List[Dict]:
    """
    Filter faces by minimum area
    
    Args:
        faces: List of face detection results
        min_area: Minimum face area in pixels
        
    Returns:
        Filtered list of faces
    """
    filtered_faces = []
    for face in faces:
        area = calculate_face_area(face['bbox'])
        if area >= min_area:
            filtered_faces.append(face)
    
    logger.info(f"Filtered {len(faces)} faces to {len(filtered_faces)} based on size")
    return filtered_faces

def merge_overlapping_faces(faces: List[Dict], overlap_threshold: float = 0.3) -> List[Dict]:
    """
    Merge overlapping face detections
    
    Args:
        faces: List of face detection results
        overlap_threshold: Minimum overlap ratio to merge faces
        
    Returns:
        List of merged faces
    """
    if len(faces) <= 1:
        return faces
    
    def calculate_overlap(bbox1: Dict, bbox2: Dict) -> float:
        """Calculate overlap ratio between two bounding boxes"""
        x1_min, y1_min = bbox1['x'], bbox1['y']
        x1_max, y1_max = x1_min + bbox1['width'], y1_min + bbox1['height']
        
        x2_min, y2_min = bbox2['x'], bbox2['y']
        x2_max, y2_max = x2_min + bbox2['width'], y2_min + bbox2['height']
        
        # Calculate intersection
        x_overlap = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
        y_overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
        intersection = x_overlap * y_overlap
        
        # Calculate union
        area1 = bbox1['width'] * bbox1['height']
        area2 = bbox2['width'] * bbox2['height']
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    merged_faces = []
    used_indices = set()
    
    for i, face1 in enumerate(faces):
        if i in used_indices:
            continue
        
        # Find overlapping faces
        overlapping_faces = [face1]
        used_indices.add(i)
        
        for j, face2 in enumerate(faces[i+1:], i+1):
            if j in used_indices:
                continue
            
            overlap = calculate_overlap(face1['bbox'], face2['bbox'])
            if overlap >= overlap_threshold:
                overlapping_faces.append(face2)
                used_indices.add(j)
        
        # Merge overlapping faces (keep the one with highest confidence)
        best_face = max(overlapping_faces, key=lambda f: f['confidence'])
        merged_faces.append(best_face)
    
    logger.info(f"Merged {len(faces)} faces to {len(merged_faces)}")
    return merged_faces

def create_detection_summary(results: List[Dict]) -> Dict:
    """
    Create summary statistics from detection results
    
    Args:
        results: List of detection results
        
    Returns:
        Summary dictionary
    """
    total_images = len(results)
    total_faces = sum(r.get('faces_detected', 0) for r in results)
    successful_detections = len([r for r in results if 'error' not in r])
    failed_detections = total_images - successful_detections
    
    # Calculate average faces per image
    avg_faces = total_faces / total_images if total_images > 0 else 0
    
    # Find images with most faces
    max_faces_result = max(results, key=lambda r: r.get('faces_detected', 0)) if results else None
    
    summary = {
        'timestamp': datetime.now().isoformat(),
        'total_images_processed': total_images,
        'successful_detections': successful_detections,
        'failed_detections': failed_detections,
        'total_faces_detected': total_faces,
        'average_faces_per_image': round(avg_faces, 2),
        'max_faces_in_single_image': max_faces_result.get('faces_detected', 0) if max_faces_result else 0,
        'success_rate': round(successful_detections / total_images * 100, 2) if total_images > 0 else 0
    }
    
    return summary

