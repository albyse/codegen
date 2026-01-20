"""
Command-line interface for face detection system
"""
import os
import sys
import click
import logging
from typing import List, Optional
import json

from face_detector import create_detector
from utils import (
    get_image_files, 
    validate_image_format,
    format_detection_results,
    create_detection_summary
)
from config import get_config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@click.group()
@click.option('--method', '-m', default=None, help='Detection method (opencv or face_recognition)')
@click.option('--config-file', '-c', default=None, help='Path to configuration file')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.pass_context
def cli(ctx, method, config_file, verbose):
    """Face Detection System CLI"""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Initialize context
    ctx.ensure_object(dict)
    ctx.obj['method'] = method
    ctx.obj['config_file'] = config_file

@cli.command()
@click.argument('image_path', type=click.Path(exists=True))
@click.option('--output', '-o', help='Output image path (with bounding boxes)')
@click.option('--format', '-f', default='json', help='Output format (json or xml)')
@click.option('--save-results', '-s', help='Save results to file')
@click.pass_context
def detect(ctx, image_path, output, format, save_results):
    """Detect faces in a single image"""
    try:
        # Load configuration
        config = get_config()
        
        # Create detector
        method = ctx.obj['method'] or config.DETECTION_METHOD
        detector = create_detector(method=method, config=config)
        
        click.echo(f"Processing image: {image_path}")
        click.echo(f"Using detection method: {detector.method}")
        
        # Process image
        result = detector.process_image(image_path, output)
        
        if 'error' in result:
            click.echo(f"Error: {result['error']}", err=True)
            sys.exit(1)
        
        # Format and display results
        formatted_result = format_detection_results(result, format)
        click.echo(formatted_result)
        
        # Save results if requested
        if save_results:
            with open(save_results, 'w') as f:
                f.write(formatted_result)
            click.echo(f"Results saved to: {save_results}")
        
        # Summary
        faces_count = result['faces_detected']
        if faces_count > 0:
            click.echo(f"\n✅ Found {faces_count} face(s) in the image")
            if output:
                click.echo(f"📸 Output image saved to: {output}")
        else:
            click.echo("\n❌ No faces detected in the image")
            
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

@cli.command()
@click.argument('directory', type=click.Path(exists=True, file_okay=False, dir_okay=True))
@click.option('--output-dir', '-o', help='Output directory for processed images')
@click.option('--format', '-f', default='json', help='Output format (json or xml)')
@click.option('--save-results', '-s', help='Save batch results to file')
@click.option('--recursive', '-r', is_flag=True, help='Process subdirectories recursively')
@click.option('--min-faces', default=0, help='Only process images with at least N faces')
@click.pass_context
def batch(ctx, directory, output_dir, format, save_results, recursive, min_faces):
    """Process multiple images in a directory"""
    try:
        # Load configuration
        config = get_config()
        
        # Create detector
        method = ctx.obj['method'] or config.DETECTION_METHOD
        detector = create_detector(method=method, config=config)
        
        click.echo(f"Processing directory: {directory}")
        click.echo(f"Using detection method: {detector.method}")
        
        # Get image files
        if recursive:
            image_files = get_image_files(directory, config.SUPPORTED_FORMATS)
        else:
            image_files = []
            for file in os.listdir(directory):
                file_path = os.path.join(directory, file)
                if os.path.isfile(file_path) and validate_image_format(file, config.SUPPORTED_FORMATS):
                    image_files.append(file_path)
        
        if not image_files:
            click.echo("No supported image files found in directory")
            sys.exit(1)
        
        click.echo(f"Found {len(image_files)} image files")
        
        # Create output directory if specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Process images
        results = []
        with click.progressbar(image_files, label='Processing images') as bar:
            for image_path in bar:
                # Determine output path
                output_path = None
                if output_dir:
                    filename = os.path.basename(image_path)
                    name, ext = os.path.splitext(filename)
                    output_path = os.path.join(output_dir, f"{name}_detected{ext}")
                
                # Process image
                result = detector.process_image(image_path, output_path)
                
                # Filter by minimum faces if specified
                if result.get('faces_detected', 0) >= min_faces:
                    results.append(result)
        
        # Create summary
        summary = create_detection_summary(results)
        
        # Prepare final results
        final_results = {
            'summary': summary,
            'results': results
        }
        
        # Format and display results
        formatted_results = format_detection_results(final_results, format)
        
        # Save results if requested
        if save_results:
            with open(save_results, 'w') as f:
                f.write(formatted_results)
            click.echo(f"Results saved to: {save_results}")
        else:
            click.echo(formatted_results)
        
        # Display summary
        click.echo(f"\n📊 Processing Summary:")
        click.echo(f"   Total images: {summary['total_images_processed']}")
        click.echo(f"   Successful: {summary['successful_detections']}")
        click.echo(f"   Failed: {summary['failed_detections']}")
        click.echo(f"   Total faces: {summary['total_faces_detected']}")
        click.echo(f"   Average faces per image: {summary['average_faces_per_image']}")
        click.echo(f"   Success rate: {summary['success_rate']}%")
        
        if output_dir:
            click.echo(f"📁 Processed images saved to: {output_dir}")
            
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

@cli.command()
@click.pass_context
def config_info(ctx):
    """Display current configuration"""
    try:
        config = get_config()
        
        config_data = {
            'detection_method': config.DETECTION_METHOD,
            'confidence_threshold': config.CONFIDENCE_THRESHOLD,
            'min_face_size': config.MIN_FACE_SIZE,
            'max_image_size': config.MAX_IMAGE_SIZE,
            'supported_formats': config.SUPPORTED_FORMATS,
            'scale_factor': config.SCALE_FACTOR,
            'min_neighbors': config.MIN_NEIGHBORS,
            'output_format': config.OUTPUT_FORMAT,
            'draw_rectangles': config.DRAW_RECTANGLES,
            'rectangle_color': config.RECTANGLE_COLOR,
            'rectangle_thickness': config.RECTANGLE_THICKNESS
        }
        
        formatted_config = format_detection_results(config_data, 'json')
        click.echo("Current Configuration:")
        click.echo(formatted_config)
        
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

@cli.command()
@click.option('--method', '-m', required=True, type=click.Choice(['opencv', 'face_recognition']))
@click.argument('test_image', type=click.Path(exists=True))
@click.pass_context
def benchmark(ctx, method, test_image):
    """Benchmark detection methods on a test image"""
    try:
        import time
        
        config = get_config()
        
        click.echo(f"Benchmarking {method} method on: {test_image}")
        
        # Create detector
        detector = create_detector(method=method, config=config)
        
        # Warm up
        click.echo("Warming up...")
        for _ in range(3):
            detector.process_image(test_image)
        
        # Benchmark
        click.echo("Running benchmark...")
        times = []
        for i in range(10):
            start_time = time.time()
            result = detector.process_image(test_image)
            end_time = time.time()
            times.append(end_time - start_time)
            click.echo(f"Run {i+1}: {times[-1]:.3f}s - {result['faces_detected']} faces")
        
        # Calculate statistics
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        click.echo(f"\n📊 Benchmark Results for {method}:")
        click.echo(f"   Average time: {avg_time:.3f}s")
        click.echo(f"   Min time: {min_time:.3f}s")
        click.echo(f"   Max time: {max_time:.3f}s")
        click.echo(f"   Faces detected: {result['faces_detected']}")
        
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

@cli.command()
@click.pass_context
def list_methods(ctx):
    """List available detection methods"""
    methods = {
        'opencv': {
            'description': 'Fast Haar cascade-based detection',
            'pros': ['Fast processing', 'Low memory usage', 'Good for real-time'],
            'cons': ['Less accurate', 'Sensitive to lighting', 'May miss faces at angles']
        },
        'face_recognition': {
            'description': 'Deep learning-based detection with face encodings',
            'pros': ['High accuracy', 'Robust to lighting', 'Provides face encodings'],
            'cons': ['Slower processing', 'Higher memory usage', 'Requires more CPU']
        }
    }
    
    click.echo("Available Detection Methods:\n")
    
    for method, info in methods.items():
        click.echo(f"🔍 {method.upper()}")
        click.echo(f"   Description: {info['description']}")
        click.echo(f"   Pros: {', '.join(info['pros'])}")
        click.echo(f"   Cons: {', '.join(info['cons'])}")
        click.echo()

if __name__ == '__main__':
    cli()

