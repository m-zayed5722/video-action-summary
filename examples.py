"""
Example usage script for the Action Recognition system.

This script demonstrates how to use the ActionRecognizer class programmatically
and provides sample video processing examples.
"""

import os
import sys
from action_recognition import ActionRecognizer


def example_basic_usage():
    """
    Basic example of using the ActionRecognizer class.
    """
    print("=== Basic Usage Example ===")
    
    # Create recognizer instance
    recognizer = ActionRecognizer(model_name='MobileNetV2')
    
    # Example video path (replace with your actual video)
    video_path = "sample_video.mp4"
    
    if os.path.exists(video_path):
        print(f"Processing video: {video_path}")
        recognizer.process_video(video_path)
    else:
        print(f"Sample video not found at: {video_path}")
        print("Please provide a valid video file path.")


def example_programmatic_processing():
    """
    Example of processing video frames programmatically without display.
    """
    print("=== Programmatic Processing Example ===")
    
    import cv2
    import numpy as np
    
    # Create recognizer
    recognizer = ActionRecognizer()
    
    # Example: Process a single frame
    # Create a dummy frame (replace with actual frame from video)
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Preprocess the frame
    preprocessed = recognizer.preprocess_frame(dummy_frame)
    
    # Get prediction
    label, confidence = recognizer.predict_action(preprocessed)
    
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")


def example_batch_video_processing():
    """
    Example of processing multiple videos in a directory.
    """
    print("=== Batch Processing Example ===")
    
    # Directory containing videos (modify as needed)
    video_dir = "./videos"
    
    if not os.path.exists(video_dir):
        print(f"Video directory not found: {video_dir}")
        return
    
    # Supported video extensions
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.wmv')
    
    # Find all video files
    video_files = [
        f for f in os.listdir(video_dir)
        if f.lower().endswith(video_extensions)
    ]
    
    if not video_files:
        print("No video files found in the directory.")
        return
    
    print(f"Found {len(video_files)} video files:")
    for i, video in enumerate(video_files, 1):
        print(f"  {i}. {video}")
    
    # Process each video
    recognizer = ActionRecognizer()
    
    for video in video_files:
        video_path = os.path.join(video_dir, video)
        print(f"\nProcessing: {video}")
        
        try:
            recognizer.process_video(video_path)
        except KeyboardInterrupt:
            print("Processing interrupted by user.")
            break
        except Exception as e:
            print(f"Error processing {video}: {e}")
            continue


def example_custom_overlay():
    """
    Example showing how to customize the prediction overlay.
    """
    print("=== Custom Overlay Example ===")
    
    class CustomActionRecognizer(ActionRecognizer):
        """Extended ActionRecognizer with custom overlay."""
        
        def draw_prediction_overlay(self, frame, label, confidence):
            """Custom overlay with different styling."""
            import cv2
            
            # Get frame dimensions
            height, width = frame.shape[:2]
            
            # Create semi-transparent overlay area
            overlay = frame.copy()
            
            # Draw background rectangle
            cv2.rectangle(
                overlay,
                (10, 10),
                (width - 10, 80),
                (0, 0, 0),
                -1
            )
            
            # Blend with original frame
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Add prediction text
            text = f"Prediction: {label}"
            conf_text = f"Confidence: {confidence:.1%}"
            
            cv2.putText(
                frame, text, (20, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2
            )
            
            cv2.putText(
                frame, conf_text, (20, 65),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 0), 2
            )
            
            return frame
    
    # Use the custom recognizer
    custom_recognizer = CustomActionRecognizer()
    
    # Process video with custom overlay (provide your video path)
    video_path = "sample_video.mp4"
    if os.path.exists(video_path):
        custom_recognizer.process_video(video_path)
    else:
        print("Sample video not found for custom overlay demo.")


def main():
    """
    Main function to run examples.
    """
    examples = {
        '1': ('Basic Usage', example_basic_usage),
        '2': ('Programmatic Processing', example_programmatic_processing),
        '3': ('Batch Video Processing', example_batch_video_processing),
        '4': ('Custom Overlay', example_custom_overlay),
    }
    
    print("Action Recognition Examples")
    print("=" * 40)
    
    for key, (name, _) in examples.items():
        print(f"{key}. {name}")
    
    print("\nSelect an example to run (1-4), or 'q' to quit:")
    
    while True:
        choice = input("> ").strip().lower()
        
        if choice == 'q':
            print("Goodbye!")
            break
        elif choice in examples:
            name, func = examples[choice]
            print(f"\nRunning: {name}")
            print("-" * 30)
            try:
                func()
            except Exception as e:
                print(f"Error running example: {e}")
            print("\nPress Enter to continue...")
            input()
            break
        else:
            print("Invalid choice. Please select 1-4 or 'q' to quit.")


if __name__ == "__main__":
    main()