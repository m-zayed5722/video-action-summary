"""
Real-time Action Recognition from Video Files
============================================

This script performs real-time action recognition on video files using a pre-trained 
deep learning model. It uses TensorFlow/Keras for the model and OpenCV for video processing.

Author: GitHub Copilot
Date: September 17, 2025
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
import argparse
import sys
import os


class ActionRecognizer:
    """
    A class to handle real-time action recognition from video files.
    """
    
    def __init__(self, model_name='MobileNetV2'):
        """
        Initialize the ActionRecognizer with a pre-trained model.
        
        Args:
            model_name (str): Name of the pre-trained model to use
        """
        self.model = None
        self.model_name = model_name
        self.input_size = (224, 224)  # Standard input size for most models
        self.load_model()
    
    def load_model(self):
        """
        Load the pre-trained model from TensorFlow/Keras.
        """
        try:
            print(f"Loading {self.model_name} model...")
            if self.model_name == 'MobileNetV2':
                self.model = MobileNetV2(
                    weights='imagenet',
                    include_top=True,
                    input_shape=(224, 224, 3)
                )
            else:
                raise ValueError(f"Model {self.model_name} not supported")
            
            print("Model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
    
    def preprocess_frame(self, frame):
        """
        Preprocess a video frame for model input.
        
        Args:
            frame (numpy.ndarray): Input video frame
            
        Returns:
            numpy.ndarray: Preprocessed frame ready for model prediction
        """
        # Resize frame to model input size
        resized_frame = cv2.resize(frame, self.input_size)
        
        # Convert BGR to RGB (OpenCV uses BGR by default)
        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        
        # Add batch dimension
        batch_frame = np.expand_dims(rgb_frame, axis=0)
        
        # Preprocess for MobileNetV2 (normalization to [-1, 1])
        preprocessed_frame = preprocess_input(batch_frame)
        
        return preprocessed_frame
    
    def predict_action(self, preprocessed_frame):
        """
        Predict action from preprocessed frame.
        
        Args:
            preprocessed_frame (numpy.ndarray): Preprocessed frame
            
        Returns:
            tuple: (predicted_label, confidence_score)
        """
        try:
            # Make prediction
            predictions = self.model.predict(preprocessed_frame, verbose=0)
            
            # Decode predictions to get top prediction
            decoded_predictions = decode_predictions(predictions, top=1)[0]
            
            if decoded_predictions:
                class_id, label, confidence = decoded_predictions[0]
                return label.replace('_', ' ').title(), confidence
            else:
                return "Unknown", 0.0
                
        except Exception as e:
            print(f"Error during prediction: {e}")
            return "Error", 0.0
    
    def draw_prediction_overlay(self, frame, label, confidence):
        """
        Draw prediction overlay on the frame.
        
        Args:
            frame (numpy.ndarray): Video frame
            label (str): Predicted label
            confidence (float): Confidence score
            
        Returns:
            numpy.ndarray: Frame with overlay
        """
        # Create overlay text
        text = f"{label}: {confidence:.2%}"
        
        # Set up text properties
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        
        # Get text size for background rectangle
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )
        
        # Draw background rectangle
        cv2.rectangle(
            frame, 
            (10, 10), 
            (20 + text_width, 20 + text_height + baseline),
            (0, 0, 0), 
            -1  # Filled rectangle
        )
        
        # Draw text
        cv2.putText(
            frame, 
            text, 
            (15, 15 + text_height), 
            font, 
            font_scale, 
            (0, 255, 0),  # Green color
            thickness
        )
        
        # Add confidence bar
        bar_width = 200
        bar_height = 10
        bar_x = 15
        bar_y = 40 + text_height
        
        # Background bar (gray)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (100, 100, 100),
            -1
        )
        
        # Confidence bar (green)
        confidence_width = int(bar_width * confidence)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + confidence_width, bar_y + bar_height),
            (0, 255, 0),
            -1
        )
        
        return frame
    
    def process_video(self, video_path):
        """
        Process video file and perform real-time action recognition.
        
        Args:
            video_path (str): Path to the video file
        """
        # Check if video file exists
        if not os.path.exists(video_path):
            print(f"Error: Video file '{video_path}' not found!")
            return
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file '{video_path}'")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video Properties:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total Frames: {total_frames}")
        print(f"  Duration: {total_frames/fps:.2f} seconds")
        print(f"\nPress 'q' to quit, 'p' to pause/resume")
        
        frame_count = 0
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                
                if not ret:
                    print("End of video or failed to read frame")
                    break
                
                frame_count += 1
                
                # Preprocess frame
                preprocessed_frame = self.preprocess_frame(frame)
                
                # Predict action
                label, confidence = self.predict_action(preprocessed_frame)
                
                # Draw overlay
                frame_with_overlay = self.draw_prediction_overlay(
                    frame, label, confidence
                )
                
                # Add frame counter
                cv2.putText(
                    frame_with_overlay,
                    f"Frame: {frame_count}/{total_frames}",
                    (width - 200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1
                )
            
            else:
                # If paused, keep showing the same frame
                frame_with_overlay = frame_with_overlay if 'frame_with_overlay' in locals() else frame
            
            # Display the frame
            cv2.imshow('Action Recognition', frame_with_overlay)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Quitting...")
                break
            elif key == ord('p'):
                paused = not paused
                print("Paused" if paused else "Resumed")
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("Video processing completed!")


def main():
    """
    Main function to run the action recognition script.
    """
    parser = argparse.ArgumentParser(description='Real-time Action Recognition from Video Files')
    parser.add_argument(
        'video_path', 
        help='Path to the video file to process'
    )
    parser.add_argument(
        '--model', 
        default='MobileNetV2',
        choices=['MobileNetV2'],
        help='Pre-trained model to use (default: MobileNetV2)'
    )
    
    args = parser.parse_args()
    
    # Print header
    print("=" * 60)
    print("Real-time Action Recognition from Video Files")
    print("=" * 60)
    
    try:
        # Initialize recognizer
        recognizer = ActionRecognizer(model_name=args.model)
        
        # Process video
        recognizer.process_video(args.video_path)
        
    except KeyboardInterrupt:
        print("\nProgram interrupted by user")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()