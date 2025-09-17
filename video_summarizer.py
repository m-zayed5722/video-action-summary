"""
Video Content Summarizer
========================

This script analyzes a video file and generates a summary of the detected
actions, objects, and activities using a pre-trained deep learning model.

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
from collections import Counter
import time


class VideoSummarizer:
    """
    A class to analyze video content and generate summaries.
    """
    
    def __init__(self, model_name='MobileNetV2'):
        """
        Initialize the VideoSummarizer with a pre-trained model.
        
        Args:
            model_name (str): Name of the pre-trained model to use
        """
        self.model = None
        self.model_name = model_name
        self.input_size = (224, 224)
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
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        
        # Add batch dimension
        batch_frame = np.expand_dims(rgb_frame, axis=0)
        
        # Preprocess for MobileNetV2
        preprocessed_frame = preprocess_input(batch_frame)
        
        return preprocessed_frame
    
    def predict_frame_content(self, preprocessed_frame):
        """
        Predict content from preprocessed frame.
        
        Args:
            preprocessed_frame (numpy.ndarray): Preprocessed frame
            
        Returns:
            tuple: (predicted_label, confidence_score)
        """
        try:
            # Make prediction
            predictions = self.model.predict(preprocessed_frame, verbose=0)
            
            # Get top 3 predictions for better analysis
            decoded_predictions = decode_predictions(predictions, top=3)[0]
            
            results = []
            for class_id, label, confidence in decoded_predictions:
                clean_label = label.replace('_', ' ').title()
                results.append((clean_label, confidence))
            
            return results
                
        except Exception as e:
            print(f"Error during prediction: {e}")
            return [("Error", 0.0)]
    
    def analyze_video(self, video_path, sample_rate=30):
        """
        Analyze video content and generate summary.
        
        Args:
            video_path (str): Path to the video file
            sample_rate (int): Analyze every Nth frame (default: 30)
            
        Returns:
            dict: Analysis results
        """
        # Check if video file exists
        if not os.path.exists(video_path):
            print(f"Error: Video file '{video_path}' not found!")
            return None
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file '{video_path}'")
            return None
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps
        
        print(f"\nAnalyzing Video: {os.path.basename(video_path)}")
        print(f"Resolution: {width}x{height}")
        print(f"Duration: {duration:.2f} seconds ({total_frames} frames)")
        print(f"FPS: {fps}")
        print(f"Sampling every {sample_rate} frames...")
        
        # Storage for predictions
        all_predictions = []
        confidence_scores = []
        frame_count = 0
        analyzed_frames = 0
        
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_count += 1
            
            # Sample frames at specified rate
            if frame_count % sample_rate == 0:
                analyzed_frames += 1
                
                # Show progress
                progress = (frame_count / total_frames) * 100
                print(f"\rProgress: {progress:.1f}% ({analyzed_frames} frames analyzed)", end='')
                
                # Preprocess and predict
                preprocessed_frame = self.preprocess_frame(frame)
                predictions = self.predict_frame_content(preprocessed_frame)
                
                # Store results
                for label, confidence in predictions:
                    all_predictions.append(label)
                    confidence_scores.append(confidence)
        
        print(f"\nAnalysis complete! Processed {analyzed_frames} frames in {time.time() - start_time:.2f} seconds")
        
        # Clean up
        cap.release()
        
        # Generate summary
        summary = self.generate_summary(all_predictions, confidence_scores, {
            'duration': duration,
            'total_frames': total_frames,
            'analyzed_frames': analyzed_frames,
            'sample_rate': sample_rate,
            'resolution': f"{width}x{height}",
            'fps': fps
        })
        
        return summary
    
    def generate_summary(self, predictions, confidences, video_info):
        """
        Generate a readable summary from predictions.
        
        Args:
            predictions (list): List of predicted labels
            confidences (list): List of confidence scores
            video_info (dict): Video metadata
            
        Returns:
            dict: Summary information
        """
        # Count predictions
        prediction_counts = Counter(predictions)
        
        # Calculate average confidence
        avg_confidence = np.mean(confidences)
        
        # Get top predictions
        top_predictions = prediction_counts.most_common(10)
        
        # Categorize predictions
        people_related = []
        objects = []
        activities = []
        animals = []
        
        # Simple categorization based on common keywords
        for label, count in top_predictions:
            label_lower = label.lower()
            if any(word in label_lower for word in ['person', 'man', 'woman', 'people', 'face', 'hand', 'body']):
                people_related.append((label, count))
            elif any(word in label_lower for word in ['walking', 'running', 'sitting', 'standing', 'dancing', 'jumping']):
                activities.append((label, count))
            elif any(word in label_lower for word in ['dog', 'cat', 'bird', 'animal', 'pet']):
                animals.append((label, count))
            else:
                objects.append((label, count))
        
        summary = {
            'video_info': video_info,
            'analysis_stats': {
                'total_predictions': len(predictions),
                'unique_objects_detected': len(prediction_counts),
                'average_confidence': avg_confidence,
                'top_predictions': top_predictions
            },
            'categories': {
                'people_related': people_related,
                'activities': activities,
                'objects': objects,
                'animals': animals
            }
        }
        
        return summary
    
    def print_summary(self, summary):
        """
        Print a formatted summary to the console.
        
        Args:
            summary (dict): Summary data
        """
        if not summary:
            return
        
        print("\n" + "="*60)
        print("VIDEO CONTENT SUMMARY")
        print("="*60)
        
        # Video information
        info = summary['video_info']
        print(f"\n📹 VIDEO DETAILS:")
        print(f"   Duration: {info['duration']:.2f} seconds")
        print(f"   Resolution: {info['resolution']}")
        print(f"   Frame Rate: {info['fps']} FPS")
        print(f"   Frames Analyzed: {info['analyzed_frames']} (every {info['sample_rate']} frames)")
        
        # Analysis stats
        stats = summary['analysis_stats']
        print(f"\n📊 ANALYSIS STATISTICS:")
        print(f"   Total Detections: {stats['total_predictions']}")
        print(f"   Unique Objects/Actions: {stats['unique_objects_detected']}")
        print(f"   Average Confidence: {stats['average_confidence']:.1%}")
        
        # Top predictions
        print(f"\n🏆 TOP 5 DETECTED ITEMS:")
        for i, (label, count) in enumerate(stats['top_predictions'][:5], 1):
            percentage = (count / stats['total_predictions']) * 100
            print(f"   {i}. {label}: {count} times ({percentage:.1f}%)")
        
        # Categories
        categories = summary['categories']
        
        if categories['people_related']:
            print(f"\n👥 PEOPLE & BODY PARTS:")
            for label, count in categories['people_related'][:3]:
                print(f"   • {label} ({count} detections)")
        
        if categories['activities']:
            print(f"\n🏃 ACTIVITIES & ACTIONS:")
            for label, count in categories['activities'][:3]:
                print(f"   • {label} ({count} detections)")
        
        if categories['objects']:
            print(f"\n📦 OBJECTS & ITEMS:")
            for label, count in categories['objects'][:5]:
                print(f"   • {label} ({count} detections)")
        
        if categories['animals']:
            print(f"\n🐾 ANIMALS:")
            for label, count in categories['animals'][:3]:
                print(f"   • {label} ({count} detections)")
        
        # Generate natural language summary
        print(f"\n📝 SUMMARY:")
        self.generate_natural_summary(summary)
    
    def generate_natural_summary(self, summary):
        """
        Generate a natural language summary.
        
        Args:
            summary (dict): Summary data
        """
        top_items = summary['analysis_stats']['top_predictions'][:3]
        duration = summary['video_info']['duration']
        
        print(f"   This {duration:.1f}-second video primarily features:")
        
        summary_parts = []
        for label, count in top_items:
            percentage = (count / summary['analysis_stats']['total_predictions']) * 100
            if percentage > 10:  # Only mention items that appear in >10% of frames
                summary_parts.append(f"{label.lower()}")
        
        if summary_parts:
            if len(summary_parts) == 1:
                print(f"   {summary_parts[0]}.")
            elif len(summary_parts) == 2:
                print(f"   {summary_parts[0]} and {summary_parts[1]}.")
            else:
                print(f"   {', '.join(summary_parts[:-1])}, and {summary_parts[-1]}.")
        
        # Add activity context if available
        activities = summary['categories']['activities']
        if activities:
            main_activity = activities[0][0].lower()
            print(f"   The main activity appears to be: {main_activity}.")


def main():
    """
    Main function to run the video summarizer.
    """
    parser = argparse.ArgumentParser(description='Generate Video Content Summary')
    parser.add_argument(
        'video_path', 
        help='Path to the video file to analyze'
    )
    parser.add_argument(
        '--sample-rate', 
        type=int,
        default=30,
        help='Analyze every Nth frame (default: 30)'
    )
    parser.add_argument(
        '--model', 
        default='MobileNetV2',
        choices=['MobileNetV2'],
        help='Pre-trained model to use (default: MobileNetV2)'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize summarizer
        summarizer = VideoSummarizer(model_name=args.model)
        
        # Analyze video
        summary = summarizer.analyze_video(args.video_path, args.sample_rate)
        
        # Print summary
        summarizer.print_summary(summary)
        
    except KeyboardInterrupt:
        print("\nAnalysis interrupted by user")
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()