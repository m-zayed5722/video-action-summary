# Real-time Action Recognition from Video Files

This Python script performs real-time action recognition on video files using a pre-trained deep learning model from TensorFlow/Keras.

## Features

- **Pre-trained Model Support**: Uses MobileNetV2 (trained on ImageNet) for image classification
- **Video Processing**: Processes video files frame by frame using OpenCV
- **Real-time Display**: Shows predictions with confidence scores overlaid on video frames
- **Interactive Controls**: 
  - Press 'q' to quit
  - Press 'p' to pause/resume playback
- **Performance Metrics**: Displays frame counter and video information
- **Modular Design**: Clean, object-oriented code structure

## Requirements

- Python 3.8+
- TensorFlow 2.13+
- OpenCV 4.8+
- NumPy 1.24+

## Installation

1. **Clone or download the script files**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or install individually:
   ```bash
   pip install tensorflow opencv-python numpy matplotlib
   ```

## Usage

### Basic Usage

```bash
python action_recognition.py path/to/your/video.mp4
```

### Command Line Arguments

```bash
python action_recognition.py [VIDEO_PATH] [--model MODEL_NAME]
```

**Arguments:**
- `VIDEO_PATH` (required): Path to the video file to process
- `--model` (optional): Pre-trained model to use (default: MobileNetV2)

### Examples

```bash
# Process a video with default MobileNetV2 model
python action_recognition.py sample_video.mp4

# Specify model explicitly
python action_recognition.py sample_video.mp4 --model MobileNetV2
```

## How It Works

1. **Model Loading**: Loads a pre-trained MobileNetV2 model from TensorFlow/Keras
2. **Frame Preprocessing**: 
   - Resizes frames to 224x224 pixels
   - Converts from BGR to RGB color space
   - Normalizes pixel values to [-1, 1] range
   - Adds batch dimension
3. **Prediction**: Runs inference on each frame and decodes predictions
4. **Display**: Overlays predicted labels, confidence scores, and progress information
5. **Interactive Control**: Allows real-time pause/resume and quit functionality

## Controls

- **'q'**: Quit the application
- **'p'**: Pause/Resume video playback
- **ESC**: Alternative quit method

## Output Information

The script displays:
- **Predicted Label**: The most likely action/object class
- **Confidence Score**: Percentage confidence (0-100%)
- **Confidence Bar**: Visual representation of confidence level
- **Frame Counter**: Current frame / Total frames
- **Video Properties**: Resolution, FPS, duration (shown at startup)

## Supported Video Formats

The script supports all video formats that OpenCV can read, including:
- MP4
- AVI
- MOV
- WMV
- MKV
- And many others

## Model Information

**MobileNetV2:**
- Trained on ImageNet dataset (1000 classes)
- Input size: 224x224x3
- Optimized for mobile and embedded devices
- Good balance between accuracy and speed

## Technical Details

### Class Structure

- `ActionRecognizer`: Main class handling all functionality
  - `load_model()`: Loads the pre-trained model
  - `preprocess_frame()`: Prepares frames for inference
  - `predict_action()`: Runs model inference
  - `draw_prediction_overlay()`: Adds visual overlays
  - `process_video()`: Main video processing loop

### Performance Considerations

- Model loading happens once at startup
- Frame preprocessing is optimized for real-time performance
- Confidence visualization provides immediate feedback
- Memory usage is kept minimal by processing frames individually

## Troubleshooting

### Common Issues

1. **"Video file not found"**
   - Ensure the video path is correct
   - Check file permissions

2. **"Could not open video file"**
   - Verify the video format is supported
   - Try converting to MP4 if needed

3. **Slow performance**
   - The model download may take time on first run
   - GPU acceleration can improve performance if available

4. **Import errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Try reinstalling TensorFlow: `pip uninstall tensorflow && pip install tensorflow`

### System Requirements

- **RAM**: At least 4GB recommended (model loading requires ~100MB)
- **Storage**: ~500MB for TensorFlow and model weights
- **CPU**: Modern multi-core processor recommended for real-time processing

## Extending the Script

The modular design makes it easy to:
- Add new pre-trained models
- Modify preprocessing steps
- Change overlay styles
- Add additional metrics or features

## License

This script is provided as-is for educational and research purposes.

## Acknowledgments

- TensorFlow team for the pre-trained models
- OpenCV community for video processing capabilities
- ImageNet dataset creators for training data