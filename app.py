import os
import torch
from flask import Flask, request, render_template, send_from_directory
from moviepy.editor import VideoFileClip, concatenate_videoclips
import cv2

# Initialize Flask App
app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'output_trailers'
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

# Ensure upload and output directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load YOLOv5 model for object detection
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

# Helper function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Route to upload form
@app.route('/')
def upload_form():
    return render_template('index.html')

# Route to handle file upload and demographic input
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return 'No file part'
    
    file = request.files['file']
    if file.filename == '':
        return 'No selected file'
    
    if file and allowed_file(file.filename):
        # Save uploaded video file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Get demographic data
        demographic = request.form['demographic']

        # Generate custom trailer
        trailer_path = generate_trailer(filepath, demographic)

        # Serve the generated trailer
        return send_from_directory(app.config['OUTPUT_FOLDER'], os.path.basename(trailer_path))

    return 'Invalid file type'

# Function to analyze video frames using YOLOv5 and extract dynamic highlights
def detect_objects_in_video(filepath, frame_skip_rate=10000, min_time_between_highlights=30):
    video_capture = cv2.VideoCapture(filepath)
    
    # Get the total number of frames in the video
    total_frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = 0
    highlights = []
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    last_highlight_time = -min_time_between_highlights  # Initialize the last highlight time to a negative value
    
    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            break

        # Process every N-th frame (skip frames)
        if frame_count % frame_skip_rate == 0:
            # Analyze the frame using YOLOv5
            results = model(frame)
            detected_objects = results.xyxy[0]  # Get the detected objects

            # Check if interesting objects are detected (e.g., cars, people, animals)
            for obj in detected_objects:
                label = model.names[int(obj[5])]  # Get the label of the detected object
                print(f'Frame {frame_count}: {label} detected with confidence {obj[4]}')
                if label in ['person', 'car', 'dog']:  # Customize these labels as needed
                    highlight_time = frame_count / fps  # Convert frame number to time in seconds

                    # Avoid adding overlapping or repeated highlights
                    if highlight_time - last_highlight_time >= min_time_between_highlights:
                        highlights.append(highlight_time)  # Save the highlight time
                        last_highlight_time = highlight_time  # Update the last highlight time
                    break

        # Calculate and print the processing percentage
        progress_percentage = (frame_count / total_frame_count) * 100
        print(f"Processing: {progress_percentage:.2f}%")

        frame_count += 1

    video_capture.release()
    return highlights

# Function to generate a custom trailer based on dynamic object detection
def generate_trailer(filepath, demographic):
    video = VideoFileClip(filepath)

    # Detect objects in the video and get the times of highlights
    highlight_times = detect_objects_in_video(filepath)

    # For simplicity, select small segments around the detected highlights
    clips = []
    last_end_time = 0  # Keep track of the last clip's end time to avoid overlaps
    for time in highlight_times:
        start = max(time - 2, 0)  # 2 seconds before the detected time
        end = min(time + 3, video.duration)  # 3 seconds after the detected time

        # Ensure no overlap with the previous clip
        if start > last_end_time:
            clips.append(video.subclip(start, end))
            last_end_time = end  # Update the last clip's end time

    # Concatenate the selected clips to create the trailer
    if clips:
        final_trailer = concatenate_videoclips(clips)
    else:
        final_trailer = video.subclip(0, min(10, video.duration))  # Default to first 10 seconds if no highlights

    # Save the generated trailer
    output_file = os.path.join(app.config['OUTPUT_FOLDER'], f'trailer_{demographic}.mp4')
    final_trailer.write_videofile(output_file, codec="libx264")

    return output_file

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)
