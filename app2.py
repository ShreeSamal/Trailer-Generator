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

# Load YOLOv5 model for object detection (to help identify action sequences)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

# Helper function to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Route to upload form
@app.route('/')
def upload_form():
    return render_template('index.html')

# Route to handle file upload and genre selection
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

        # Generate custom genre-based trailers
        genre_clips = classify_video_by_genres(filepath)

        # Save trailers for each genre
        for genre, clips in genre_clips.items():
            output_file = os.path.join(app.config['OUTPUT_FOLDER'], f'{genre}_trailer.mp4')
            if clips:
                final_trailer = concatenate_videoclips(clips)
                final_trailer.write_videofile(output_file, codec="libx264")

        return "Genre-based trailers generated successfully."

    return 'Invalid file type'

# Function to classify video scenes into genres
def classify_video_by_genres(filepath, frame_skip_rate=100):
    video_capture = cv2.VideoCapture(filepath)
    
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    total_frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

    action_clips = []
    romance_clips = []
    drama_clips = []
    
    video = VideoFileClip(filepath)
    frame_count = 0
    current_genre = None
    current_clip_start = None
    
    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            break

        if frame_count % frame_skip_rate == 0:
            # Analyze the frame using YOLOv5 for object detection (used for action detection)
            results = model(frame)
            detected_objects = results.xyxy[0]

            # Simple rule-based genre classification
            if detect_action_scene(detected_objects):  # If action is detected
                current_genre = 'action'
            elif detect_romantic_scene(frame):  # If romance is detected (custom method)
                current_genre = 'romance'
            elif detect_drama_scene(frame):  # If drama is detected (custom method)
                current_genre = 'drama'

            # Track start and end of genres
            if current_clip_start is None:
                current_clip_start = frame_count / fps
            else:
                current_clip_end = frame_count / fps

                # Collect clips for each genre
                if current_genre == 'action':
                    action_clips.append(video.subclip(current_clip_start, current_clip_end))
                elif current_genre == 'romance':
                    romance_clips.append(video.subclip(current_clip_start, current_clip_end))
                elif current_genre == 'drama':
                    drama_clips.append(video.subclip(current_clip_start, current_clip_end))

                current_clip_start = None

        frame_count += 1

    video_capture.release()

    return {
        'action': action_clips,
        'romance': romance_clips,
        'drama': drama_clips
    }

# Custom method to detect action scenes (based on objects and motion)
def detect_action_scene(detected_objects):
    # Detect cars, people running, explosions, etc.
    for obj in detected_objects:
        label = model.names[int(obj[5])]
        if label in ['car', 'person', 'truck']:  # Example objects indicating action
            return True
    return False

# Custom method to detect romance scenes (based on close-up, less motion)
def detect_romantic_scene(frame):
    # Example: Check for close-up shots or low motion frames (you can use image processing to detect these)
    # Placeholder logic for now
    return False

# Custom method to detect drama scenes (based on more static, dialogue-based scenes)
def detect_drama_scene(frame):
    # Placeholder for more advanced scene detection logic
    return False

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)
