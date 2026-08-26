import os
import torch
from flask import Flask, request, render_template, send_from_directory
from moviepy import VideoFileClip, concatenate_videoclips


import cv2
from model import get_caption_model, generate_caption
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from PIL import Image
import nltk
import tensorflow as tf
import requests
import uuid
import json
import random
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')


def get_model():
    return get_caption_model()

caption_model = get_model()

def remove_stopwords(text):
    stop_words = set(stopwords.words('english'))
    word_tokens = word_tokenize(text)
    filtered_text = [word for word in word_tokens if word.lower() not in stop_words]
    return ' '.join(filtered_text)

def predict(frame):
    print(f"Predicting caption for a video frame...")

    # Convert the OpenCV frame (NumPy array) to a PIL Image
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Save the frame temporarily as a JPEG (this step might be optional, but keeping it here for compatibility)
    img.save('tmp.jpg')

    captions = []

    # Use the caption model to predict the caption
    pred_caption = generate_caption('tmp.jpg', caption_model)
    captions.append(remove_stopwords(pred_caption))

    # Generate a couple of more captions with noise
    for _ in range(2):
        pred_caption = generate_caption('tmp.jpg', caption_model, add_noise=True)
        if pred_caption not in captions:
            captions.append(remove_stopwords(pred_caption))


    # Remove the temporary image file (optional)
    os.remove('tmp.jpg')

    # Return the generated captions for further use
    return captions


# Initialize Flask App
app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'output_trailers'
JSON_UPLOAD_FOLDER = 'output_json'
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['JSON_UPLOAD_FOLDER'] = JSON_UPLOAD_FOLDER

# Ensure upload and output directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(JSON_UPLOAD_FOLDER, exist_ok=True)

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
        id = str(uuid.uuid4())
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{id}.mp4')
        json_filepath = os.path.join(app.config['JSON_UPLOAD_FOLDER'], f'{id}.json')
        file.save(filepath)

        # Generate custom genre-based trailers
        genre_clips = classify_video_by_genres(filepath,json_filepath)

        # Save trailers for each genre
        for genre, clips in genre_clips.items():
            generate_trailer(id, filepath, clips, genre, 3*60)

        return "Genre-based trailers generated successfully."

    return 'Invalid file type'

def generate_trailer(id, filepath, clips, demographic, target_duration):
    # Filter out clips with a duration of 0
    valid_clips = [(start, end) for start, end in clips if end > start]
    
    if not valid_clips:
        print("No valid clips found.")
        return

    # Randomly select a sequence of consecutive clips that sum up to at least the target duration
    selected_clips = select_clips_to_match_duration(valid_clips, target_duration)
    
    # If no selection matches the duration, merge all the clips as a fallback
    if not selected_clips:
        print(f"Could not find enough clips to match the target duration ({target_duration}s). Merging all clips.")
        selected_clips = valid_clips

    # Concatenate the selected clips to create the trailer
    if selected_clips and len(selected_clips) > 0:
        video_clips = []
        for clip in selected_clips:
            start, end = clip
            video = VideoFileClip(filepath).subclip(start, end)
            video_clips.append(video)
        final_trailer = concatenate_videoclips(video_clips)
        
        # Save the generated trailer
        output_file = os.path.join(app.config['OUTPUT_FOLDER'], f'{id}_trailer_{demographic}.mp4')
        final_trailer.write_videofile(output_file, codec="libx264")
        print(f"Generated trailer saved to: {output_file}")
    else:
        print("No clips were selected.")

# Helper function to select consecutive clips that match or exceed the target duration
def select_clips_to_match_duration(clips, target_duration):
    # Calculate the duration of each clip
    clip_durations = [(start, end, end - start) for start, end in clips]

    # Shuffle the clips to introduce randomness in selection
    random.shuffle(clip_durations)

    total_clips = len(clip_durations)
    for i in range(total_clips):
        sum_duration = 0
        selected_clips = []

        # Iterate over the clips starting from index `i` to maintain sequence
        for j in range(i, total_clips):
            start, end, duration = clip_durations[j]
            sum_duration += duration
            selected_clips.append((start, end))

            # If the sum of selected clips' duration meets or exceeds the target, return them
            if sum_duration >= target_duration:
                return selected_clips
    
    # If no sequence matches the duration, return an empty list
    return []


# Function to classify video scenes into genres
def classify_video_by_genres(filepath, json_filepath, frame_skip_rate=100,threshold=5):
    video_capture = cv2.VideoCapture(filepath)
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    total_frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

    action_clips = []
    romance_clips = []
    drama_clips = []
    other_clips = []
    
    frame_count = 0
    current_genre = None
    current_clip_start = None
    
    last_clip_end = {
        'Action': -threshold,
        'Love': -threshold,
        'Drama': -threshold,
        'Other': -threshold
    }
    frame_count = 0
    
    while frame_count < total_frame_count:
        video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
        ret, frame = video_capture.read()
        if not ret:
            break

        if frame_count % frame_skip_rate == 0:
            results = model(frame)
            detected_objects = results.xyxy[0]
            detected_captions = predict(frame)
            object_list = []
            for obj in detected_objects:
                object_list.append(model.names[int(obj[5])])
            print("Detected captions: ", detected_captions)
            print("Detected objects: ", object_list)

            # Call the API to determine the genre
            current_genre = detect_image_genre(detected_objects, detected_captions)
            print("Detected genre: ", current_genre)

            current_clip_start = frame_count / fps
            current_clip_end = current_clip_start + threshold  # Add the threshold to avoid duplicates

            # Check if the current clip is not a duplicate within the threshold for that genre
            if current_clip_start - last_clip_end.get(current_genre, -threshold) >= threshold:
                # Collect clips for each genre
                if current_genre == 'Action':
                    action_clips.append((current_clip_start, current_clip_end))
                elif current_genre == 'Love':
                    romance_clips.append((current_clip_start, current_clip_end))
                elif current_genre == 'Drama':
                    drama_clips.append((current_clip_start, current_clip_end))
                else:
                    other_clips.append((current_clip_start, current_clip_end))

                # Update the last_clip_end for the current genre
                last_clip_end[current_genre] = current_clip_end
                print(f"Added {current_genre} clip from {current_clip_start} to {current_clip_end}")
        print(f"Processing: {frame_count / total_frame_count * 100:.2f}%")
        frame_count += frame_skip_rate
    video_capture.release()
    data = {
        'action': action_clips,
        'romance': romance_clips,
        'drama': drama_clips,
        'other': other_clips
    }
    # Write the data to the JSON file
    with open(json_filepath, 'w') as json_file:
        json.dump(data, json_file, indent=4)
    
    print(f"Clips saved as JSON: {json_filepath}")

    return data

def detect_image_genre(detected_objects, detected_captions):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "llama3.1",
        "prompt": f"I have a few captions and objects. you have to help me identify in which category the image falls. provide the genre only as response(Action/Love/Drama/Other). Detected captions:  {detected_captions} Detected objects:  {detected_objects}. provide the genre only and not any other text. eg: Action. If you are not sure, you can say Other.",
        "stream": False
    }

    # Send the POST request
    response = requests.post(url, json=payload)
    response = response.json()
    return response.get('response')

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=False)