import os
import torch
from flask import Flask, request, render_template, send_from_directory
from moviepy.editor import VideoFileClip, concatenate_videoclips
import cv2
from model import get_caption_model, generate_caption
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from PIL import Image
import nltk
import tensorflow as tf
import requests
import uuid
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

    # Log the generated captions
    print(f"Predicted captions: {captions}")

    # Remove the temporary image file (optional)
    os.remove('tmp.jpg')

    # Return the generated captions for further use
    return captions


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
        id = str(uuid.uuid4())
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], id)
        file.save(filepath)

        # Generate custom genre-based trailers
        genre_clips = classify_video_by_genres(filepath)

        # Save trailers for each genre
        for genre, clips in genre_clips.items():
            generate_trailer(id, filepath, clips, genre)

        return "Genre-based trailers generated successfully."

    return 'Invalid file type'

def generate_trailer(id, filepath, clips, demographic):

    # Concatenate the selected clips to create the trailer
    if clips and len(clips) > 0:
        video_clips = []
        for clip in clips:
            start, end = clip
            video = VideoFileClip(filepath).subclip(start, end)
            video_clips.append(video)
        final_trailer = concatenate_videoclips(video_clips)
        # Save the generated trailer
        output_file = os.path.join(app.config['OUTPUT_FOLDER'], f'{id}_trailer_{demographic}.mp4')
        final_trailer.write_videofile(output_file, codec="libx264")


# Function to classify video scenes into genres
def classify_video_by_genres(filepath, frame_skip_rate=10000,threshold=5):
    video_capture = cv2.VideoCapture(filepath)
    
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    total_frame_count = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

    action_clips = []
    romance_clips = []
    drama_clips = []
    other_clips = []
    
    video = VideoFileClip(filepath)
    frame_count = 0
    current_genre = None
    current_clip_start = None
    
    last_clip_end = {
        'Action': -threshold,
        'Love': -threshold,
        'Drama': -threshold,
        'Other': -threshold
    }
    
    while video_capture.isOpened():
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
        frame_count += 1
    video_capture.release()

    return {
        'action': action_clips,
        'romance': romance_clips,
        'drama': drama_clips,
        'other': other_clips
    }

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