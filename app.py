
import streamlit as st
import pickle
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import io
import tempfile
import os
import urllib.request
import re
import pytube
from pytube import YouTube
import requests

# Import our deepfake model builder
try:
    from deepfake_model import load_deepfake_model
except ImportError:
    st.error("deepfake_model.py not found. Please ensure the file exists in 
your directory.")

# Set page configuration
st.set_page_config(
    page_title="TextSafe & DeepFake Detector",
    page_icon="ðŸ›¡ï¸",
    layout="wide"
)

# Load the text spam model and vectorizer
@st.cache_resource
def load_spam_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

# Function to download video from URL
def download_from_url(url, output_path):
    """Download video from various platforms including YouTube, Facebook, 
Instagram, etc."""
    try:
        # Check if it's a YouTube URL
        youtube_regex = r'(?:https?:\/\/)?(?:www\.)?(?:youtube\.com|youtu\.be)\
/(?:watch\?v=)?([^\s&]+)'
        match = re.match(youtube_regex, url)
        
        if match:
            # Use pytube for YouTube videos
            yt = YouTube(url)
            stream = yt.streams.filter(progressive=True, 
file_extension='mp4').order_by('resolution').desc().first()
            stream.download(filename=output_path)
            return True, yt.title
        
        # For other URLs, attempt direct download
        else:
            urllib.request.urlretrieve(url, output_path)
            return True, "Video from URL"
    
    except Exception as e:
        return False, str(e)

# Helper function to extract frames from video
def extract_frames(video_path, num_frames=5):
    """Extract evenly spaced frames from a video file"""
    frames = []
    
    # Open the video file
    video = cv2.VideoCapture(video_path)
    
    # Get video properties
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if frame_count <= 0:
        return None
    
    # Calculate frame indices to extract
    indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
    
    for idx in indices:
        # Set the frame position
        video.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = video.read()
        
        if ret:
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize frame
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
    
    video.release()
    
    # Check if we got all frames
    if len(frames) != num_frames:
        return None
    
    return np.array(frames) / 255.0

# Helper function to preprocess image
def preprocess_image(image, target_size=(224, 224)):
    """Preprocess a single image for the model"""
    # Resize image
    img_array = np.array(image.resize(target_size))
    
    # Normalize
    img_array = img_array / 255.0
    
    # Create sequence of 5 identical frames (for LSTM)
    img_sequence = np.array([img_array] * 5)
    
    return np.expand_dims(img_sequence, axis=0)

# Main application
def main():
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a detector:", ["SMS Spam Detector", 
"DeepFake Detector"])
    
    # Load models
    spam_model, vectorizer = load_spam_model()
    
    # Load deepfake model only when on that page to save resources
    deepfake_model = None
    if page == "DeepFake Detector":
        try:
            deepfake_model = load_deepfake_model()
        except Exception as e:
            st.sidebar.error(f"Failed to load deepfake model: {e}")
    
    # SMS Spam Detection Page
    if page == "SMS Spam Detector":
        sms_spam_detector(spam_model, vectorizer)
    
    # DeepFake Detection Page
    else:
        deepfake_detector(deepfake_model)

# SMS Spam Detection function
def sms_spam_detector(model, vectorizer):
    st.title("TextSafe: SMS Spam Detector")
    st.markdown("Detect if your SMS is spam or ham (not spam) using machine 
learning!")

    # Text input
    message = st.text_area("Enter your message here:", height=150)

    # Prediction function
    def predict_spam(text):
        if not text.strip():
            return None, None, None
        
        # Transform the text using the loaded vectorizer
        text_features = vectorizer.transform([text])
        
        # Make prediction
        prediction = model.predict(text_features)[0]
        probabilities = model.predict_proba(text_features)[0]
        
        return (
            'Spam' if prediction == 1 else 'Not Spam (Ham)', 
            float(probabilities[0]), 
            float(probabilities[1])
        )

    # Predict button
    if st.button("Analyze Message"):
        if message:
            with st.spinner("Analyzing..."):
                result, ham_prob, spam_prob = predict_spam(message)
                
                # Display result with color
                if result == "Spam":
                    st.error(f"Result: {result}")
                else:
                    st.success(f"Result: {result}")
                
                # Display probabilities
                st.subheader("Probability Analysis:")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Not Spam Probability", f"{ham_prob:.2%}")
                    st.progress(ham_prob)
                with col2:
                    st.metric("Spam Probability", f"{spam_prob:.2%}")
                    st.progress(spam_prob)
                
                # Display confidence
                confidence = max(ham_prob, spam_prob)
                st.write(f"**Confidence level:** {confidence:.2%}")
                
                # Interpretation
                st.subheader("Interpretation:")
                if spam_prob > 0.8:
                    st.warning("âšï¸ This message has strong spam 
indicators.")
                elif spam_prob > 0.5:
                    st.warning("âš ï¸ This message has some spam indicators.")
                elif ham_prob > 0.8:
                    st.info("âœ… This message appears to be legitimate.")
                else:
                    st.info("ðŸ¤” This message has mixed indicators.")
        else:
            st.warning("Please enter a message to analyze.")

    # Add information about the model
    with st.expander("About SMS Spam Detection"):
        st.markdown("""
            This feature uses a Multinomial Naive Bayes classifier trained on 
SMS messages to identify spam.
            
            The model analyzes text patterns and features to determine if a 
message is likely spam or legitimate.
            
            **How it works:**
            - Enter your SMS message in the text area
            - Click "Analyze Message" to get the prediction
            - Review the probabilities and classification result
        """)

# DeepFake Detection function
def deepfake_detector(model):
    st.title("DeepFake Detector")
    st.markdown("Detect if media has been artificially manipulated.")
    
    st.info("This detector uses a specialized ResNeXt-LSTM deep learning model 
to identify manipulated media.")
    
    # Create tabs for different input methods
    tab1, tab2 = st.tabs(["Upload File", "Enter URL"])
    
    with tab1:
        # File uploader for image/video
        uploaded_file = st.file_uploader("Choose an image or video file", 
type=["jpg", "jpeg", "png", "mp4", "avi"])
        
        if uploaded_file is not None:
            process_uploaded_file(uploaded_file, model)
    
    with tab2:
        # URL input for online videos
        url = st.text_input("Enter video URL (YouTube, Facebook, Twitter, 
etc.)")
        
        if url:
            st.subheader("Analyzing video from URL")
            
            # Create a temporary directory
            temp_dir = tempfile.mkdtemp()
            temp_path = os.path.join(temp_dir, "downloaded_video.mp4")
            
            # Try to download the video
            with st.spinner("Downloading video from URL..."):
                success, message = download_from_url(url, temp_path)
                
                if success:
                    st.success(f"Successfully downloaded: {message}")
                    
                    # Display video preview
                    video_file = open(temp_path, 'rb')
                    video_bytes = video_file.read()
                    st.video(video_bytes)
                    
                    # Process the video
                    process_video_file(temp_path, model)
                    
                    # Clean up
                    video_file.close()
                    os.remove(temp_path)
                    os.rmdir(temp_dir)
                else:
                    st.error(f"Failed to download video: {message}")
                    st.warning("Please check that the URL is valid and 
accessible.")
                    
                    # Show supported platforms
                    st.info("""
                        Currently supported platforms:
                        - YouTube
                        - Direct video links (.mp4, .avi, etc.)
                        
                        Note: Some social media platforms restrict video 
downloading.
                    """)

    # Add information about deepfake detection
    with st.expander("About our ResNeXt-LSTM DeepFake Detector"):
        st.markdown("""
            **How our ResNeXt-LSTM detector works:**
            
            Our deepfake detector combines two powerful architectures:
            
            1. **ResNeXt**: A convolutional neural network that excels at 
spatial feature extraction, detecting visual inconsistencies that might 
indicate manipulation.
            
            2. **LSTM (Long Short-Term Memory)**: A recurrent neural network 
that analyzes temporal patterns across video frames, capturing the subtle 
inconsistencies in facial movements and expressions that often appear in 
deepfakes.
            
            This combination is particularly effective for video analysis, as 
it can identify both spatial anomalies in individual frames and temporal 
inconsistencies across the video sequence.
            
            **What it detects:**
            - Facial inconsistencies
            - Unnatural eye movements
            - Blending artifacts
            - Temporal inconsistencies
            - Lighting and color discrepancies
            
            **Limitations:**
            - The model works best on facial content
            - Very high-quality deepfakes may still evade detection
            - Environmental factors like lighting can affect accuracy
            
            **To use:**
            1. Upload an image/video file OR provide a URL to an online video
            2. Wait for the analysis to complete
            3. Review the probability scores and interpretation
        """)

# Helper function to process uploaded files
def process_uploaded_file(uploaded_file, model):
    # Check if model is loaded
    if model is None:
        st.error("DeepFake detection model not loaded. Please ensure the model 
file exists.")
        st.warning("Since the model is missing, we'll show a demo of how the 
detector would work.")
        
        # Display uploaded content
        file_type = uploaded_file.type
        if file_type.startswith('image'):
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Simulate analysis with random score (for demo)
            import random
            with st.spinner("Analyzing image for signs of manipulation..."):
                # Simulate processing time
                import time
                time.sleep(2)
                
                fake_score = random.uniform(0.3, 0.7)
                real_score = 1 - fake_score
                
                display_results(real_score, fake_score, "image", is_demo=True)
        
        elif file_type.startswith('video'):
            st.video(uploaded_file)
            st.info("Video analysis would analyze frames for manipulation 
signatures.")
            st.warning("This is a demonstration only. Actual video analysis 
requires the proper model.")
    
    else:
        # Actual model implementation
        file_type = uploaded_file.type
        
        if file_type.startswith('image'):
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            with st.spinner("Analyzing image with ResNeXt-LSTM model..."):
                # Preprocess image for model
                processed_img = preprocess_image(image)
                
                # Make prediction
                prediction = model.predict(processed_img)[0][0]
                fake_score = float(prediction)
                real_score = 1 - fake_score
                
                display_results(real_score, fake_score, "image")
        
        elif file_type.startswith('video'):
            st.video(uploaded_file)
            
            # Save uploaded video to a temporary file
            temp_dir = tempfile.mkdtemp()
            temp_path = os.path.join(temp_dir, "temp_video.mp4")
            
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Process the video
            process_video_file(temp_path, model)
            
            # Clean up
            os.remove(temp_path)
            os.rmdir(temp_dir)

# Helper function to process video files
def process_video_file(video_path, model):
    with st.spinner("Analyzing video with ResNeXt-LSTM model (this may take a 
while)..."):
        # Extract frames
        frames = extract_frames(video_path)
        
        if frames is not None:
            # Add batch dimension
            frames = np.expand_dims(frames, axis=0)
            
            # Make prediction
            prediction = model.predict(frames)[0][0]
            fake_score = float(prediction)
            real_score = 1 - fake_score
            
            display_results(real_score, fake_score, "video")
        else:
            st.error("Failed to extract frames from video. Please try a 
different video format.")

# Helper function to display analysis results
def display_results(real_score, fake_score, media_type, is_demo=False):
    # Display results
    if is_demo:
        st.subheader("Analysis Results (DEMO):")
    else:
        st.subheader("Analysis Results:")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Real Probability", f"{real_score:.2%}")
        st.progress(real_score)
    with col2:
        st.metric("Fake Probability", f"{fake_score:.2%}")
        st.progress(fake_score)
    
    # Interpretation
    st.subheader("Interpretation:")
    if fake_score > 0.7:
        st.error(f"âšï¸ This {media_type} shows strong indicators of being 
manipulated.")
    elif fake_score > 0.5:
        st.warning(f"âšï¸ This {media_type} shows some indicators of being 
manipulated.")
    else:
        st.success(f"âœ… This {media_type} appears to be authentic.")
    
    if is_demo:
        st.info("Note: This is a simulated result for demonstration purposes 
only.")

if __name__ == "__main__":
    main()


