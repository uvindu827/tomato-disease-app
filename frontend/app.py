import streamlit as st
from PIL import Image
import requests
import io

# --- Configuration ---
BACKEND_URL = "http://127.0.0.1:8000/predict"

# --- UI Setup ---
st.set_page_config(
    page_title="Tomato Leaf Disease Detector",
    page_icon="🍅",
    layout="centered"
)

st.title("🍅 Tomato Leaf Disease Detector")
st.write(
    "Upload a picture of a tomato leaf, and the model will predict the disease. "
    "This app uses a Capsule Network trained on a dataset of 11 common tomato diseases."
)

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")

    # When the user clicks the button, send the image to the backend
    if st.button('Classify Disease'):
        with st.spinner('Analyzing the leaf...'):
            # Convert the image to bytes
            img_byte_arr = io.BytesIO()
            
            # --- THE FIX: Always save in a consistent, high-quality format (PNG) ---
            image.save(img_byte_arr, format='PNG')
            
            img_byte_arr = img_byte_arr.getvalue()

            # Create a dictionary for the files payload
            files = {'file': (uploaded_file.name, img_byte_arr, uploaded_file.type)}

            try:
                # Send the request to the backend
                response = requests.post(BACKEND_URL, files=files)
                response.raise_for_status()  # Raise an exception for bad status codes

                # Parse the JSON response
                result = response.json()

                disease = result.get("predicted_disease", "N/A").replace("_", " ")
                confidence = result.get("confidence", 0)

                st.success(f"**Prediction:** {disease}")
                st.info(f"**Confidence:** {confidence:.2%}")

            except requests.exceptions.RequestException as e:
                st.error(f"Error communicating with the prediction service: {e}")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

st.markdown(
    """
    ---
    *Built with Streamlit and FastAPI. The model is a Capsule Network.*
    """
)

