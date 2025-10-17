import streamlit as st
from PIL import Image
import requests
import io
import base64

# --- Page Configuration ---
st.set_page_config(
    page_title="Visual Product Recommender",
    page_icon="🛍️",
    layout="wide"
)

# --- FastAPI Backend URL ---
# This is the address where your FastAPI backend is running.
# If you are running both frontend and backend on the same machine, this is correct.
BACKEND_URL = "http://127.0.0.1:8000/recommend/"

# --- UI Components ---
st.title("🛍️ Visual Product Recommender")
st.markdown(
    "Upload an image of a fashion product, and we'll show you similar items from our catalog!"
)

# File uploader allows user to upload an image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        image = Image.open(uploaded_file)
        # --- CHANGE ---
        # Set a fixed width for the uploaded image to make it smaller.
        # The 'use_column_width' parameter is deprecated.
        st.image(image, caption='Your Uploaded Image', width=300)

    st.divider()

    # When the user clicks the button, send the image to the backend
    if st.button('Find Similar Products', use_container_width=True):
        with st.spinner('AI is searching for recommendations...'):
            try:
                # Prepare the image file to be sent in the request
                files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                
                # Make a POST request to the FastAPI backend
                response = requests.post(BACKEND_URL, files=files, timeout=30)
                
                # Check if the request was successful
                if response.status_code == 200:
                    recommendations = response.json().get("recommendations", [])
                    
                    st.success(f"Found {len(recommendations)} similar products!")

                    # Display the recommended images in columns
                    cols = st.columns(6) # Create 6 columns for the images
                    for i, b64_image in enumerate(recommendations):
                        # Decode the Base64 string back into an image
                        rec_image = Image.open(io.BytesIO(base64.b64decode(b64_image)))
                        with cols[i]:
                            st.image(rec_image, use_column_width='always') # Use 'always' for recommendations
                else:
                    st.error(f"Error: Could not get recommendations. Server responded with status {response.status_code}")
                    st.error(f"Details: {response.text}")

            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to the backend. Please ensure the FastAPI server is running. Error: {e}")

