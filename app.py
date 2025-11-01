import streamlit as st
from PIL import Image
import pytesseract
import joblib
import numpy as np
import os
import pandas as pd # Added for the dashboard dataframe

# --- Define the helper functions ---
# (These are the same as before)

def extract_text_from_image(image_file):
    """Takes an image file buffer (from Streamlit) and returns all text from it."""
    try:
        # Open the image directly from the in-memory file buffer
        img = Image.open(image_file)
        text = pytesseract.image_to_string(img)
        return text
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return ""

def classify_bill(image_file, confidence_threshold=0.75):
    """
    Classifies a single bill image (from a file buffer) as 
    Deductible, Non-Deductible, or UNSURE.
    """
    
    # 1. Load the trained model
    model_path = 'gst_deductibility_model.pkl'
    if not os.path.exists(model_path):
        return "ERROR: 'gst_deductibility_model.pkl' not found."
        
    try:
        model = joblib.load(model_path)
    except Exception as e:
        return f"ERROR: Could not load model. {e}"
        
    # 2. Extract text from the new image
    new_text = extract_text_from_image(image_file)
    
    if not new_text.strip():
        return "UNSURE (Could not read image or no text found)"

    # 3. Get the model's probabilities
    try:
        probabilities = model.predict_proba([new_text])[0]
        
        # 4. Get the highest probability and the predicted class
        highest_prob = np.max(probabilities)
        predicted_class = model.predict([new_text])[0]
        
        # 5. Check against our confidence threshold
        if highest_prob < confidence_threshold:
            return "UNSURE"
        else:
            return predicted_class
    except Exception as e:
        return f"ERROR: Failed to get prediction. {e}"


# --- Create the Streamlit Web App Interface ---

st.set_page_config(page_title="Bill Classifier Dashboard", layout="wide")
st.title("🧾 Bill Deductibility Dashboard")
st.write("Upload multiple bill images to classify them all at once.")

# Create a file uploader widget that accepts multiple files
uploaded_files = st.file_uploader(
    "Choose bill images...", 
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True  # <-- This is the key change
)

if uploaded_files:
    # Show a button to start processing
    if st.button(f"Process {len(uploaded_files)} Bills"):
        
        # Lists to store results
        results = []
        
        # Show a progress bar and spinner
        st.write("---")
        st.subheader("Processing Bills...")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        with st.spinner('Analyzing images... This may take a while.'):
            for i, uploaded_file in enumerate(uploaded_files):
                
                # Update status
                status_text.text(f"Processing file {i+1}/{len(uploaded_files)}: {uploaded_file.name}")
                
                # Get prediction
                prediction = classify_bill(uploaded_file)
                results.append({
                    'File Name': uploaded_file.name,
                    'Classification': prediction,
                    'Image': uploaded_file  # Store the image object itself
                })
                
                # Update progress bar
                progress_bar.progress((i + 1) / len(uploaded_files))
        
        status_text.success("Processing Complete!")
        progress_bar.empty()

        # --- Display the Dashboard ---
        st.subheader("📈 Classification Dashboard")

        # 1. Calculate Summary Metrics
        total_bills = len(results)
        deductible_count = sum(1 for r in results if "Deductible" in r['Classification'])
        non_deductible_count = sum(1 for r in results if "Non-Deductible" in r['Classification'])
        unsure_count = total_bills - deductible_count - non_deductible_count

        # 2. Display Metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Bills", total_bills)
        col2.metric("✅ Deductible", deductible_count)
        col3.metric("❌ Non-Deductible", non_deductible_count)
        col4.metric("❓ Unsure/Error", unsure_count)
        
        st.write("---")

        # 3. Display Detailed Results Table
        st.subheader("📄 Detailed Results")
        # Create a DataFrame for display (without the image object)
        df_data = [{'File Name': r['File Name'], 'Classification': r['Classification']} for r in results]
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)

        # 4. Display Individual Image Details (in expanders)
        st.subheader("🔬 Review Individual Bills")
        for res in results:
            with st.expander(f"{res['File Name']}  |  **Result:** {res['Classification']}"):
                
                # Set color based on result
                if "Deductible" in res['Classification']:
                    st.success(f"Classification: {res['Classification']}")
                elif "Non-Deductible" in res['Classification']:
                    st.error(f"Classification: {res['Classification']}")
                else:
                    st.warning(f"Classification: {res['Classification']}")
                
                # Show the image
                st.image(res['Image'], caption=res['File Name'])