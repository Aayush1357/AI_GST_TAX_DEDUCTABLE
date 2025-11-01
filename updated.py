import streamlit as st
from PIL import Image
import pytesseract
import joblib
import numpy as np
import os
import pandas as pd
import sqlite3  # [ NEW ] For the database
import datetime # [ NEW ] For timestamps
import uuid     # [ NEW ] For unique filenames

# --- [ NEW ] Database & File Setup ---
DB_FILE = "history.db"
UPLOAD_DIR = "all_uploads"
# Create the upload directory if it doesn't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- [ NEW ] Database Helper Functions ---
def init_db():
    """Initializes the database and creates the table if it doesn't exist."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS upload_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        upload_date TEXT NOT NULL,
        upload_timestamp REAL NOT NULL,
        original_filename TEXT NOT NULL,
        saved_filepath TEXT NOT NULL,
        classification TEXT NOT NULL
    )
    """)
    conn.commit()
    conn.close()

def save_upload_to_db(original_filename, saved_filepath, classification):
    """Saves a record of an upload to the database."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    upload_date = datetime.date.today().isoformat() # 'YYYY-MM-DD'
    upload_timestamp = datetime.datetime.now().timestamp()
    
    cursor.execute("""
    INSERT INTO upload_history 
        (upload_date, upload_timestamp, original_filename, saved_filepath, classification)
    VALUES (?, ?, ?, ?, ?)
    """, (upload_date, upload_timestamp, original_filename, saved_filepath, classification))
    
    conn.commit()
    conn.close()

def load_history_from_db():
    """Loads all history from the database into a pandas DataFrame."""
    if not os.path.exists(DB_FILE):
        return pd.DataFrame(columns=[
            'upload_date', 'original_filename', 'classification', 'saved_filepath'
        ])
        
    conn = sqlite3.connect(DB_FILE)
    try:
        df = pd.read_sql_query(
            "SELECT upload_date, original_filename, classification, saved_filepath FROM upload_history ORDER BY upload_timestamp DESC",
            conn
        )
        return df
    except Exception as e:
        st.error(f"Error loading history: {e}")
        return pd.DataFrame(columns=[
            'upload_date', 'original_filename', 'classification', 'saved_filepath'
        ])
    finally:
        conn.close()


# --- [ MODIFIED ] Helper functions ---
def extract_text_from_image(image_path):
    """Takes a path to an image and returns all text from it."""
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text
    except Exception as e:
        st.error(f"Error processing {image_path}: {e}")
        return ""

# --- [ MODIFIED FUNCTION ] ---
def classify_bill(image_path, confidence_threshold=0.68):
    """
    Classifies a single bill image (from a file path) as 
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
        
    # 2. Extract text from the new image path
    new_text = extract_text_from_image(image_path)
    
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
        
        # --- [ THE FIX #1 ] ---
        # Ensure the output is *always* a consistent string
        if predicted_class == 1 or str(predicted_class).lower() == "deductible":
            return "Deductible"
        elif predicted_class == 0 or str(predicted_class).lower() == "non-deductible":
            return "Non-Deductible"
        else:
            # Fallback for any other case (including errors or unexpected classes)
            return "UNSURE"

    except Exception as e:
        return f"ERROR: Failed to get prediction. {e}"


# --- [ NEW ] Run Database Initialization ---
init_db()

# --- [ MODIFIED ] Create the Streamlit Web App Interface with Tabs ---
st.set_page_config(page_title="Bill Classifier Dashboard", layout="wide")
st.title("🧾 Bill Deductibility Dashboard")

tab1, tab2 = st.tabs(["Upload & Classify", "📂 History & Filters"])

# --- [ NEW ] Tab 1: Uploader ---
with tab1:
    st.header("Upload New Bills")
    st.write("Upload multiple bill images to classify them all at once.")

    # Create a file uploader widget that accepts multiple files
    uploaded_files = st.file_uploader(
        "Choose bill images...", 
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if uploaded_files:
        # Show a button to start processing
        if st.button(f"Process {len(uploaded_files)} Bills"):
            
            results = []
            
            st.write("---")
            st.subheader("Processing Bills...")
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            with st.spinner('Analyzing images... This may take a while.'):
                for i, uploaded_file in enumerate(uploaded_files):
                    
                    status_text.text(f"Processing file {i+1}/{len(uploaded_files)}: {uploaded_file.name}")
                    
                    # --- [ NEW ] Save the uploaded file persistently ---
                    file_extension = os.path.splitext(uploaded_file.name)[-1]
                    unique_filename = f"{uuid.uuid4()}{file_extension}"
                    saved_filepath = os.path.join(UPLOAD_DIR, unique_filename)
                    
                    with open(saved_filepath, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    # --- Get prediction from the saved file path ---
                    prediction = classify_bill(saved_filepath)
                    
                    # --- [ NEW ] Save the result to the database ---
                    save_upload_to_db(uploaded_file.name, saved_filepath, prediction)
                    
                    results.append({
                        'File Name': uploaded_file.name,
                        'Classification': prediction,
                        'Image': uploaded_file  # Store in-memory image for session display
                    })
                    
                    progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.success("Processing Complete! Results saved to history.")
            progress_bar.empty()

            # --- Display the Dashboard (for current session) ---
            st.subheader("📈 Current Session Dashboard")

            total_bills = len(results)
            
            # --- [ THE FIX #2 ] ---
            # Use precise '==' matching for accurate counts
            deductible_count = sum(1 for r in results if r['Classification'] == "Deductible")
            non_deductible_count = sum(1 for r in results if r['Classification'] == "Non-Deductible")
            # All other cases ('UNSURE', 'ERROR') are grouped here
            unsure_count = total_bills - deductible_count - non_deductible_count

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Bills", total_bills)
            col2.metric("✅ Deductible", deductible_count)
            col3.metric("❌ Non-Deductible", non_deductible_count)
            col4.metric("❓ Unsure/Error", unsure_count)
            
            st.write("---")

            st.subheader("📄 Detailed Results (Current Session)")
            # This part was already correct and will now show consistent data
            df_data = [{'File Name': r['File Name'], 'Classification': r['Classification']} for r in results]
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)

            st.subheader("🔬 Review Individual Bills (Current Session)")
            # This part was also correct and will now show consistent data
            for res in results:
                with st.expander(f"{res['File Name']}  |  **Result:** {res['Classification']}"):
                    
                    # Use precise '==' matching for colors
                    if res['Classification'] == "Deductible":
                        st.success(f"Classification: {res['Classification']}")
                    elif res['Classification'] == "Non-Deductible":
                        st.error(f"Classification: {res['Classification']}")
                    else: # This will catch "UNSURE" and "ERROR"
                        st.warning(f"Classification: {res['Classification']}")
                    
                    st.image(res['Image'], caption=res['File Name'])

# --- [ NEW ] Tab 2: History & Filters ---
with tab2:
    st.header("Classification History")
    
    history_df = load_history_from_db()
    
    if history_df.empty:
        st.info("No bills have been processed yet. Upload bills in the 'Upload & Classify' tab.")
    else:
        st.subheader("Filters")
        col1, col2 = st.columns(2)
        
        with col1:
            unique_dates = ["All"] + sorted(history_df['upload_date'].unique(), reverse=True)
            selected_date = st.selectbox("Filter by Date:", unique_dates)
        
        with col2:
            unique_classifications = ["All"] + sorted(history_df['classification'].unique())
            selected_class = st.selectbox("Filter by Classification:", unique_classifications)
            
        filtered_df = history_df.copy()
        
        if selected_date != "All":
            filtered_df = filtered_df[filtered_df['upload_date'] == selected_date]
        
        if selected_class != "All":
            filtered_df = filtered_df[filtered_df['classification'] == selected_class]
            
        st.write("---")
        
        st.subheader(f"Showing {len(filtered_df)} Results")
        
        st.dataframe(
            filtered_df[['upload_date', 'original_filename', 'classification']],
            use_container_width=True
        )
        
        st.subheader("Image Details")
        if filtered_df.empty:
            st.write("No items match your filter.")
        else:
            for index, row in filtered_df.iterrows():
                with st.expander(f"**{row['original_filename']}** (Uploaded: {row['upload_date']})"):
                    col_img, col_info = st.columns(2)
                    
                    with col_img:
                        if os.path.exists(row['saved_filepath']):
                            st.image(row['saved_filepath'], caption=row['original_filename'])
                        else:
                            st.error("Image file not found. It may have been moved or deleted.")
                    
                    with col_info:
                        st.write(f"**Original Filename:** {row['original_filename']}")
                        st.write(f"**Upload Date:** {row['upload_date']}")
                        
                        # Use precise '==' matching for colors
                        if row['classification'] == "Deductible":
                            st.success(f"**Saved Report:** {row['classification']}")
                        elif row['classification'] == "Non-Deductible":
                            st.error(f"**Saved Report:** {row['classification']}")
                        else:
                            st.warning(f"**Saved Report:** {row['classification']}")