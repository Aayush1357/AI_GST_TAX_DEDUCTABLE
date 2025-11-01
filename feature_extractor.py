import re
import pytesseract
from PIL import Image

# --- OCR Function ---
def extract_text(image_path):
    """Takes a path to an image file and returns all text from it."""
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text.lower()  # Convert to lowercase for easier matching
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return ""

# --- Feature Functions (Our "Rules") ---

def check_gstin(text):
    """Checks if a 15-digit GSTIN is present."""
    # A regex for a standard GSTIN
    pattern = r'\d{2}[a-z]{5}\d{4}[a-z]{1}[a-z\d]{1}z[a-z\d]{1}'
    if re.search(pattern, text):
        return 1
    return 0

def check_food_keywords(text):
    """Checks for common non-deductible food keywords."""
    keywords = [
        'restaurant', 'cafe', 'swiggy', 'zomato', 'pizza', 'food', 
        'beverages', 'thali', 'paneer', 'chicken', 'lunch', 'dinner', 'menu'
    ]
    for k in keywords:
        if k in text:
            return 1
    return 0

def check_blocked_keywords(text):
    """Checks for other common blocked (non-deductible) items."""
    keywords = [
        'petrol', 'fuel', 'diesel', 'gym', 'health', 'medical', 
        'pharmacy', 'groceries', 'movie', 'tickets'
    ]
    for k in keywords:
        if k in text:
            return 1
    return 0

def check_tax_words(text):
    """Checks if tax words like CGST/SGST are mentioned."""
    keywords = ['cgst', 'sgst', 'igst', 'tax invoice']
    for k in keywords:
        if k in text:
            return 1
    return 0

# --- Main function to process a single image ---
def get_features_from_text(text):
    """
    Takes raw OCR text and returns a dictionary of features.
    """
    features = {
        'has_gstin': check_gstin(text),
        'has_tax_words': check_tax_words(text),
        'has_food_keywords': check_food_keywords(text),
        'has_blocked_keywords': check_blocked_keywords(text)
    }
    return features