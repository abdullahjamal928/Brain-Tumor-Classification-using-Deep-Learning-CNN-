import os
import tensorflow as tf
from flask import Flask, render_template, request, send_from_directory
import numpy as np
import h5py  # Required for the final model loading fix (Step 1)

# --- 1. COMPATIBILITY PATCH (Fixes InputLayer errors: batch_shape, sparse, ragged, name) ---
# This must be done before Keras is used to load the model.
from tensorflow.keras.layers import InputLayer
from tensorflow.python.keras.saving import hdf5_format  # Required for the final model loading fix (Step 2)


def __init__(self, *args, **kwargs):
    # Rename 'batch_shape' to 'batch_input_shape'
    if 'batch_shape' in kwargs:
        kwargs['batch_input_shape'] = kwargs.pop('batch_shape')

    # Remove unrecognized arguments
    if 'sparse' in kwargs:
        kwargs.pop('sparse')
    if 'ragged' in kwargs:
        kwargs.pop('ragged')

    # Remove 'name' to prevent 'IndexError' in Sequential models
    if 'name' in kwargs:
        kwargs.pop('name')

    super(InputLayer, self).__init__(*args, **kwargs)


InputLayer.__init__ = __init__

# --- END OF PATCH ---


# --- 2. MODEL AND APP INITIALIZATION ---
from tensorflow.keras.models import load_model  # Kept for custom object scope
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# We don't import Sequential, as we bypass that logic entirely

app = Flask(__name__)

# --- FINAL GUARANTEED MODEL LOADING FIX (Fixes IndexError) ---
model = None
try:
    # This method uses the stable HDF5 format reader, bypassing the broken Keras 3 deserialization logic.
    with h5py.File('models/model.h5', 'r') as f:
        # Use a custom object scope to allow the older loading format to proceed.
        with tf.compat.v1.keras.utils.custom_object_scope({}):
            model = hdf5_format.load_model_from_hdf5(f)

except Exception as e:
    # If this fails, the h5 file is likely corrupted or incompatible with even the low-level reader.
    print(f"FATAL ERROR: Could not load model using hdf5_format fix. Details: {e}")
    model = None

# Class labels
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# Define the uploads folder
UPLOAD_FOLDER = './uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


# Helper function to predict tumor type
def predict_tumor(image_path):
    if model is None:
        return "Model Failed to Load", 0.0

    IMAGE_SIZE = 128
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0  # Normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score


# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Handle file upload
        file = request.files['file']
        if file:
            # Save the file
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_location)

            # Predict the tumor
            result, confidence = predict_tumor(file_location)

            # Return result along with image path for display
            return render_template('index.html', result=result, confidence=f"{confidence * 100:.2f}%",
                                   file_path=f'/uploads/{file.filename}')

    return render_template('index.html', result=None)


# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    if model is not None:
        print("\n--- Starting Flask Server ---")
        print("Model loaded successfully!")
        app.run(debug=True)
    else:
        print("\n--- Server FAILED to start ---")
        print("Application cannot start because the Model failed to load.")