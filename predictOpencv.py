import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import cv2

# Step 1: Load the trained model
try:
    model = load_model("keras_model.h5")
    print("Model loaded successfully!")
    print(f"Model input shape: {model.input_shape}")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Step 2: Capture image from webcam
def capture_image():
    try:
        # Initialize the webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            exit()
        
        # Capture a single frame
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Could not capture image.")
            exit()
        
        # Release the webcam
        cap.release()
        
        # Convert the image from BGR to RGB (OpenCV uses BGR by default)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        return frame
    except Exception as e:
        print(f"Error capturing image: {e}")
        exit()

# Step 3: Preprocess the image data
def preprocess_image(image):
    try:
        # Convert to PIL Image
        image = Image.fromarray(image)
        
        # Resize to (224, 224)
        image = image.resize((224, 224))
        
        # Convert back to numpy array
        image_array = np.array(image, dtype=np.float32)
        
        # Normalize the image (if required by your model)
        image_array = image_array / 255.0
        
        # Add batch dimension (1, 224, 224, 3)
        image_array = np.expand_dims(image_array, axis=0)
        print(f"Processed image array shape: {image_array.shape}")
        
        return image_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        exit()

# Step 4: Make predictions
def predict_image(image_array):
    try:
        predictions = model.predict(image_array)
        return predictions
    except Exception as e:
        print(f"Error making prediction: {e}")
        exit()

# Step 5: Interpret the prediction
def interpret_prediction(predictions):
    class_names = ["AnandSant", "Yashwant"]  # Replace with your class names
    predicted_class = np.argmax(predictions, axis=1)
    return class_names[predicted_class[0]]

# Main function
def main():
    try:
        # Capture image from webcam
        image = capture_image()
        
        # Preprocess the image
        image_array = preprocess_image(image)
        
        # Make prediction
        predictions = predict_image(image_array)
        
        # Interpret and print the result
        result = interpret_prediction(predictions)
        print(f"Prediction: {result}")
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()