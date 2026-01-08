import requests
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Step 1: Load the trained model
try:
    model = load_model("keras_model.h5")
    print("Model loaded successfully!")
    print(f"Model input shape: {model.input_shape}")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Step 2: Fetch image data from ESP8266
def fetch_image_data():
    url = "http://192.168.137.195/get_image"
    try:
        response = requests.get(url)
        response.raise_for_status()
        return response.json()  # Assuming the response is a JSON array
    except Exception as e:
        print(f"Failed to fetch image data: {e}")
        exit()

# Step 3: Preprocess the image data
def preprocess_image(image_data):
    try:
        # Convert JSON array to numpy array
        image_array = np.array(image_data, dtype=np.uint8)
        print(f"Original image array shape: {image_array.shape}")
        
        # Reshape to (32, 32, 3)
        image_array = image_array.reshape((32, 32, 3))
        
        # Convert to PIL Image
        image = Image.fromarray(image_array)
        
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
        # Fetch image data
        image_data = fetch_image_data()
        
        # Preprocess the image
        image_array = preprocess_image(image_data)
        
        # Make prediction
        predictions = predict_image(image_array)
        
        # Interpret and print the result
        result = interpret_prediction(predictions)
        print(f"Prediction: {result}")
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()