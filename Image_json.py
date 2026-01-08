from PIL import Image
import numpy as np
import json

# Load the image
image_path = "sampleB.jpg"  # Change this to your image file
image = Image.open(image_path)

# Resize to 32x32
image = image.resize((32, 32))

# Convert to RGB (if not already in RGB mode)
image = image.convert("RGB")

# Convert image to NumPy array
image_array = np.array(image)

# Print the shape to confirm
print("Image shape:", image_array.shape)  # Should be (32, 32, 3)

# Convert to list and save as JSON
image_list = image_array.tolist()
with open("sampleB.json", "w") as json_file:
    json.dump(image_list, json_file)

print("Image saved as JSON")
