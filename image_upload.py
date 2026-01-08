import requests
import json

# Load JSON image file
with open("sampleB.json", "r") as file:
    image_data = json.load(file)

# ESP8266 server URL (Change IP to match your ESP8266)
esp_url = "http://192.168.137.195/upload_image"

# Send data to ESP8266
response = requests.post(esp_url, json=image_data)

# Print response from ESP8266
print("ESP8266 Response:", response.text)
