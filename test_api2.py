import requests

url = 'http://127.0.0.0:5000/predict'
# To test this visually, you would pass an image file like this:
# files = {'image': open('test_image.jpg', 'rb')}
# response = requests.post(url, files=files)
# print(response.json())

# Let's hit the health check endpoint instead for a quick verify
try:
    health_url = 'http://127.0.0.1:5000/'
    resp = requests.get(health_url)
    print("Health check response:", resp.json())
except Exception as e:
    print("Could not connect to Flask server:", e)
