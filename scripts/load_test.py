import requests
import json
import os
import sys

def run_test(image_path, classes):
    url = "http://localhost:8000/detect"
    
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return

    with open(image_path, "rb") as f:
        files = {"image": f}
        data = {"classes": classes}
        
        print(f"Sending request to {url} with classes: {classes}...")
        response = requests.post(url, files=files, data=data)
        
    if response.status_code == 200:
        res_json = response.json()
        print(json.dumps(res_json, indent=2))
        print(f"\nTotal Server Latency: {res_json['latency']['total']:.2f}ms")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    test_img = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    test_classes = sys.argv[2] if len(sys.argv) > 2 else "person,dog,car"
    run_test(test_img, test_classes)
