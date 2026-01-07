"""
Simple test script to check IP Webcam connection
"""
import cv2

# Test different URL formats for IP Webcam
urls = [
    "http://192.168.12.205:8080/video",
    "http://192.168.12.205:8080/videofeed",
    "http://192.168.12.205:8080/shot.jpg",
]

print("Testing IP Webcam connection...")
print("=" * 60)

for url in urls:
    print(f"\nTrying: {url}")
    cap = cv2.VideoCapture(url)
    
    if cap.isOpened():
        print("✓ Connection successful!")
        ret, frame = cap.read()
        if ret:
            print(f"✓ Frame received! Size: {frame.shape}")
            print(f"\nUse this URL in your script: {url}")
            cap.release()
            break
        else:
            print("✗ Could not read frame")
            cap.release()
    else:
        print("✗ Could not connect")

print("\n" + "=" * 60)
print("\nIf all connections failed, please check:")
print("1. IP Webcam app is running on your phone")
print("2. Phone and computer are on the same WiFi network")
print("3. The IP address (192.168.12.205) is correct")
print("4. The port (8080) is correct")
print("\nYou can find the correct URL in the IP Webcam app")
print("It should show something like: http://192.168.x.x:8080")
