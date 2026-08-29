import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2
)
detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    if not success:
        print("Could not read camera")
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mpImage = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=imgRGB
    )

    results = detector.detect(mpImage)
    for hand in results.hand_landmarks:
        h, w, c = img.shape

        for id, lm in enumerate(hand):
            cx = int(lm.x * w)
            cy = int(lm.y * h)

            cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        for connection in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
            start = hand[connection.start]
            end = hand[connection.end]

            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))

            cv2.line(img, start_point, end_point, (0, 255, 0), 2)
    cv2.imshow("Camera", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()