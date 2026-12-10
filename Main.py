import cv2
import os
import mediapipe as mp

WEBCAM = 0

cam = cv2.VideoCapture(WEBCAM)
mpHands = mp.solutions.hands
hands = mpHands.Hands(static_image_mode = 1.1,
                      max_num_hands=2,
                      min_detection_confidence=0.9,
                      min_tracking_detection=0.9)

mpDraw = mp.solutions.drawing_utils

while True:
  ret, img = cam.read()
  img = cv2.flip(img, 1)
  if not ret:
    print("Error opening the camera")
    break
  imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
  result = hands.process(imgRGB)

  if result.multi_hand_landmarks:
    for handLms in result.multi_hand_landmarks:
        mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

  if waitKey(1) & 0xFF == ord(' '):
    break

os.system("cls")
cam.release()
cv2.destroyAllWindows()
