import cv2
import time
import os
import HandTrackingModule as htm

wcam, hcam = 640, 480
cap = cv2.VideoCapture(0)
cap.set(3, wcam)
cap.set(4, hcam)

pTime = 0
fingerPath = 'Fingers'
fingerImages = []
for img in sorted(os.listdir(fingerPath)):
    fingerImages.append(cv2.imread(f'{fingerPath}/{img}'))


gesturePath = 'Gestures'
gestureImages = {}
for img in os.listdir(gesturePath):
    name = img.split('.')[0]
    gestureImages[name] = cv2.imread(f'{gesturePath}/{img}')


detector = htm.handDectector(detectionCon=0.75)
tipIds = [4, 8, 12, 16, 20]


def resize_overlay(overlay, max_width=180):
    h, w, _ = overlay.shape
    scale = max_width / w
    return cv2.resize(overlay, (int(w * scale), int(h * scale)))

def get_fingers(lmList):
    fingers = []

    
    fingers.append(1 if lmList[4][1] > lmList[3][1] else 0)

    for i in range(1, 5):
        fingers.append(1 if lmList[tipIds[i]][2] < lmList[tipIds[i]-2][2] else 0)

    return fingers

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)

    if lmList:
        fingers = get_fingers(lmList)
        totalFingers = fingers.count(1)

       
        if totalFingers <= 5:
            overlay = resize_overlay(fingerImages[totalFingers])
            h, w, _ = overlay.shape
            img[0:h, 0:w] = overlay
            cv2.putText(img, f'Count: {totalFingers}', (10, h + 35),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        
        gesture = None

        if fingers == [0, 1, 1, 0, 0]:
            gesture = 'peace'
        elif fingers == [1, 0, 0, 0, 1]:
            gesture = 'yo'
        elif fingers == [0, 0, 0, 0, 0]:
            gesture = 'fist'
        elif fingers == [1, 0, 0, 0, 0]:
            gesture = 'thumbs_up'
        elif fingers == [1, 1, 1, 1, 1]:
            gesture = 'open_hand'

        if gesture:
            overlay = resize_overlay(gestureImages[gesture])
            h, w, _ = overlay.shape
            img[0:h, wcam - w:wcam] = overlay
            cv2.putText(img, gesture.upper(), (wcam - w, h + 35),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (450, 40),
                cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

    cv2.imshow('Image: ', img)
    cv2.waitKey(1)
