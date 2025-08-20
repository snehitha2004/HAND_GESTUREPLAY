import cv2
import mediapipe as mp

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

detected = False

while True:
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks and not detected:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            label = handedness.classification[0].label
            landmarks = hand_landmarks.landmark
            finger_tip_ids = [4, 8, 12, 16, 20]

            fingers = []
            for idx in finger_tip_ids:
                if idx == 4:  # Thumb
                    if landmarks[idx].x < landmarks[idx - 1].x:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                else:
                    if landmarks[idx].y < landmarks[idx - 2].y:
                        fingers.append(1)
                    else:
                        fingers.append(0)

            print(f"Detected: {label} Hand")
            print(f"Fingers: {fingers}")

            # Determine gesture
            if fingers == [0, 0, 0, 0, 0]:
                print("Gesture: ROCK ✊")
            elif fingers == [1, 1, 1, 1, 1]:
                print("Gesture: PAPER ✋")
            elif fingers == [0, 1, 1, 0, 0]:
                print("Gesture: SCISSORS ✌️")
            else:
                print("Gesture: Unknown")

            detected = True
            break

    cv2.imshow("Hand Gesture - One Time Detection", frame)

    # Exit after detection or if user presses ESC
    if cv2.waitKey(1) & 0xFF == 27 or detected:
        break

cap.release()
cv2.destroyAllWindows()
