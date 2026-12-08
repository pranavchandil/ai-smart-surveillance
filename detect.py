import cv2
from ultralytics import YOLO

# 1. Model load karo (Check karo ki best.pt isi folder mein ho)
model = YOLO('best.pt')

# 2. Webcam kholo
cap = cv2.VideoCapture(0)

print("Detection shuru ho rahi hai... 'q' dabao band karne ke liye.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. Model se prediction karwao
    results = model(frame, conf=0.5) # 0.5 matlab 50% confidence

    # 4. Results ko screen par dikhao
    annotated_frame = results[0].plot()

    cv2.imshow("AI Surveillance System - Real Time", annotated_frame)

    # 'q' dabane par band ho jaye
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()