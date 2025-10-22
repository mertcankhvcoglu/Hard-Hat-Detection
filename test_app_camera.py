from ultralytics import YOLO
import cv2


MODEL_YOLU = 'runs/detect/train9/weights/best.pt'
model = YOLO(MODEL_YOLU)
kamera = cv2.VideoCapture(0)

while True:
    ret, frame = kamera.read()
    if not ret:
        break

    results = model(frame, stream=True)

    for result in results:

        annotated_frame = result.plot()
        
        cv2.imshow('Real-time object detection', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

kamera.release()
cv2.destroyAllWindows()