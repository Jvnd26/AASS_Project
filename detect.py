
from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("runs/detect/train-2/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Run detection
    results = model(frame)
     # Draw results
    annotated_frame = results[0].plot()
    
    cv2.rectangle(frame, (100,100), (400,400), (0,0,255), 2)
       
    

   

    # Show output
    cv2.imshow("AASS Detection", annotated_frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()