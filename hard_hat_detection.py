import cv2
from ultralytics import YOLO
import numpy as np

# --- AYARLAR ---
MODEL_YOLU = 'runs/detect/train9/weights/best.pt'
VIDEO_YOLU = 'sources/İnsaat.mp4' 
# güven eşiği, bu değerin üstündeyse direkt baretli olarak işaretliyoruz.
YUKSEK_GUVEN_ESIGI = 0.30 

# model-sınıf isimler
model = YOLO(MODEL_YOLU)
class_names = model.names
print(f"Sınıf isimleri: {class_names}")

HEAD_ID = 0
HELMET_ID = 1

# IoU fonk çakışma kontrolü
def calculate_iou(box1, box2):
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
    if inter_area == 0: return 0.0
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    if union_area == 0: return 0.0
    return inter_area / union_area

video_capture = cv2.VideoCapture(VIDEO_YOLU)

while video_capture.isOpened():
    ret, frame = video_capture.read()
    if not ret:
        break

    # modelle tespit yap. düşük eşikle tüm olası sonuçları al
    results = model(frame, conf=0.1, verbose=False) 
    
    #  koordinatlar, sınıflar, GÜVEN SKORLARI
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    classes = results[0].boxes.cls.cpu().numpy().astype(int)
    confs = results[0].boxes.conf.cpu().numpy()

    # İşlenmiş kutuların indekslerini takip etmek için bir liste
    processed_indices = set()

    # ------- 1. kural YÜKSEK GÜVENLİ BARETLERİ İŞARETLE--------
    for i in range(len(boxes)):
        if classes[i] == HELMET_ID and confs[i] > YUKSEK_GUVEN_ESIGI:
            box = boxes[i]
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(frame, f'Baretli ({confs[i]:.2f})', (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            processed_indices.add(i)

            # Bu baretle çakışan bir kafa varsa, onu da işlenmiş say
            for j in range(len(boxes)):
                if j not in processed_indices and classes[j] == HEAD_ID:
                    if calculate_iou(boxes[i], boxes[j]) > 0.1:
                        processed_indices.add(j)

    # --- 2. kural KALAN NESNELER ---
    for i in range(len(boxes)):
        # eğer nesne 1. kuralda işlenmişse atla
        if i in processed_indices:
            continue

        # kalanlardan 'head' olanları baretsiz olarak işaretle
        if classes[i] == HEAD_ID:
            box = boxes[i]
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
            cv2.putText(frame, f'BARETSIZ! ({confs[i]:.2f})', (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Kalan 'helmet'lar ise düşük güvenli baretlerdir, onları da çizdirebiliriz (isteğe bağlı)
        # elif classes[i] == HELMET_ID:
        #     box = boxes[i]
        #     cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 255), 2) # Sarı renkte
        #     cv2.putText(frame, f'Dusuk Guven Baret ({confs[i]:.2f})', (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


    cv2.imshow('Guven Skoru Odakli Tespit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()