# from django.http.response import HttpResponse, JsonResponse
# from django.shortcuts import render
# import cv2
# import cvlib as cv
# from cvlib.object_detection import draw_bbox
# import base64
# from django.views.decorators.csrf import csrf_exempt


# def detect_and_draw_box(filename, model="yolov3.weights", confidence=0.6):
#     img_filepath = "home/static/home/images/"+filename
#     img = cv2.imread(img_filepath)
#     bbox, label, conf = cv.detect_common_objects(img, model=model)
#     print(f"========================nImage processed: {filename}n")
#     output_image = draw_bbox(img, bbox, label, conf)
#     cv2.imwrite('home/static/home/images/'+filename, output_image)
#     d = {'label': label, 'conf': conf}
#     print(d)
#     return d

# def index(request):
#     return render(request,'index.html')

# @csrf_exempt
# def savepic(request):
#     img_uri = request.body
#     img_uri = str(img_uri)
#     data = img_uri[25:]
#     data =base64.b64decode(data)
#     f = open('home/static/home/images/img.jpg','wb')
#     f.write(data)
#     f.close()
#     d = detect_and_draw_box("img.jpg")
#     return JsonResponse(d)

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
import cv2
import numpy as np
import base64
import os

# Paths to YOLO files
YOLO_CONFIG_PATH = 'yolov3.cfg'
YOLO_WEIGHTS_PATH = 'yolov3.weights'
YOLO_CLASSES_PATH = 'coco.names'

# Load YOLO model
net = cv2.dnn.readNet(YOLO_WEIGHTS_PATH, YOLO_CONFIG_PATH)

# Load class labels
with open(YOLO_CLASSES_PATH, 'r') as f:
    classes = [line.strip() for line in f.readlines()]

def detect_and_draw_box(filename, confidence_threshold=0.5, nms_threshold=0.4):
    img_filepath = os.path.join('home/static/home/images', filename)
    img = cv2.imread(img_filepath)
    if img is None:
        return {'error': 'Image not found'}

    height, width = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    detections = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in detections:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > confidence_threshold:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, nms_threshold)
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, f"{label} {confidence:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    output_filepath = os.path.join('home/static/home/images', filename)
    cv2.imwrite(output_filepath, img)
    return {'label': [str(classes[id]) for id in class_ids], 'conf': confidences}

def index(request):
    return render(request, 'index.html')

@csrf_exempt
def savepic(request):
    img_uri = request.body
    img_uri = str(img_uri)
    data = img_uri.split(',')[1]
    data = base64.b64decode(data)
    
    img_filepath = 'home/static/home/images/img.jpg'
    with open(img_filepath, 'wb') as f:
        f.write(data)
    
    d = detect_and_draw_box("img.jpg")
    return JsonResponse(d)
