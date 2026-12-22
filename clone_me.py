import os
import time
import cv2
import numpy as np
import onnxruntime 

HERE = os.path.dirname(os.path.abspath(__file__))
model = onnxruntime.InferenceSession(os.path.join(HERE,"modnet.onnx"))
INPUT = model.get_inputs()[0].name

def get_mask(frame):
    h,w = frame.shape[:2]
    small = cv2.resize(frame,(round(w*256/h/32)*32,256))
    rgb = cv2.cvtColor(small,cv2.COLOR_BGR2RGB).astype(np.float32)
    x = (rgb / 127.5 - 1).transpose(2,0,1)[None]

    mask = model.run(None,{INPUT:x})[0][0,0]
    return cv2.resize(mask,(w,h))

def paste(background, person, mask):
    alpha = mask[:,:, None]
    return (person * alpha + background * (1-alpha)).astype (np.uint8)

video =cv2.VideoCapture(0)
clones = []

print("Controls: SPACE = freeze clone | S = save photo | Q = quit")

while True:
    ok,frame = video.read()
    if not ok:
        break
    frame = cv2.flip(frame,1) #mirrow view
    mask = get_mask (frame)
    view = frame.copy()
    for old_frame, old_mask in clones:
        view = paste(view, old_frame, old_mask)
    view = paste(view,frame, mask)
    cv2.imshow("Clone Me",view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord (" "):
        clones.append((frame.copy(), mask.copy()))
        print (f"Captured clone #{len(clones)}")
    elif key == ord ("s"):
        name = time.strftime("clone_%H%M%S.jpg")
        
        cv2.imwrite(os.path.join(HERE, name), view)
        print(f"Saved {name}!")

video. release()
cv2.destroyAllWindows ()