import cv2
import numpy as np
import time
import csv
from collections import deque
import os

PIXEL_TO_METER = 0.000541

cap = cv2.VideoCapture(0)

bg = cv2.createBackgroundSubtractorMOG2()

path = deque(maxlen=200)

last_center = None
last_time = None

speed_list = []

start_time = time.time()

file_exists = os.path.isfile("trajectory_data.csv")

csv_file = open("trajectory_data.csv","a",newline="")
writer = csv.writer(csv_file)

if not file_exists:
    writer.writerow(["time","x","y","speed"])


while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)

    mask = bg.apply(frame)
    kernel = np.ones((5,5),np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 2000:
            x,y,w,h = cv2.boundingRect(c)
            center = (int(x+w/2), int(y+h/2))
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

            path.append(center)
            current_time = time.time()

            if last_center is not None:
                dx = center[0] - last_center[0]
                dy = center[1] - last_center[1]
                pixel_distance = np.sqrt(dx*dx + dy*dy)
                meter_distance = pixel_distance * PIXEL_TO_METER
                dt = current_time - last_time
                if dt > 0:
                    speed = meter_distance / dt
                    speed_list.append(speed)
                    elapsed = current_time - start_time
                    writer.writerow([
                        round(elapsed,2),
                        round(center[0],2),
                        round(center[1],2),
                        round(speed,2)
                    ])

            last_center = center
            last_time = current_time

    for i in range(1,len(path)):

        if path[i-1] is None or path[i] is None:
            continue

        cv2.line(frame,path[i-1],path[i],(255,0,0),3)

    if len(speed_list) > 0:

        avg_speed = sum(speed_list)/len(speed_list)

        cv2.putText(frame,
                    f"Average Speed: {avg_speed:.2f} m/s",
                    (30,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    2)

    cv2.imshow("Object Tracking",frame)

    key = cv2.waitKey(1)

    if key == ord('c'):

        path.clear()
        speed_list.clear()
        last_center = None
        last_time = None

    if key == 27:
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()