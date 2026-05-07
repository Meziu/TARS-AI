import cv2
import numpy as np

points = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point added: {x}, {y}")

img = cv2.imread("corkscrew.png")

cv2.imshow("Track", img)
cv2.setMouseCallback("Track", click_event)

while True:
    display = img.copy()
    for p in points:
        cv2.circle(display, p, 2, (0, 0, 255), -1)

    cv2.imshow("Track", display)

    key = cv2.waitKey(1)
    if key == 27:  # ESC to quit
        break

cv2.destroyAllWindows()

# Save points
np.save("centerline.npy", np.array(points))
