import time
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

print('NumPy :', np.__version__)
print('OpenCV:', cv2.__version__)

def show(images, titles=None, cols=None, size=3.2, cmap='gray'):
    # 여러 장을 한 줄로 보여 준다. 흑백은 0~255 고정, 컬러는 RGB로 가정
    if not isinstance(images, (list, tuple)):
        images, titles = [images], [titles] if titles else None
    n = len(images)
    cols = cols or n
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        ax.axis('off')
        if i >= n:
            continue
        im = images[i]
        if im.ndim == 2:
            ax.imshow(im, cmap=cmap, vmin=0, vmax=255 if im.dtype == np.uint8 else None)
        else:
            ax.imshow(im)
        if titles:
            ax.set_title(titles[i])
    plt.tight_layout()
    plt.show()

train_dir = Path(__file__).resolve().parents[1] / 'FaceImage' / 'train'
train_images = []

for path in sorted(train_dir.glob('*.jpg')):
    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise ValueError(f'사진을 읽을 수 없습니다: {path}')
    train_images.append(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

print(f'train 사진 {len(train_images)}장을 불러왔습니다.')

image_count = len(train_images)

show(train_images)

face_Cr_min_sum = 0
face_Cr_max_sum = 0
face_Cb_min_sum = 0
face_Cb_max_sum = 0

face_Cr_min_values = []
face_Cr_max_values = []
face_Cb_min_values = []
face_Cb_max_values = []

for i in range(image_count):
    ycc = cv2.cvtColor(train_images[i], cv2.COLOR_RGB2YCrCb)
    Y,Cr,Cb = Y, Cr, Cb = cv2.split(ycc)

    book_mask = (Cr >= 133) & (Cr <= 173) & (Cb >= 77) & (Cb <= 127)

    ref = cv2.inRange(cv2.cvtColor(train_images[i], cv2.COLOR_RGB2YCrCb), (0, 133, 77),(255, 173, 127)) > 0

    face_start = (60, 120)
    face_end = (119, 137)

    face_rectangle_color = (0,0,255)
    face_rectangle_thickness = 2

    roi_image = train_images[i].copy()
    roi_image = cv2.rectangle(roi_image, face_start, face_end, face_rectangle_color, face_rectangle_thickness)

    face_x1, face_x2 = sorted([face_start[0], face_end[0]])
    face_y1, face_y2 = sorted([face_start[1], face_end[1]])

    cropped_face_image = train_images[i][face_y1:face_y2, face_x1:face_x2]

    face_ycc = cv2.cvtColor(cropped_face_image, cv2.COLOR_RGB2YCrCb)
    face_Y, face_Cr, face_Cb = cv2.split(face_ycc)

    face_Cr_min_values.append(np.min(face_Cr))
    face_Cr_max_values.append(np.max(face_Cr))
    face_Cb_min_values.append(np.min(face_Cb))
    face_Cb_max_values.append(np.max(face_Cb))

    face_Cr_min_sum += int(face_Cr_min_values[i])
    face_Cr_max_sum += int(face_Cr_max_values[i])
    face_Cb_min_sum += int(face_Cb_min_values[i])
    face_Cb_max_sum += int(face_Cb_max_values[i])

    show((roi_image,cropped_face_image))

# calculate mean value of CbCr min max
face_Cr_min_mean = face_Cr_min_sum / image_count
face_Cr_max_mean = face_Cr_max_sum / image_count
face_Cb_min_mean = face_Cb_min_sum / image_count
face_Cb_max_mean = face_Cb_max_sum / image_count

face_Cr_min_values
face_Cr_max_values
face_Cb_min_values
face_Cb_max_values

rank = range(1, len(face_Cr_min_values) + 1)

plt.figure(figsize=(8, 4))
plt.plot(rank, face_Cr_min_values, "o-", color="tab:red", label="Cr min")
plt.plot(rank, face_Cr_max_values, "o--", color="tab:red", label="Cr max")
plt.plot(rank, face_Cb_min_values, "o-", color="tab:blue", label="Cb min")
plt.plot(rank, face_Cb_max_values, "o--", color="tab:blue", label="Cb max")

plt.xticks(rank)
plt.xlabel("Rank")
plt.ylabel("Channel value")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print()
print("mean values")
print("min Cr : ", face_Cr_min_mean, "max Cr : ", face_Cr_max_mean)
print("min Cb : ", face_Cb_min_mean, "max Cb : ", face_Cb_max_mean)