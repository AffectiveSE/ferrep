"""Face detection and alignment compatible with Emotion-FAN.

Adapted from Emotion-FAN face_align_cuda.py (MIT, copyright 2019
DebinMeng19-OpenSourceLibrary); full notice in notices/Emotion-FAN.txt.
The unusual RGB/YCrCb/BGR conversion in equal_color is kept on purpose.
"""


def linear_equal(image):
    import cv2
    import numpy as np
    hist = cv2.calcHist([image], [0], None, [256], [0., 255.])
    nonzero = np.flatnonzero(hist[:, 0])
    lo, hi = (int(nonzero[0]), int(nonzero[-1])) if len(nonzero) else (0, 255)
    if lo == hi:
        raise ValueError('degenerate_contrast')
    lut = np.zeros(256, dtype=image.dtype)
    for i in range(256):
        lut[i] = 0 if i < lo else 255 if i > hi else int(255. * (i - lo) / (hi - lo) + .5)
    return cv2.LUT(image, lut)


def equal_color(image, clahe=False):
    import cv2
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCR_CB)
    channels = cv2.split(ycrcb)
    if clahe:
        cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(channels[0], channels[0])
    else:
        cv2.equalizeHist(channels[0], channels[0])
    cv2.merge(channels, ycrcb)
    cv2.cvtColor(ycrcb, cv2.COLOR_YCR_CB2BGR, image)
    return image


def detect_with_rescue(image, hog, cnn):
    boxes = hog(image, 1)
    if len(boxes):
        return image, boxes, 'hog', None
    boxes = cnn(image)
    if len(boxes):
        return image, boxes, 'cnn', None
    try:
        image = linear_equal(image)
    except ValueError as error:
        if str(error) != 'degenerate_contrast':
            raise
        return image, [], 'linear', 'degenerate_contrast'
    boxes = cnn(image)
    if len(boxes):
        return image, boxes, 'linear', None
    image = equal_color(image, clahe=True)
    boxes = cnn(image)
    if len(boxes):
        return image, boxes, 'clahe', None
    image = equal_color(image)
    boxes = cnn(image)
    return image, boxes, 'histogram', None if len(boxes) else 'no_face_after_rescue'


def align_bgr(bgr, hog, cnn, predictor):
    import cv2
    import dlib
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb, boxes, stage, reason = detect_with_rescue(rgb, hog, cnn)
    if not len(boxes):
        return None, stage, reason
    shape = predictor(rgb, boxes[0])
    face = dlib.get_face_chip(rgb, shape, size=224, padding=.25)
    return cv2.cvtColor(face, cv2.COLOR_RGB2BGR), stage, None
