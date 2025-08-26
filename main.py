import cv2
import numpy as np
from util import get_parking_spots_bboxes, empty_or_not

def calc_diff(im1, im2):
    """Calculate the mean absolute difference between two images."""
    return np.abs(np.mean(im1) - np.mean(im2))

def analyze_video(mask_path, video_path, step=30):
    """
    Analyzes the video and yields results frame by frame.

    Args:
        mask_path (str): Path to the mask image.
        video_path (str): Path to the video file.
        step (int): Frame interval for processing.

    Yields:
        dict: A dictionary containing the frame, available spots, and total spots.
    """
    mask = cv2.imread(mask_path, 0)
    cap = cv2.VideoCapture(video_path)

    connected_components = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)
    spots = get_parking_spots_bboxes(connected_components)

    spots_status = [None for _ in spots]
    diffs = [None for _ in spots]

    previous_frame = None
    frame_nmr = 0
    ret = True

    while ret:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_nmr % step == 0 and previous_frame is not None:
            for spot_indx, spot in enumerate(spots):
                x1, y1, w, h = spot
                spot_crop = frame[y1:y1 + h, x1:x1 + w, :]
                diffs[spot_indx] = calc_diff(spot_crop, previous_frame[y1:y1 + h, x1:x1 + w, :])

        if frame_nmr % step == 0:
            if previous_frame is None:
                arr_ = range(len(spots))
            else:
                arr_ = [j for j in np.argsort(diffs) if diffs[j] / np.amax(diffs) > 0.4]

            for spot_indx in arr_:
                spot = spots[spot_indx]
                x1, y1, w, h = spot
                spot_crop = frame[y1:y1 + h, x1:x1 + w, :]
                spots_status[spot_indx] = empty_or_not(spot_crop)

        if frame_nmr % step == 0:
            previous_frame = frame.copy()

        for spot_indx, spot in enumerate(spots):
            spot_status = spots_status[spot_indx]
            x1, y1, w, h = spots[spot_indx]
            color = (0, 255, 0) if spot_status else (0, 0, 255)
            frame = cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), color, 2)

        available_spots = sum(spots_status)
        total_spots = len(spots_status)

        # Yield the frame and parking spot info
        yield {"frame": frame, "available_spots": available_spots, "total_spots": total_spots}

        frame_nmr += 1

    cap.release()

# run frontend.py and not this file. This is linked with that one via backend.