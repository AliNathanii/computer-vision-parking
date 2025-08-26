import streamlit as st
import cv2
from main import analyze_video

st.title("Parking Spot Analyzer 🚗")

# Upload mask and video files
mask_file = st.file_uploader("Upload Mask Image", type=["png"])
video_file = st.file_uploader("Upload Video File", type=["mp4"])

# Buttons for the two options
if mask_file and video_file:
    # Save uploaded files
    with open("data/mask.png", "wb") as f:
        f.write(mask_file.read())
    with open("data/video.mp4", "wb") as f:
        f.write(video_file.read())

    st.write("Files uploaded successfully. Choose an analysis option below:")

    col1, col2 = st.columns(2)

    with col1:
        live_analysis = st.button("Live Video Analysis")

    with col2:
        picture_analysis = st.button("Picture-by-Picture Analysis")

    mask_path = "data/mask.png"
    video_path = "data/video.mp4"

    if live_analysis:
        st.write("Starting live video analysis...")
        cap = cv2.VideoCapture(video_path)
        frame_placeholder = st.empty()
        spot_info_placeholder = st.empty()

        for result in analyze_video(mask_path, video_path):
            # Convert BGR to RGB for Streamlit display
            frame_rgb = cv2.cvtColor(result["frame"], cv2.COLOR_BGR2RGB)

            # Display the live video frame and parking spot info
            frame_placeholder.image(frame_rgb, caption="Live Video Frame", use_container_width=True)
            spot_info_placeholder.text(
                f"Available spots: {result['available_spots']} / {result['total_spots']}"
            )

        st.success("Live video analysis complete!")

    if picture_analysis:
        st.write("Starting picture-by-picture analysis...")
        results = analyze_video(mask_path, video_path)

        for i, result in enumerate(results):
            # Convert BGR to RGB for Streamlit display
            frame_rgb = cv2.cvtColor(result["frame"], cv2.COLOR_BGR2RGB)

            # Display each frame as a picture
            st.image(frame_rgb,
                     caption=f"Frame {i + 1}: Available spots {result['available_spots']} / {result['total_spots']}",
                     use_container_width=True)

        st.success("Picture-by-picture analysis complete!")
else:
    st.warning("Please upload both a mask image and a video file.")

# run this file and not the main file.
# use the comment "streamlit run frontend.py"