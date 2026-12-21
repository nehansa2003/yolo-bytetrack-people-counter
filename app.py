
import os
import cv2
import time
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import torch
import math

from pathlib import Path
from ultralytics import YOLO


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="People Flow Analytics",
    page_icon="🚶",
    layout="wide"
)

st.title("People Flow Analytics")
st.caption(
    "YOLO26n | ByteTrack | Bidirectional People Detection and Counting"
)

MODEL_PATH = "models/yolo26n.pt"
TRACKER_PATH = "config/people_bytetrack.yaml"

MAX_FILE_SIZE = 25 * 1024 * 1024
MAX_DURATION = 180
MAX_WIDTH = 1280
MAX_HEIGHT = 720


# =====================================================
# 2. LOAD MODEL
# =====================================================

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not os.path.exists(TRACKER_PATH):
        raise FileNotFoundError(
            f"Tracker configuration not found: {TRACKER_PATH}"
        )

    return YOLO(MODEL_PATH)


# =====================================================
# 3. VIDEO VALIDATION
# =====================================================

def validate_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return False, "Unable to read the uploaded video."

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    cap.release()

    if fps <= 0 or frame_count <= 0:
        return False, "Invalid video metadata or unsupported video format."

    duration = frame_count / fps

    if duration > MAX_DURATION:
        return False, "Video duration must not exceed 15 seconds."

    valid_resolution = (
        (width <= MAX_WIDTH and height <= MAX_HEIGHT)
        or
        (width <= MAX_HEIGHT and height <= MAX_WIDTH)
    )

    if not valid_resolution:
        return False, "Video resolution must not exceed 1280 x 720."

    metadata = {
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frame_count,
        "duration": duration
    }

    return True, metadata

# Detection configuration
PERSON_CLASS = 0
MODEL_NAME = "yolo26n.pt"

CONFIDENCE = 0.10
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 960

# Counting configuration
LINE_MARGIN = 10
STABLE_FRAMES = 3

# Track-state retention
TRACK_BUFFER = 45

# =====================================================
# 4. COUNTING GEOMETRY
# =====================================================

def signed_line_distance(point, line_start, line_end):
    """
    Calculate the signed perpendicular distance from a point
    to an infinite line defined by two endpoints.

    Positive and negative values represent opposite sides.
    """

    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end

    dx = x2 - x1
    dy = y2 - y1

    length = math.hypot(dx, dy)

    if length == 0:
        raise ValueError(
            "Counting line endpoints must be different."
        )

    return (
        dx * (py - y1) - dy * (px - x1)
    ) / length


def segment_intersects_counting_line(
    p1,
    p2,
    line_start,
    line_end,
    eps=1e-6
):
    """
    Check whether the movement segment between p1 and p2
    intersects the finite counting line segment.

    This prevents counting movements that cross the
    infinite extension of the counting line.
    """

    x1, y1 = p1
    x2, y2 = p2

    x3, y3 = line_start
    x4, y4 = line_end

    denominator = (
        (x1 - x2) * (y3 - y4)
        -
        (y1 - y2) * (x3 - x4)
    )

    # Parallel or collinear segments
    if abs(denominator) < eps:
        return False

    t = (
        (x1 - x3) * (y3 - y4)
        -
        (y1 - y3) * (x3 - x4)
    ) / denominator

    u = -(
        (x1 - x2) * (y1 - y3)
        -
        (y1 - y2) * (x1 - x3)
    ) / denominator

    # Both intersection points must lie within their segments
    return (
        -eps <= t <= 1 + eps
        and
        -eps <= u <= 1 + eps
    )


def side_from_distance(distance, margin):
    """
    Determine which side of the counting line a point is on.

    Returns:
        1  : Positive side
       -1  : Negative side
        0  : Inside the margin/deadband
    """

    if distance > margin:
        return 1

    if distance < -margin:
        return -1

    return 0


def direction_from_sides(old_side, new_side):
    """
    Identify the direction of movement across the line.
    """

    if old_side == -1 and new_side == 1:
        return "negative_to_positive"

    if old_side == 1 and new_side == -1:
        return "positive_to_negative"

    return None



def process_video(
    video_path,
    output_path,
    model,
    line_start,
    line_end,
    in_direction,
    confidence,
    image_size,
    inference_device,
    line_margin=LINE_MARGIN,
    stable_frames=STABLE_FRAMES,
    track_buffer=TRACK_BUFFER
):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open uploaded video.")

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not source_fps or source_fps <= 0:
        source_fps = 25.0

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if line_start == line_end:
        cap.release()
        raise ValueError(
            "Counting line endpoints must be different."
        )

    if not (
        0 <= line_start[0] < frame_w
        and 0 <= line_start[1] < frame_h
        and 0 <= line_end[0] < frame_w
        and 0 <= line_end[1] < frame_h
    ):
        cap.release()
        raise ValueError(
            "Counting line coordinates are outside the video frame."
        )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        source_fps,
        (frame_w, frame_h)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output MP4.")

    # Fresh tracking and counting state for each video.
    states = {}
    events = []

    total_in = 0
    total_out = 0
    frame_index = 0

    start_time = time.time()

    progress = st.progress(0)
    status = st.empty()

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            result = model.track(
                source=frame,
                persist=True,
                classes=[PERSON_CLASS],
                conf=confidence,
                iou=IOU_THRESHOLD,
                imgsz=image_size,
                tracker=TRACKER_PATH,
                verbose=False,
                device=inference_device
            )[0]

            detections = []

            # Extract person detections and tracker IDs.
            if (
                result.boxes is not None
                and result.boxes.xyxy is not None
            ):

                xyxy = result.boxes.xyxy.cpu().numpy()

                ids = result.boxes.id

                confs = (
                    result.boxes.conf.cpu().numpy()
                    if result.boxes.conf is not None
                    else np.ones(len(xyxy))
                )

                if ids is not None:

                    ids = ids.cpu().numpy().astype(int)

                    for box, track_id, det_conf in zip(
                        xyxy, ids, confs
                    ):

                        x1, y1, x2, y2 = map(float, box)

                        foot = (
                            int((x1 + x2) / 2),
                            int(y2)
                        )

                        detections.append((
                            int(track_id),
                            (
                                int(x1),
                                int(y1),
                                int(x2),
                                int(y2)
                            ),
                            foot,
                            float(det_conf)
                        ))

            # =====================================
            # COUNTING LOGIC
            # =====================================

            for track_id, box, foot, det_conf in detections:

                distance = signed_line_distance(
                    foot,
                    line_start,
                    line_end
                )

                side = side_from_distance(
                    distance,
                    line_margin
                )

                # Initialize state for a new track.
                if track_id not in states:

                    states[track_id] = {
                        "stable_side": side,
                        "stable_point": (
                            foot if side != 0 else None
                        ),
                        "pending_side": 0,
                        "pending_frames": 0,
                        "last_seen": frame_index
                    }

                state = states[track_id]

                state["last_seen"] = frame_index

                if side != 0:

                    if state["stable_side"] == 0:

                        state["stable_side"] = side
                        state["stable_point"] = foot
                        state["pending_side"] = 0
                        state["pending_frames"] = 0

                    elif side == state["stable_side"]:

                        # Remains on original side.
                        state["stable_point"] = foot
                        state["pending_side"] = 0
                        state["pending_frames"] = 0

                    else:

                        # Candidate movement to the opposite side.
                        if state["pending_side"] == side:

                            state["pending_frames"] += 1

                        else:

                            state["pending_side"] = side
                            state["pending_frames"] = 1

                        # Confirm only after stable frames.
                        if state["pending_frames"] >= stable_frames:

                            old_side = state["stable_side"]
                            old_point = state["stable_point"]

                            if (
                                old_point is not None
                                and segment_intersects_counting_line(
                                    old_point,
                                    foot,
                                    line_start,
                                    line_end
                                )
                            ):

                                movement = direction_from_sides(
                                    old_side,
                                    side
                                )

                                if movement == in_direction:

                                    total_in += 1
                                    event_direction = "IN"

                                else:

                                    total_out += 1
                                    event_direction = "OUT"

                                events.append({
                                    "frame": frame_index,
                                    "timestamp_seconds": round(
                                        frame_index / source_fps,
                                        3
                                    ),
                                    "track_id": track_id,
                                    "direction": event_direction,
                                    "x": foot[0],
                                    "y": foot[1]
                                })

                            # Update stable state after confirmation.
                            state["stable_side"] = side
                            state["stable_point"] = foot
                            state["pending_side"] = 0
                            state["pending_frames"] = 0

                # =================================
                # DRAW PERSON DETECTIONS
                # =================================

                x1, y1, x2, y2 = box

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (50, 220, 50),
                    2
                )

                cv2.circle(
                    frame,
                    foot,
                    4,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    frame,
                    f"ID {track_id} {det_conf:.2f}",
                    (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (50, 220, 50),
                    2
                )

            # =====================================
            # REMOVE STALE TRACK STATES
            # =====================================

            stale_ids = [
                tid
                for tid, state in states.items()
                if frame_index - state["last_seen"] > track_buffer * 2
            ]

            for tid in stale_ids:
                del states[tid]

            # =====================================
            # DRAW COUNTING LINE AND TOTALS
            # =====================================

            cv2.line(
                frame,
                line_start,
                line_end,
                (0, 255, 255),
                3
            )

            cv2.circle(
                frame,
                line_start,
                6,
                (0, 255, 0),
                -1
            )

            cv2.circle(
                frame,
                line_end,
                6,
                (0, 0, 255),
                -1
            )

            cv2.rectangle(
                frame,
                (15, 15),
                (310, 105),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                f"IN: {total_in}",
                (30, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"OUT: {total_out}",
                (30, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 165, 255),
                2
            )

            writer.write(frame)

            frame_index += 1

            if total_frames > 0:

                progress.progress(
                    min(frame_index / total_frames, 1.0)
                )

            status.info(
                f"Processing frame {frame_index}/{total_frames}"
            )

    finally:

        cap.release()
        writer.release()

    elapsed = time.time() - start_time

    progress.progress(1.0)
    status.success("Video processing completed!")

    # =============================================
    # CREATE EVENT LOG
    # =============================================

    event_df = pd.DataFrame(
        events,
        columns=[
            "frame",
            "timestamp_seconds",
            "track_id",
            "direction",
            "x",
            "y"
        ]
    )

    metrics = {
        "frames_processed": frame_index,
        "processing_seconds": round(elapsed, 2),
        "processing_fps": round(
            frame_index / elapsed, 2
        ) if elapsed > 0 else 0,
        "source_fps": round(source_fps, 2),
        "IN": total_in,
        "OUT": total_out
    }

    return metrics, event_df

# =====================================================
# 6. FRONTEND
# =====================================================

st.subheader("1. Upload Video")

uploaded_file = st.file_uploader(
    "Upload an MP4 video",
    type=["mp4"],
    help="Maximum 15 seconds, 720p and 25 MB."
)

if uploaded_file is not None:

    if uploaded_file.size > MAX_FILE_SIZE:

        st.error("File exceeds the 25 MB upload limit.")
        st.stop()

    # Store uploaded video temporarily
    with tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        input_path = temp_file.name

    valid, metadata = validate_video(input_path)

    if not valid:

        st.error(metadata)
        os.remove(input_path)
        st.stop()

    st.success("Video uploaded and validated.")

    st.subheader("Video Information")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Resolution",
        f"{metadata['width']} × {metadata['height']}"
    )

    col2.metric(
        "Duration",
        f"{metadata['duration']:.2f} sec"
    )

    col3.metric(
        "Frame Rate",
        f"{metadata['fps']:.2f} FPS"
    )

    col4.metric(
        "Total Frames",
        metadata["frames"]
    )

    st.video(uploaded_file)

    # =============================================
    # COUNTING LINE CONFIGURATION
    # =============================================
    line_margin = st.slider(
    "Counting line margin",
    min_value=0,
    max_value=50,
    value=LINE_MARGIN,
    help="Creates a small buffer around the counting line."
    )

    stable_frames = st.slider(
    "Stable frames required",
    min_value=1,
    max_value=10,
    value=STABLE_FRAMES,
    help="Number of consecutive frames required to confirm a crossing."
    )
    st.divider()

    st.subheader("2. Configure Counting Line")

    width = metadata["width"]
    height = metadata["height"]

    orientation = st.selectbox(
        "Counting line orientation",
        ["Vertical", "Horizontal"]
    )

    if orientation == "Vertical":

        line_x = st.slider(
            "Line X position",
            0,
            width - 1,
            width // 2
        )

        line_y1 = st.slider(
            "Line starting Y",
            0,
            height - 1,
            int(height * 0.20)
        )

        line_y2 = st.slider(
            "Line ending Y",
            0,
            height - 1,
            int(height * 0.80)
        )

        line_start = (line_x, line_y1)
        line_end = (line_x, line_y2)

    else:

        line_y = st.slider(
            "Line Y position",
            0,
            height - 1,
            height // 2
        )

        line_x1 = st.slider(
            "Line starting X",
            0,
            width - 1,
            int(width * 0.10)
        )

        line_x2 = st.slider(
            "Line ending X",
            0,
            width - 1,
            int(width * 0.90)
        )

        line_start = (line_x1, line_y)
        line_end = (line_x2, line_y)

    if line_start == line_end:
        st.error("The counting line must have two different endpoints.")
        st.stop()

    direction_label = st.selectbox(
        "Which direction represents IN?",
        [
            "Negative to Positive",
            "Positive to Negative"
        ]
    )

    in_direction = (
        "negative_to_positive"
        if direction_label == "Negative to Positive"
        else "positive_to_negative"
    )

    confidence = st.slider(
        "Detection confidence",
        0.05,
        0.80,
        0.10,
        0.05
    )

    image_size = st.selectbox(
        "Inference image size",
        [640, 960],
        index=1
    )

    # Preview counting line on first frame
    cap = cv2.VideoCapture(input_path)
    ret, preview = cap.read()
    cap.release()

    if ret:

        cv2.line(
            preview,
            line_start,
            line_end,
            (0, 255, 255),
            3
        )

        st.image(
            cv2.cvtColor(
                preview,
                cv2.COLOR_BGR2RGB
            ),
            caption="Counting line preview",
            use_container_width=True
        )

    # =============================================
    # PROCESS BUTTON
    # =============================================

    st.divider()

    st.subheader("3. Run People Detection and Counting")

    if st.button(
        "Start Video Processing",
        type="primary",
        use_container_width=True
    ):

        try:

            st.info("Loading YOLO26n model...")

            model = load_model()

            inference_device = (
                "0" if torch.cuda.is_available() else "cpu"
            )

            device_name = (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "CPU"
            )

            st.info(f"Processing environment: {device_name}")

            with tempfile.TemporaryDirectory() as output_dir:

                output_path = os.path.join(
                    output_dir,
                    "annotated_output.mp4"
                )

                metrics, event_df = process_video(
                     video_path=input_path,
                     output_path=output_path,
                     model=model,
                     line_start=line_start,
                     line_end=line_end,
                     in_direction=in_direction,
                     confidence=confidence,
                     image_size=image_size,
                     inference_device=inference_device,
                     line_margin=line_margin,
                     stable_frames=stable_frames,
                     track_buffer=TRACK_BUFFER
                )

                # Load result into memory before temp folder closes
                with open(output_path, "rb") as f:
                    output_bytes = f.read()

            # =====================================
            # RESULTS
            # =====================================

            st.success("Processing completed successfully!")

            st.divider()

            st.subheader("4. Counting Results")

            c1, c2, c3 = st.columns(3)

            c1.metric("People IN", metrics["IN"])
            c2.metric("People OUT", metrics["OUT"])
            c3.metric(
                "Total Crossings",
                metrics["IN"] + metrics["OUT"]
            )

            st.subheader("Processing Performance")

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Processing Time",
                f"{metrics['processing_seconds']} sec"
            )

            p2.metric(
                "Processing FPS",
                metrics["processing_fps"]
            )

            p3.metric(
                "Source FPS",
                metrics["source_fps"]
            )

            st.caption(
                f"Hardware environment: {device_name} | "
                f"Model: YOLO26n | Tracker: ByteTrack"
            )

            # =====================================
            # ANNOTATED VIDEO
            # =====================================

            st.divider()

            st.subheader("5. Annotated Output Video")

            st.video(output_bytes)

            st.download_button(
                "Download Annotated Video",
                data=output_bytes,
                file_name="people_counting_output.mp4",
                mime="video/mp4"
            )

            # =====================================
            # EVENT LOG
            # =====================================

            st.subheader("Crossing Event Log")

            st.dataframe(
                event_df,
                use_container_width=True
            )

            csv_data = event_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Event Log CSV",
                data=csv_data,
                file_name="crossing_events.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(
                f"Processing failed: {str(e)}"
            )

        finally:

            if os.path.exists(input_path):
                os.remove(input_path)


st.divider()

st.caption(
    "People Flow Analytics | YOLO26n + ByteTrack | "
    "For authorised video processing only."
)
