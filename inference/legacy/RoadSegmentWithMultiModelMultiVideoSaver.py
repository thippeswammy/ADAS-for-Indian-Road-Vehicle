import time

import cv2
import numpy as np
from ultralytics import YOLO

# Define class IDs and corresponding colors
vehicle_classes = [1, 2, 3, 5, 7, 24, 16, 0]
colors = [
    (0, 255, 0),  # drivable fallback (bright green)
    (128, 64, 128),  # road (purple-gray)
    (255, 255, 255),  # motorcycle (bright red)
    (255, 255, 255),  # sky (light sky blue)
    (255, 255, 0),  # curb (white)
    (128, 128, 128),  # building (gray)
    (34, 139, 34),  # vegetation (forest green)
    (255, 140, 0),  # obs-str-bar-fallback (dark orange)
    (255, 228, 196),  # billboard (bisque)
    (255, 215, 0),  # auto rickshaw (gold)
    (218, 165, 32),  # pole (goldenrod)
    (0, 0, 255),  # car (bright blue)
    (139, 69, 19),  # truck (saddle brown)
    (255, 255, 0),  # person (bright yellow)
    (160, 82, 45),  # animal (sienna)
    (0, 255, 255),  # rider (cyan)
    (220, 20, 60),  # vehicle fallback (crimson)
    (255, 20, 147),  # non-drivable fallback (deep pink)
    (169, 169, 169),  # wall (dark gray)
    (240, 230, 140),  # fallback background (khaki)
    (0, 128, 0),  # fence (dark green)
    (255, 69, 0),  # traffic sign (red-orange)
    (47, 79, 79),  # guard rail (dark slate gray)
    (75, 0, 130),  # pole group (indigo)
    (255, 105, 180),  # bus (hot pink)
]
wantObjectMasks = False


def safe_area(overlay, vehiclePos):
    for box in vehiclePos:
        start, top, end, bottom = box[0], box[3], box[2], box[1]
        for y in range(overlay.shape[0] - 1, -1, -1):
            for x in range(overlay.shape[1] - 1, -1, -1):
                if (start <= x <= end and bottom <= y <= top) and (overlay[y][x] == (0, 255, 0)).all():
                    overlay[y][x] = (0,) * 3
    return overlay.astype(np.uint8)


def convert_green_to_binary(image, threshold=127):
    green_channel = image[:, :, 1]  # Extract green channel
    _, binary_image = cv2.threshold(green_channel, threshold, 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)  # Convert to 3 channels


def run_yolo_segmentation_on_video(models, video_path, conf=0.5, display=False, save_path=None, transparency=0.5,
                                   input_size=None):
    cap = cv2.VideoCapture(video_path)
    if not input_size:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    else:
        frame_width = input_size[0]
        frame_height = input_size[1]
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if save_path:
        out = cv2.VideoWriter(save_path + "videoFinely" + str(i) + ".mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps,
                              (frame_width, frame_height))
        out1 = cv2.VideoWriter(save_path + "videoFinelySquare" + str(i) + ".mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps,
                               (frame_width, frame_height))
        out2 = cv2.VideoWriter(save_path + "videoMasks" + str(i) + ".mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps,
                               (frame_width, frame_height))
        out3 = cv2.VideoWriter(save_path + "videoMasksSquare" + str(i) + ".mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps,
                               (frame_width, frame_height))
        out4 = cv2.VideoWriter(save_path + "videoMaskBinary" + str(i) + ".mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps,
                               (frame_width, frame_height))
        out5 = cv2.VideoWriter(save_path + "videoMaskBinarySquare" + str(i) + ".mp4", cv2.VideoWriter_fourcc(*'mp4v'),
                               fps, (frame_width, frame_height))
    if save_path or save_main_video:
        if not save_path.endswith(('.mp4', '.avi')):
            save_path += f"\\outputVideo{i}.mp4"  # Ensure valid filename
        out6 = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

    paused = False
    NumberPressed = 1
    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if NumberPressed > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, cap.get(cv2.CAP_PROP_POS_FRAMES) + NumberPressed)

            if input_size is not None:
                frame = cv2.resize(frame, (input_size[0], input_size[1]))
            combined_overlay = np.zeros_like(frame, dtype=np.uint8)
            for count, model in enumerate(models):
                results = model.predict(frame, conf=conf, imgsz=(input_size[0], input_size[1]))
                for result in results:
                    vehicle_positions = []
                    if result.masks is not None:
                        for mask, box in zip(result.masks.xy, result.boxes):
                            cls_id = int(box.cls[0])
                            if cls_id in vehicle_classes and cls_id < len(colors) and count >= len(models) - 1:
                                x_min, y_min, x_max, y_max = map(int, box.xyxy[0])
                                vehicle_positions.append([x_min, y_min, x_max, y_max])
                                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), colors[cls_id], 2)
                            if (cls_id == 0 and count != len(models) - 1) or wantObjectMasks:
                                points = np.int32(mask).reshape((-1, 1, 2))
                                # Clamp points within image boundaries
                                points[:, :, 0] = np.clip(points[:, :, 0], 0, frame_width - 1)
                                points[:, :, 1] = np.clip(points[:, :, 1], 0, frame_height - 1)
                                if points.size > 0:
                                    try:
                                        cv2.fillPoly(combined_overlay, [points], colors[cls_id])
                                    except cv2.error as e:
                                        print(f"Failed to draw polygon for class {cls_id}: {e}")
            if save_path:
                out.write(cv2.addWeighted(combined_overlay, transparency, frame, 1 - transparency, 0))
                out2.write(combined_overlay)
                out4.write(convert_green_to_binary(combined_overlay))
            combined_overlay = safe_area(combined_overlay, vehicle_positions)
            # Create a mask for non-black areas in the overlay
            mask = np.any(combined_overlay != 0, axis=-1, keepdims=True)
            # Blend only the segmented areas while keeping the original frame for the rest
            Blend = np.where(mask, cv2.addWeighted(combined_overlay, transparency, frame, 1 - transparency, 0), frame)

            frame = cv2.addWeighted(combined_overlay, transparency, frame, 1 - transparency, 0)
            if save_path:
                out1.write(frame)
                out3.write(combined_overlay)
                out5.write(convert_green_to_binary(combined_overlay))
            if save_path or save_main_video:
                out6.write(Blend)
        if display:
            cv2.imshow("Road Vehicle Segmentation", frame)
            key = cv2.waitKey(1)
            if key == ord('p'):  # Pause/unpause when "P" is pressed
                paused = not paused
            elif key in [ord(str(i)) for i in range(1, 10)]:  # Frame skip based on "1-9"
                NumberPressed = key - ord('1')  # If key = '2', skip 1 frame, '3' skip 2, and so on.
            elif key == ord('q'):  # Quit the loop
                break

    cap.release()
    if save_path:
        out.release()
        out1.release()
        out2.release()
        out3.release()
        out4.release()
        out5.release()
    if save_path or save_main_video:
        out6.release()
    cv2.destroyAllWindows()
    return total_frames


def run_model_thread(model_paths, video_path, conf=0.5, display=False, save_path=None, transparency=0.5,
                     input_size=None):
    models = [YOLO(model_path).to('cuda') for model_path in model_paths]
    return run_yolo_segmentation_on_video(models=models, video_path=video_path,
                                          conf=conf, display=display, save_path=save_path,
                                          transparency=transparency, input_size=input_size)


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Run multi-model road segmentation across videos and log FPS.")
    parser.add_argument("--road-model", default="weights/best.pt", help="Path to road segmentation weights.")
    parser.add_argument("--object-model", default="yolo11x-seg.pt", help="Path to object segmentation weights.")
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument("--output-dir", default="./outputs", help="Directory for logs and optional saved videos.")
    parser.add_argument("--resolution", type=int, nargs=2, default=[854, 480], metavar=("W", "H"))
    parser.add_argument("--conf", type=float, default=0.75, help="Confidence threshold.")
    parser.add_argument("--save", action="store_true", help="Save output video to --output-dir.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV display window.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_file_path = os.path.join(args.output_dir, "processing_log.txt")
    size = args.resolution
    save_path = (
        os.path.join(args.output_dir, f"segmented_{size[0]}_{size[1]}.mp4")
        if args.save
        else None
    )

    with open(log_file_path, 'a', encoding='utf-8') as log_file:
        start_time = time.time()
        total_frames = run_model_thread(
            model_paths=[args.road_model, args.object_model],
            conf=args.conf,
            display=not args.no_display,
            save_path=save_path,
            transparency=0.5,
            input_size=size,
            video_path=args.video,
        )
        elapsed_time = max(time.time() - start_time, 1e-6)
        hours, remainder = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        fps = total_frames / elapsed_time
        log_entry = (
            f"Video: {args.video}, Resolution: {size[0]}x{size[1]}, "
            f"Processing time: {int(hours)} hr, {int(minutes)} min, {seconds:.2f} sec, "
            f"FPS: {fps:.2f}\n"
        )
        log_file.write(log_entry)
        print(log_entry)
