########################################################################
# Real-Time ZED 2 Body Tracking Visualization + Auto Snapshot
########################################################################

import pyzed.sl as sl
import cv2
import numpy as np
import time
import os


def main():
    # --- 1. Initialize camera ---
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_units = sl.UNIT.METER
    init_params.sdk_verbose = 1

    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        print("Failed to open ZED camera.")
        exit(1)

    # --- 2. Enable positional tracking ---
    tracking_params = sl.PositionalTrackingParameters()
    tracking_params.set_floor_as_origin = True
    zed.enable_positional_tracking(tracking_params)

    # --- 3. Enable body tracking ---
    body_params = sl.BodyTrackingParameters()
    body_params.detection_model = sl.BODY_TRACKING_MODEL.HUMAN_BODY_FAST
    body_params.enable_tracking = True
    body_params.enable_body_fitting = True

    if zed.enable_body_tracking(body_params) != sl.ERROR_CODE.SUCCESS:
        print("Failed to enable body tracking.")
        zed.close()
        exit(1)

    print("Body Tracking started... Move in front of the camera.")
    print("Press ESC to exit.\n")

    # --- 4. Runtime settings ---
    runtime_params = sl.RuntimeParameters()
    body_runtime = sl.BodyTrackingRuntimeParameters()
    body_runtime.detection_confidence_threshold = 40
    bodies = sl.Bodies()
    image = sl.Mat()

    # --- 5. Skeleton layout (joint connections) ---
    skeleton_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15),
        (12, 16), (16, 17), (17, 18)
    ]

    # --- 6. Prepare snapshot system ---
    save_dir = "snapshots"
    os.makedirs(save_dir, exist_ok=True)
    last_capture_time = time.time()

    # --- 7. Main loop ---
    while True:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            # Get RGB image
            zed.retrieve_image(image, sl.VIEW.LEFT)
            frame = image.get_data()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # Retrieve detected bodies
            zed.retrieve_bodies(bodies, body_runtime)
            if bodies.is_new:
                body_list = bodies.body_list
                for body in body_list:
                    keypoints_2d = body.keypoint_2d
                    for (x, y) in keypoints_2d:
                        if x > 0 and y > 0:
                            cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)

                    for (start, end) in skeleton_edges:
                        if start < len(keypoints_2d) and end < len(keypoints_2d):
                            x1, y1 = keypoints_2d[start]
                            x2, y2 = keypoints_2d[end]
                            if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

                    # Display tracking ID
                    head_x, head_y = keypoints_2d[0]
                    if head_x > 0 and head_y > 0:
                        cv2.putText(frame, f"ID: {body.id}", (int(head_x), int(head_y) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # --- Take snapshot every 10 seconds ---
            current_time = time.time()
            if current_time - last_capture_time >= 10:
                filename = os.path.join(save_dir, f"snapshot_{int(current_time)}.jpg")
                cv2.imwrite(filename, frame)
                print(f"[INFO] Snapshot saved: {filename}")
                last_capture_time = current_time

            # --- Display the video feed ---
            cv2.imshow("ZED 2 Body Tracking + Snapshots", frame)

            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break

    # --- 8. Cleanup ---
    zed.disable_body_tracking()
    zed.disable_positional_tracking()
    zed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
