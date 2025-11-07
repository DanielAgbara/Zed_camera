########################################################################
# Real-Time Spatial Mapping Visualization with ZED Camera
# Based on Stereolabs SDK Sample
########################################################################

import pyzed.sl as sl
import cv2
import numpy as np
import sys


def main():
    # Create a ZED camera object
    zed = sl.Camera()

    # Initialize parameters
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.AUTO
    init_params.coordinate_system = sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP
    init_params.coordinate_units = sl.UNIT.METER

    # Open the camera
    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        print("Failed to open camera. Exiting.")
        exit(1)

    # Enable positional tracking (required for mapping)
    tracking_params = sl.PositionalTrackingParameters()
    if zed.enable_positional_tracking(tracking_params) != sl.ERROR_CODE.SUCCESS:
        print("Failed to enable positional tracking.")
        zed.close()
        exit(1)

    # Enable spatial mapping
    mapping_params = sl.SpatialMappingParameters(map_type=sl.SPATIAL_MAP_TYPE.MESH)
    if zed.enable_spatial_mapping(mapping_params) != sl.ERROR_CODE.SUCCESS:
        print("Failed to enable spatial mapping.")
        zed.close()
        exit(1)

    print("Spatial Mapping started. Move the camera slowly to scan the environment.")
    print("Press ESC to stop and exit.\n")

    runtime_params = sl.RuntimeParameters()
    mesh = sl.Mesh()
    image = sl.Mat()

    # Main loop
    while True:
        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            # Retrieve current left image for visualization
            zed.retrieve_image(image, sl.VIEW.LEFT)
            frame = image.get_data()
            frame = image.get_data()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            # Retrieve mapping state to monitor progress
            mapping_state = zed.get_spatial_mapping_state()
            sys.stdout.write(f"Mapping state: {mapping_state}\033[K\r")
            sys.stdout.flush()

            # Extract current (partial) mesh every few frames for display
            zed.extract_whole_spatial_map(mesh)

            # Generate a 2D depth projection of the current map for visualization
            # We’ll use the depth map as a simple 2D representation of mapping progress
            depth = sl.Mat()
            zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
            depth_data = depth.get_data()

            # Normalize depth for display
            depth_display = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
            depth_display = np.uint8(depth_display)
            depth_display = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)

            # Stack RGB and depth side-by-side
            combined = np.hstack((frame, depth_display))

            cv2.imshow("ZED Spatial Mapping (Left Image + Depth Map)", combined)

            key = cv2.waitKey(1)
            if key == 27:  # ESC to exit
                break

    print("\nStopping spatial mapping...")

    # Disable features and close camera
    zed.disable_spatial_mapping()
    zed.disable_positional_tracking()
    zed.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
