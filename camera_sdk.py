# -*- coding: utf-8 -*-
"""
Camera SDK Wrapper
==================
Wraps the SciCamera GigE Vision SDK into a simple Python interface
for frame grabbing via hardware trigger.

Note: This module requires the proprietary SciCam SDK files
      (SciCam_class.py, etc.) which are NOT included in this repo.
      See README.md for setup instructions.
"""

import ctypes
import threading
import time
import cv2
import numpy as np
from queue import Queue, Empty

# SciCam SDK imports — these are proprietary and not distributed
# Install them from your camera vendor's SDK package
from SciCam_class import (
    SciCamera, SCI_DEVICE_INFO, SCI_DEVICE_INFO_LIST,
    SCI_CAMERA_OK, SciCamTLType, SciCamDeviceXmlType,
    SCI_CAM_PAYLOAD_ATTRIBUTE, SciCam_Payload_GetAttribute,
)


class CameraWrapper:
    """
    High-level wrapper for GigE Vision industrial cameras.

    Usage:
        cam = CameraWrapper()
        cam.open_camera_by_ip("192.168.1.100")
        cam.set_exposure_time(20.0)  # ms
        cam.start_grabbing()

        frame = cam.grab(timeout=1.0)  # returns BGR numpy array or None

        cam.close()
    """

    def __init__(self, log_func=None):
        self.cam = SciCamera()
        self.is_open = False
        self.g_bExit = False
        self.log_func = log_func
        self.grab_thread = None
        self.image_queue = Queue(maxsize=1)

    def log_message(self, message):
        if self.log_func:
            self.log_func(message)
        else:
            print(message)

    def open_camera_by_ip(self, ip: str):
        """Discover GigE devices and connect to the one matching `ip`."""
        devInfos = SCI_DEVICE_INFO_LIST()
        nRet = SciCamera.SciCam_DiscoveryDevices(devInfos, SciCamTLType.SciCam_TLType_Gige)
        if nRet != SCI_CAMERA_OK:
            raise RuntimeError(f"Device discovery failed (code {nRet})")

        if devInfos.count == 0:
            raise RuntimeError("No devices found on the network")

        # Find device by IP
        target_index = -1
        for ii in range(devInfos.count):
            info = devInfos.pDevInfo[ii]
            raw_ip = info.info.gigeInfo.ip
            camera_ip = (f"{raw_ip & 0xFF}."
                         f"{(raw_ip >> 8) & 0xFF}."
                         f"{(raw_ip >> 16) & 0xFF}."
                         f"{(raw_ip >> 24) & 0xFF}")
            if camera_ip == ip:
                target_index = ii
                break

        if target_index == -1:
            raise RuntimeError(f"Camera with IP {ip} not found")

        # Create + open
        nRet = self.cam.SciCam_CreateDevice(devInfos.pDevInfo[target_index])
        if nRet != SCI_CAMERA_OK:
            raise RuntimeError(f"Create device failed (code {nRet})")

        nRet = self.cam.SciCam_OpenDevice()
        if nRet != SCI_CAMERA_OK:
            raise RuntimeError(f"Open device failed (code {nRet})")

        # Set trigger mode off (continuous acquisition)
        self.cam.SciCam_SetEnumValueByStringEx(
            SciCamDeviceXmlType.SciCam_DeviceXml_Camera, "TriggerMode", "Off")

        self.is_open = True
        self.log_message(f"Camera {ip} connected")

    def set_exposure_time(self, exposure_ms: float):
        """Set exposure time in milliseconds."""
        if not self.is_open:
            raise RuntimeError("Camera not connected")
        nRet = self.cam.SciCam_SetFloatValueEx(
            SciCamDeviceXmlType.SciCam_DeviceXml_Camera,
            "ExposureTime",
            float(exposure_ms) * 1000.0,  # convert to microseconds
        )
        if nRet != SCI_CAMERA_OK:
            raise RuntimeError(f"Set exposure failed (code {nRet})")

    def start_grabbing(self):
        """Start continuous frame acquisition in a background thread."""
        if not self.is_open:
            raise RuntimeError("Camera not connected")

        nRet = self.cam.SciCam_StartGrabbing()
        if nRet != SCI_CAMERA_OK:
            raise RuntimeError(f"Start grabbing failed (code {nRet})")

        self.g_bExit = False
        self.grab_thread = threading.Thread(target=self._grab_worker, daemon=True)
        self.grab_thread.start()
        self.log_message("Continuous acquisition started")

    def stop_grabbing(self):
        """Stop frame acquisition."""
        self.g_bExit = True
        if self.grab_thread and self.grab_thread.is_alive():
            self.grab_thread.join(timeout=2.0)
        if self.is_open:
            self.cam.SciCam_StopGrabbing()

    def grab(self, timeout=1.0):
        """Get the latest frame as a BGR numpy array, or None on timeout."""
        try:
            return self.image_queue.get(timeout=timeout)
        except Empty:
            return None

    def close(self):
        """Stop acquisition and release the camera."""
        self.stop_grabbing()
        if self.is_open:
            self.cam.SciCam_CloseDevice()
            self.cam.SciCam_DeleteDevice()
            self.is_open = False
            self.log_message("Camera closed")

    # ---- Internal -------------------------------------------------------

    MONO8_PIXEL_FORMAT = 0x01080001

    def _grab_worker(self):
        """Background thread: grab frames and push to queue."""
        attr = SCI_CAM_PAYLOAD_ATTRIBUTE()

        while not self.g_bExit:
            try:
                ppayload = ctypes.c_void_p()
                if self.cam.SciCam_Grab(ppayload) != SCI_CAMERA_OK:
                    continue

                if SciCam_Payload_GetAttribute(ppayload, attr) == SCI_CAMERA_OK:
                    img_bgr = self._payload_to_bgr(attr)

                    # Keep only the latest frame
                    if self.image_queue.full():
                        try:
                            self.image_queue.get_nowait()
                        except Empty:
                            pass
                    self.image_queue.put(img_bgr)

                self.cam.SciCam_FreePayload(ppayload)

            except Exception as e:
                self.log_message(f"Grab error: {e}")
                time.sleep(0.01)

    def _payload_to_bgr(self, attr):
        """Convert raw payload to BGR numpy array."""
        img_attr = attr.imgAttr
        raw = ctypes.cast(
            img_attr.pData,
            ctypes.POINTER(ctypes.c_ubyte * img_attr.dataSize),
        )
        buf = np.frombuffer(raw.contents, dtype=np.uint8)

        h, w = img_attr.height, img_attr.width

        if img_attr.pixelFormat == self.MONO8_PIXEL_FORMAT:
            return cv2.cvtColor(buf.reshape(h, w), cv2.COLOR_GRAY2BGR)

        if len(buf) == h * w * 3:
            return buf.reshape(h, w, 3)

        self.log_message(f"Warning: unexpected pixel format 0x{img_attr.pixelFormat:08X}")
        return np.zeros((h, w, 3), dtype=np.uint8)
