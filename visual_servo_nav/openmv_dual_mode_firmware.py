"""OpenMV4 H7 Plus USB VCP JPEG streaming firmware.

Protocol (host -> OpenMV):
  b'F' : Fixed-VGA mode (640x480 native, quality=80). Never changes resolution
         afterwards; the host runs both stages on this one stream.
  b'H' : High-resolution low-FPS search mode (VGA 640x480, quality=80, ~4-5 FPS)
  b'L' : High-FPS grasp/alignment mode     (QVGA 320x240, quality=75, ~12-15 FPS)

Protocol (OpenMV -> host):
  [0xAA, 0x55][mode_byte: 'H' or 'L'][4-byte little-endian length][JPEG bytes]

Fixed VGA ('F') reuses the 'H' packet mode byte: the packet already describes a
640x480 VGA image, so no new label is invented and no upscaling is implied.

Safety rule:
  Mode switch discards WARMUP_FRAMES frames so auto-exposure/white-balance
  settles before frames are emitted. Host MUST brake the chassis to zero speed
  before requesting a mode change.
"""
import struct
import time

import pyb
import sensor
from pyb import USB_VCP

SYNC_MAGIC = b'\xaa\x55'
WARMUP_FRAMES = 3
FIXED_VGA = b'F'

MODE_PARAMS = {
    FIXED_VGA: {
        'framesize': sensor.VGA,
        'quality': 80,
        'delay_ms': 60,
    },
    b'H': {
        'framesize': sensor.VGA,
        'quality': 80,
        'delay_ms': 120,
    },
    b'L': {
        'framesize': sensor.QVGA,
        'quality': 75,
        'delay_ms': 30,
    },
}


def apply_mode(mode_byte):
    params = MODE_PARAMS[mode_byte]
    sensor.set_framesize(params['framesize'])
    for _ in range(WARMUP_FRAMES):
        sensor.snapshot()
    return params


def packet_mode(mode_byte):
    """Packet label for a capture mode: fixed VGA is a VGA frame, so it is 'H'."""
    return b'H' if mode_byte == FIXED_VGA else mode_byte


def encode_jpeg(img, quality):
    """Encode with the API the installed OpenMV firmware actually provides.

    OpenMV 4.5.9 removed ``Image.compressed``; ``Image.compress`` is the real
    call there. The older name is kept as a fallback so this file still runs on
    a board that has not been updated.
    """
    compress = getattr(img, 'compress', None)
    if callable(compress):
        return compress(quality=quality)
    return img.compressed(quality=quality)


def jpeg_payload(jpeg):
    """Raw bytes for the JPEG object returned by ``compress``/``compressed``."""
    buffer = getattr(jpeg, 'bytearray', None)
    if callable(buffer):
        return buffer()
    return bytes(jpeg)


def jpeg_size(jpeg):
    """Byte length without assuming a Python-sized buffer."""
    size = getattr(jpeg, 'size', None)
    if callable(size):
        return size()
    return len(jpeg_payload(jpeg))


def main():
    sensor.reset()
    sensor.set_pixformat(sensor.RGB565)
    current_mode = b'L'
    params = apply_mode(current_mode)
    sensor.skip_frames(time=1000)

    usb = USB_VCP()
    led = pyb.LED(2)

    while True:
        # Poll for latest 1-byte mode command without blocking capture.
        requested = None
        while usb.any():
            raw = usb.read(1)
            if raw in MODE_PARAMS:
                requested = raw
        if requested is not None and requested != current_mode:
            current_mode = requested
            params = apply_mode(current_mode)

        led.on()
        img = sensor.snapshot()
        jpeg = encode_jpeg(img, params['quality'])
        led.off()

        # Send header and payload separately: MicroPython's USB_VCP has send()
        # on this firmware and does not need one concatenated buffer.
        header = SYNC_MAGIC + packet_mode(current_mode) + struct.pack('<I', jpeg_size(jpeg))
        usb.send(header)
        usb.send(jpeg_payload(jpeg))
        time.sleep_ms(params['delay_ms'])


if __name__ == '__main__':
    main()
