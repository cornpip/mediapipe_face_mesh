# mediapipe_face_mesh

`example` for the `mediapipe_face_mesh` plugin.

## Linux

The plugin supports Linux arm64 only, with glibc 2.34 or newer and the
libstdc++ of GCC 12 or newer. See the platform table in the
[plugin README](../README.md). On other architectures the build stops.

The USB camera source opens the camera's `/dev/bus/usb` node, so the user
needs read-write access to it. Add a udev rule with the vendor and product ids
from `lsusb`:

```sh
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="xxxx", ATTRS{idProduct}=="xxxx", MODE="0666"' \
  | sudo tee /etc/udev/rules.d/99-uvc.rules
sudo udevadm control --reload-rules
```

Then reconnect the camera.
