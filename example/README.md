# mediapipe_face_mesh

`example` for the `mediapipe_face_mesh` plugin.

## Linux

The USB camera source opens the camera's `/dev/bus/usb` node, so the user
needs read-write access to it. Add a udev rule with the vendor and product ids
from `lsusb`:

```sh
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="xxxx", ATTRS{idProduct}=="xxxx", MODE="0666"' \
  | sudo tee /etc/udev/rules.d/99-uvc.rules
sudo udevadm control --reload-rules
```

Then reconnect the camera.
