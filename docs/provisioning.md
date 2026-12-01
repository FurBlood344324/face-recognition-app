# Provisioning a batch: one image, many boxes

An image is baked once and written to every box, so it cannot carry per-device identity:
hostname, camera credentials, thresholds, the active zone. Those differ per door. This is the
step that turns "the image" into "this box" — once, at first boot.

Everything here is an operator tool on the box; nothing about it is needed for a single
install.

## What travels where

| Layer | Carried by | Written when |
|---|---|---|
| code, models, wheels, scripts | the `.run` package | install |
| per-device identity (hostname, cameras, thresholds, zone) | a JSON file on a USB stick | first boot |
| faces (gallery) | the box itself | operator enrols from the page |

The image is identical on every box. The identity file is not: it is named after the board's
serial number, so one stick provisions a whole batch — each box picks its own file and ignores
the rest.

## The identity file

```json
{
  "serial": "1420122042157",
  "device":   {"hostname": "kapi-01"},
  "config":   {"recognition": {"threshold": 0.47}, "service": {"threads": 6}},
  "sources":  {
    "kapi1":   {"url": "rtsp://192.168.1.88:554/", "user": "admin", "password": "...", "role": "recognition"},
    "kayit1":  {"url": "rtsp://192.168.1.89:554/", "user": "admin", "password": "...", "role": "recorder"}
  },
  "zone": [[310, 120], [980, 120], [980, 700], [310, 700]]
}
```

Every key is optional. `serial` is checked against the board; a mismatch is refused, so a
mixed-up stick cannot configure the wrong door.

- **config** is deep-merged into `config.json`: only what differs from the image default needs
  to be in the file, and the rest survives.
- **sources** replaces `sources.json` as a whole (a partial camera list is never correct) and is
  written `0600`. Its values are never printed.
- **zone** replaces `zone.json`. A bare list of points is accepted as well as `{"points": [...]}`.

## On the box

```bash
# which serial is this box?
sudo face-recognition-app-firstboot.sh --serial

# show what an identity file would change, write nothing
sudo face-recognition-app-firstboot.sh --identity kapi01.json --dry-run

# apply it
sudo face-recognition-app-firstboot.sh --identity kapi01.json
```

With no `--identity`, the script looks for `<serial>.json` (or a shared `device.json`) under
`/media/*/*/face-recognition`, `/run/media/*/*/face-recognition` and `/mnt/*/face-recognition`.
That is the factory path: write the stick, boot the box, done.

`<prefix>/.provisioned` records what ran, when, and from which file name — never a secret. A
provisioned box is a no-op on the next run; delete the marker and reboot to run it again. The
marker survives an upgrade (`install.sh` keeps it), because an upgrade must not make a
configured box forget that it was configured.

## Arming it for a fleet

A single door does not want a unit waiting on a USB stick, so the unit is only enabled when the
package was built for a batch:

```bash
./build_appliance.sh --with-wheels --with-engines --provision
```

`--provision` enables `face-recognition-app-firstboot.service` (a `oneshot` that runs after
`multi-user.target`). Without the flag the script is still installed and can be run by hand.

A box that finds no identity file is **not** bricked and does not stop: it keeps the image
defaults, the unit reports failure (`systemctl --failed`), and the line notices. The other
choice — halting the boot — would take the door down over a missing stick.

## What this is not

- **Not flashing.** Writing the image to the board is NVIDIA's path (`flash.sh`,
  `l4t_initrd_flash.sh`, `massflash`), done on a flash host with the L4T BSP. This step starts
  where that ends: the box is up, the app is installed, the box needs its identity.
- **Not enrollment.** Faces are enrolled on each box from the page; by contract biometric
  templates stay on the box they were captured on.
- **Not OTA.** Updating the code on a live box is `sudo ./<new>.run` — the installer is
  idempotent and leaves identity, cameras, gallery, zone and metrics alone.

## Related

- `docs/setup.md` — what the base image has to provide (JetPack, TensorRT, GStreamer, OpenCV).
- `deploy/install.sh` — steps 1–10; the provisioning step is 8.
- `provision/firstboot.sh` — the script; `provision/test_firstboot.py` — its tests.
