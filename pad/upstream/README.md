# Third-party weights in this folder

These files are **not** ours. They are kept here so the liveness path can be reproduced
offline; every file below keeps its upstream licence, and the Apache-2.0 licence of this
repository does **not** extend to them.

| file | source | licence |
|---|---|---|
| `anti-spoof-mn3.onnx` | kprokofi/light-weight-face-anti-spoofing (snapshot "anti-spoof-mn3.onnx", Oct 2020) | MIT |
| `facenox-minifasnetv2se.onnx` | facenox face anti-spoofing, MiniFASNetV2-SE `best_model.onnx` (second liveness model, fused with MN3 by min) | Apache-2.0 |
| `Widerface-RetinaFace.caffemodel`, `deploy.prototxt` | RetinaFace (Deng et al., CVPR 2020) reference weights | MIT (research weights; check the upstream repo before redistribution) |
| `minifasnet_v1se_*`, `minifasnet_v2_*` | MiniVision Silent-Face-Anti-Spoofing | **non-functional as open weights** - see the dead-end note in `pad.py`; kept only as a record |

`image_F1.jpg`, `image_T1.jpg` are the upstream sample images used to prove the dead end
above; they are not part of the runtime path.

If you redistribute this repository, check each upstream licence first - the Apache-2.0
grant covers our own code only.
