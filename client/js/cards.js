// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * The card registry: one entry per uniface capability.
 *
 * This file is the only place a card's model, inputs and printed rows are
 * declared. A card whose weight is not in `models/` stays out of the page and
 * says so, rather than failing at click time.
 */

/** Group order on the page, and the heading each group prints. */
export const GROUP_ORDER = [
  ['detection', 'Detection'],
  ['recognition', 'Recognition'],
  ['landmarks', 'Landmarks'],
  ['geometry', 'Gaze and head pose'],
  ['segmentation', 'Parsing, segmentation, matting'],
  ['attributes', 'Attributes'],
  ['privacy', 'Privacy'],
  ['streams', 'Streams and stores'],
];

/**
 * Model files, once each, with the byte count the page shows while fetching.
 * Two cards share one file on purpose: the shelf keys on the weight, so
 * `detect_scrfd` and `track` share a session.
 */
export const MODELS = {
  retinaface_mnet_v2: { file: 'retinaface_mnet_v2.onnx', bytes: 12506811, label: 'RetinaFace mnet v2' },
  scrfd_10g: { file: 'scrfd_10g.onnx', bytes: 16923827, label: 'SCRFD 10G' },
  arcface_mnet: { file: 'arcface_mnet.onnx', bytes: 13616099, label: 'ArcFace mnet' },
  age_gender: { file: 'age_gender.onnx', bytes: 1322532, label: 'AgeGender' },
  face_mesh: { file: 'face_mesh.onnx', bytes: 2466068, label: 'Face Mesh 468' },
  headpose_resnet18: { file: 'headpose_resnet18.onnx', bytes: 44714860, label: 'HeadPose ResNet18' },
  face_attrib_net: { file: 'face_attrib_net.onnx', bytes: 43296036, label: 'FaceAttribNet' },
  minifasnet_v2: { file: 'minifasnet_v2.onnx', bytes: 1743581, label: 'MiniFASNet V2' },
  ediffiqa_t: { file: 'ediffiqa_t.onnx', bytes: 6901979, label: 'eDifFIQA-T' },
  '2d_106': { file: '2d_106.onnx', bytes: 5030888, label: '2d106det' },
  pipnet_r18_wflw_98: { file: 'pipnet_r18_wflw_98.onnx', bytes: 49322829, label: 'PIPNet WFLW 98' },
  edgeface_xxs: { file: 'edgeface_xxs.onnx', bytes: 5133128, label: 'EdgeFace XXS' },
  affecnet7: { file: 'affecnet7.onnx', bytes: 16736003, label: 'AffectNet-7 (ONNX)' },
};

/**
 * Every card. `stage` is the build stage it landed in: 1 is live now, 2 and 3
 * arrive next. `status` 'planned' keeps the card on the page with its reason
 * instead of pretending it works.
 */
export const CARDS = [
  {
    id: 'detect_retinaface',
    title: 'Detection · RetinaFace',
    group: 'detection',
    stage: 1,
    unifaceClass: 'RetinaFace',
    models: ['retinaface_mnet_v2'],
    status: 'ready',
  },
  {
    id: 'recognize',
    title: 'Recognition · ArcFace mnet (512-d)',
    group: 'recognition',
    stage: 1,
    unifaceClass: 'ArcFace',
    models: ['scrfd_10g', 'arcface_mnet'],
    status: 'ready',
  },
  {
    id: 'age_gender',
    title: 'Age and gender · MiVOLO-style head',
    group: 'attributes',
    stage: 1,
    unifaceClass: 'AgeGender',
    models: ['scrfd_10g', 'age_gender'],
    status: 'ready',
  },
  {
    id: 'detect_scrfd',
    title: 'Detection · SCRFD 10G',
    group: 'detection',
    stage: 2,
    unifaceClass: 'SCRFD',
    models: ['retinaface_mnet_v2', 'scrfd_10g'],
    status: 'ready',
  },
  {
    id: 'landmarks_facemesh',
    title: 'Landmarks · FaceMesh (468 pts)',
    group: 'landmarks',
    stage: 2,
    unifaceClass: 'FaceMesh',
    models: ['scrfd_10g', 'face_mesh'],
    status: 'ready',
  },
  {
    id: 'gaze',
    title: 'Gaze · MobileGaze',
    group: 'geometry',
    stage: 2,
    unifaceClass: 'MobileGaze',
    models: [],
    status: 'planned',
    note: 'stage 2',
  },
  {
    id: 'headpose',
    title: 'Head pose · ResNet18',
    group: 'geometry',
    stage: 2,
    unifaceClass: 'HeadPose',
    models: ['scrfd_10g', 'headpose_resnet18'],
    status: 'ready',
  },
  {
    id: 'face_state',
    title: 'Face state · FaceAttribNet',
    group: 'attributes',
    stage: 2,
    unifaceClass: 'FaceAttribNet',
    models: ['scrfd_10g', 'face_attrib_net'],
    status: 'ready',
  },
  {
    id: 'anonymize',
    title: 'Privacy · anonymise every face',
    group: 'privacy',
    stage: 2,
    unifaceClass: 'BlurFace',
    models: ['retinaface_mnet_v2'],
    status: 'ready',
  },
  {
    id: 'parse',
    title: 'Parsing · BiSeNet ResNet18',
    group: 'segmentation',
    stage: 3,
    unifaceClass: 'BiSeNet',
    models: [],
    status: 'planned',
    note: 'stage 3',
  },
  {
    id: 'xseg',
    title: 'XSeg · face-region mask',
    group: 'segmentation',
    stage: 3,
    unifaceClass: 'XSeg',
    models: [],
    status: 'planned',
    note: 'stage 3',
  },
  {
    id: 'matte',
    title: 'Matting · MODNet',
    group: 'segmentation',
    stage: 3,
    unifaceClass: 'MODNet',
    models: [],
    status: 'planned',
    note: 'stage 3',
  },
  {
    id: 'landmarks_106',
    title: 'Landmarks · 2d106det (106 pts)',
    group: 'landmarks',
    stage: 2,
    unifaceClass: 'Landmark106',
    models: ['scrfd_10g', '2d_106'],
    status: 'ready',
  },
  {
    id: 'landmarks_pipnet98',
    title: 'Landmarks · PIPNet WFLW 98',
    group: 'landmarks',
    stage: 2,
    unifaceClass: 'PIPNet',
    models: ['scrfd_10g', 'pipnet_r18_wflw_98'],
    status: 'ready',
  },
  {
    id: 'emotion',
    title: 'Emotion · DDAMFN AffectNet-7',
    group: 'attributes',
    stage: 2,
    unifaceClass: 'Emotion',
    models: ['scrfd_10g', 'affecnet7'],
    status: 'ready',
  },
  {
    id: 'spoofing',
    title: 'Anti-spoofing · MiniFASNet V2',
    group: 'attributes',
    stage: 2,
    unifaceClass: 'MiniFASNet',
    models: ['scrfd_10g', 'minifasnet_v2'],
    status: 'ready',
  },
  {
    id: 'quality',
    title: 'Quality · eDifFIQA-T',
    group: 'attributes',
    stage: 2,
    unifaceClass: 'EDifFIQA',
    models: ['scrfd_10g', 'ediffiqa_t'],
    status: 'ready',
  },
  {
    id: 'verify_edgeface',
    title: 'Recognition · EdgeFace XXS',
    group: 'recognition',
    stage: 2,
    unifaceClass: 'EdgeFace',
    models: ['scrfd_10g', 'edgeface_xxs'],
    status: 'ready',
  },
  {
    id: 'track',
    title: 'Tracking · BYTETracker',
    group: 'streams',
    stage: 3,
    unifaceClass: 'BYTETracker',
    models: ['scrfd_10g'],
    status: 'planned',
    note: 'stage 3 (JS tracker)',
  },
  {
    id: 'vectors',
    title: 'Vectors · session embedding store',
    group: 'streams',
    stage: 3,
    unifaceClass: 'FAISS',
    models: ['scrfd_10g', 'arcface_mnet'],
    status: 'planned',
    note: 'stage 3 (JS cosine index)',
  },
];

/** Cards the page can run today. */
export function readyCards() {
  return CARDS.filter((card) => card.status === 'ready');
}
