/**
 * AI 监考 — 类型定义
 *
 * 负责：DTO、Worker 消息协议、页面与引擎交互的入参/出参
 * 不负责：中文文案与上报 code（见 meta.ts）、推理实现（见 model.ts / engine/）
 */

/** 八种告警配置键；与 FrameTestParams、messageStatus 属性同名 */
export type DetectionFieldKey =
  | 'rangeTestPC'
  | 'lowerHeadPC'
  | 'turnheadPC'
  | 'findPhonePC'
  | 'findBookPC'
  | 'multiplePersonPC'
  | 'nobodyPC'
  | 'changePersonPC'

/** 单条告警阈值配置 */
export interface DetectionParameter {
  /** 触发上报后的冷却帧数 */
  range: number
  /** 连续命中多少次才上报 */
  check: number
  /** 是否启用该条检测 */
  switch: boolean
  prompt: string
  rangeTime: number
  checkTime: number
  code: number
  timeStamp: number
}

export type DetectionDataMap = Record<DetectionFieldKey, DetectionParameter>

/** 单帧推理布尔结果；与告警键映射见 meta.DETECTION_RESULT_TO_FIELD */
export interface DetectionResultFlags {
  not_person: boolean
  multi_person: boolean
  has_book: boolean
  has_phone: boolean
  has_pitch: boolean
  has_yaw: boolean
  has_change_face: boolean
  has_out_bounds: boolean
}

/** changeTest 入参：各告警字段 true 表示本帧命中 */
export interface FrameTestParams {
  base64: string
  timeStamp: number
  nobodyPC: boolean
  multiplePersonPC: boolean
  findBookPC: boolean
  findPhonePC: boolean
  lowerHeadPC: boolean
  turnheadPC: boolean
  changePersonPC: boolean
  rangeTestPC: boolean
}

export interface InitializeParams {
  master_face_base64?: string
  master_face_url?: string
  ai_config?: TimeCheckValues<string>
}

export type DetectPhase = 'yolo' | 'face' | 'full'

export interface SetBase64Params {
  image_data: string
  out_bounds_bbox?: number[]
  phase?: DetectPhase
}

export interface SetBase64Response {
  success: boolean
  detection_result?: DetectionResultFlags
  testParams?: FrameTestParams
}

export interface BehaviorReportItem {
  base64: string
  timeStamp: number
  code: number
}

export interface YksAiMessageListItem {
  type: DetectionFieldKey
  label: string
}

/** 允许人脸活动的矩形区域（越界 → rangeTestPC） */
export interface FenceRect {
  x: number
  y: number
  width: number
  height: number
}

export interface VideoInferenceContext {
  video: HTMLVideoElement
  inferenceCanvas: HTMLCanvasElement
  canvasWidth: number
  canvasHeight: number
  fence: FenceRect
}

export type TimeCheckValues<T> = Record<DetectionFieldKey, T>

export interface YoloDetectionFlags {
  not_person: boolean
  multi_person: boolean
  has_book: boolean
  has_phone: boolean
}

export type YoloModelId =
  | 'yolo26'
  | 'yolo11'
  | 'yolov8'
  | 'yolo12'
  | 'yolov9s'
  | 'yolov9t'
  | 'yolo11s'

export interface YoloModelOption {
  id: YoloModelId
  label: string
  modelDir: string
  isPlaceholder?: boolean
}

export const PROCTOR_WORKER_BUSY = 'PROCTOR_WORKER_BUSY'

export type RecognitionWorkerRequestType =
  | 'init'
  | 'set-master-face'
  | 'detect-object'
  | 'detect-portrait'
  | 'detect-full'
  | 'dispose'

export type RecognitionDetectPhase = 'object' | 'portrait' | 'full'

export interface RecognitionWorkerInitPayload {
  type: 'init'
  requestId: number
  modelUrl: string
  inputSize: number
  nmsMaxBoxes: number
  faceModelsBaseUrl: string
  faceApiScriptUrl?: string
  faceDetectorType: 'Tiny' | 'SSD'
  faceScoreThreshold: number
  faceInputSize: number
}

export interface RecognitionWorkerSetMasterFacePayload {
  type: 'set-master-face'
  requestId: number
  clear?: boolean
  descriptor?: number[]
  imageBase64?: string
}

export interface RecognitionWorkerDetectObjectPayload {
  type: 'detect-object'
  requestId: number
  bitmap: ImageBitmap
}

export interface RecognitionWorkerDetectPortraitPayload {
  type: 'detect-portrait'
  requestId: number
  bitmap: ImageBitmap
  lastYoloFlags: YoloDetectionFlags
  fence: FenceRect
  canvasWidth: number
  canvasHeight: number
  enableChangeFace: boolean
  runChangeFaceDescriptor: boolean
}

export interface RecognitionWorkerDetectFullPayload {
  type: 'detect-full'
  requestId: number
  bitmap: ImageBitmap
  fence: FenceRect
  canvasWidth: number
  canvasHeight: number
  enableChangeFace: boolean
  runChangeFaceDescriptor: boolean
}

export interface RecognitionWorkerDisposePayload {
  type: 'dispose'
}

export type RecognitionWorkerInboundPayload =
  | RecognitionWorkerInitPayload
  | RecognitionWorkerSetMasterFacePayload
  | RecognitionWorkerDetectObjectPayload
  | RecognitionWorkerDetectPortraitPayload
  | RecognitionWorkerDetectFullPayload
  | RecognitionWorkerDisposePayload

export interface RecognitionWorkerInitDoneMessage {
  type: 'init-done'
  requestId: number
}

export interface RecognitionWorkerInitErrorMessage {
  type: 'init-error'
  requestId: number
  message: string
}

export interface RecognitionWorkerSetMasterFaceDoneMessage {
  type: 'set-master-face-done'
  requestId: number
  success: boolean
  error?: string
}

export interface RecognitionWorkerDetectResultMessage {
  type: 'detect-result'
  requestId: number
  success: boolean
  phase: RecognitionDetectPhase
  detection_result?: DetectionResultFlags
  yolo_flags?: YoloDetectionFlags
  error?: string
}

export type RecognitionWorkerOutboundMessage =
  | RecognitionWorkerInitDoneMessage
  | RecognitionWorkerInitErrorMessage
  | RecognitionWorkerSetMasterFaceDoneMessage
  | RecognitionWorkerDetectResultMessage

export type ProctorDetectFrameMode = 'auto' | 'object' | 'portrait'

export type ProctorDetectSkipReason = 'disabled' | 'busy' | 'schedule' | 'boot-yolo-only'

export interface ProctorEngineInitOptions {
  modelId: YoloModelId
  fence: FenceRect
  canvasWidth: number
  canvasHeight: number
  video: HTMLVideoElement
  inferenceCanvas: HTMLCanvasElement
  aiConfig?: TimeCheckValues<string>
  masterFace?: string | null
}

export interface ProctorDetectFrameInput {
  bitmap: ImageBitmap
  imageData: string
  mode?: ProctorDetectFrameMode
}

export interface ProctorDetectFrameResult {
  success: boolean
  phase: 'object' | 'portrait' | 'skipped'
  skipReason?: ProctorDetectSkipReason
  detection_result?: DetectionResultFlags
  testParams?: FrameTestParams
}
