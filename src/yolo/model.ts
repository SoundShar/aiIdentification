/**
 * YOLO 监考 — 模型与配置
 *
 * 负责：YOLOV_PERFORMANCE、模型 URL、主线程 detectVideo、YoloModelService
 * 不负责：告警业务、Worker 内推理
 *
 * 依赖：types.ts；YOLOV_PERFORMANCE 各字段说明见 docs/yolov-proctor.md
 */

import * as tf from '@tensorflow/tfjs'
import '@tensorflow/tfjs-backend-webgpu'
import * as faceApis from '@vladmandic/face-api'
import type { YoloDetectionFlags, YoloModelId, YoloModelOption } from './types'

// --- 模型元数据：public/models/{modelDir}/model.json ---

const getModelsBaseUrl = (): string => `${location.origin}/models`

/** localStorage 键：页面记住上次选择的 YoloModelId */
export const YOLO_MODEL_STORAGE_KEY = 'yolov_selected_model'

export const DEFAULT_YOLO_MODEL_ID: YoloModelId = 'yolo11'

export const YOLO_MODEL_OPTIONS: YoloModelOption[] = [
  { id: 'yolo26', label: 'YOLO26', modelDir: 'yolo26' },
  { id: 'yolo11', label: 'YOLO11', modelDir: 'yolo11' },
  { id: 'yolov8', label: 'YOLOv8', modelDir: 'yolov8' },
  { id: 'yolo12', label: 'YOLO12', modelDir: 'yolo12' },
  { id: 'yolov9s', label: 'YOLOv9s', modelDir: 'yolov9s' },
  { id: 'yolov9t', label: 'YOLOv9t', modelDir: 'yolov9t' },
  { id: 'yolo11s', label: 'YOLO11s', modelDir: 'yolo11s' }
]

export const isValidYoloModelId = (value: string | null): value is YoloModelId =>
  YOLO_MODEL_OPTIONS.some((item) => item.id === value)

export const getYoloModelOption = (modelId: YoloModelId): YoloModelOption => {
  const matched = YOLO_MODEL_OPTIONS.find((item) => item.id === modelId)
  return matched || YOLO_MODEL_OPTIONS.find((item) => item.id === DEFAULT_YOLO_MODEL_ID)!
}

/** COCO 80 类标签（与 YOLO 导出 class 索引一致） */
export const YOLO_COCO_LABELS = [
  'person',
  'bicycle',
  'car',
  'motorcycle',
  'airplane',
  'bus',
  'train',
  'truck',
  'boat',
  'traffic light',
  'fire hydrant',
  'stop sign',
  'parking meter',
  'bench',
  'bird',
  'cat',
  'dog',
  'horse',
  'sheep',
  'cow',
  'elephant',
  'bear',
  'zebra',
  'giraffe',
  'backpack',
  'umbrella',
  'handbag',
  'tie',
  'suitcase',
  'frisbee',
  'skis',
  'snowboard',
  'sports ball',
  'kite',
  'baseball bat',
  'baseball glove',
  'skateboard',
  'surfboard',
  'tennis racket',
  'bottle',
  'wine glass',
  'cup',
  'fork',
  'knife',
  'spoon',
  'bowl',
  'banana',
  'apple',
  'sandwich',
  'orange',
  'broccoli',
  'carrot',
  'hot dog',
  'pizza',
  'donut',
  'cake',
  'chair',
  'couch',
  'potted plant',
  'bed',
  'dining table',
  'toilet',
  'tv',
  'laptop',
  'mouse',
  'remote',
  'keyboard',
  'cell phone',
  'microwave',
  'oven',
  'toaster',
  'sink',
  'refrigerator',
  'book',
  'clock',
  'vase',
  'scissors',
  'teddy bear',
  'hair drier',
  'toothbrush'
] as const

/**
 * 监考页性能与调度默认值。
 * 调参说明见 docs/yolov-proctor.md「性能配置」；此处仅标注用途，不重复表格。
 */
export const YOLOV_PERFORMANCE = {
  // --- 画布与 TRTC 绘制 ---
  /** 预览/推理画布宽（px） */
  aiCanvasWidth: 1280,
  /** 预览/推理画布高（px） */
  aiCanvasHeight: 720,
  /** 仅绘制 TRTC 画面时的帧率上限，与 AI 检测间隔无关 */
  drawFps: 6,

  // --- 检测调度（yolov.vue detectFrame 循环）---
  /** 上一帧检测结束后再发起下一帧的间隔（ms），默认约 1.5 秒一次 */
  detectIntervalMs: 1500,
  /** 页面单帧 detectFrame 最长等待（ms），超时则记 ERROR 并继续调度 */
  detectTimeoutMs: 2500,
  /** reportDataList 最大条数，超出则 shift 最旧 */
  reportDataMaxEntries: 20,
  /** 是否在页面日志打印每帧 detection_result */
  enableDetectUiLog: true,

  // --- YOLO 推理 ---
  /** YOLO 正方形输入边长（主线程 detectVideo / Worker init） */
  yoloInputSize: 640,
  /** NMS 最大保留框数 */
  nmsMaxBoxes: 100,
  /** 送入模型的 inferenceCanvas 最大宽（等比缩放） */
  inferenceSourceMaxWidth: 640,
  /** 进房 warmup 是否用真实 inferenceCanvas 而非 dummy tensor */
  warmupUseInferenceCanvas: true,
  /** warmup 完成后额外 await tf.nextFrame 次数，利于 GPU 管线稳定 */
  warmupSliceCount: 3,

  // --- 上报快照（changeTest / 行为上报）---
  /** 快照 JPEG 质量 0–1 */
  snapshotJpegQuality: 0.5,
  /** 快照最大宽（px），高等比缩放 */
  snapshotMaxWidth: 320,

  // --- 围栏与人脸（face-api / 越界）---
  /** 围栏宽占画布比例（rangeTestPC） */
  fenceWidthRatio: 0.8,
  /** 围栏高占画布比例 */
  fenceHeightRatio: 0.8,
  /** face-api 检测器：Tiny 轻量 / SSD 更重更准 */
  faceDetectorType: 'Tiny' as 'Tiny' | 'SSD',
  /** 人脸检测置信阈值 */
  faceScoreThreshold: 0.2,
  /** TinyFaceDetector 的 inputSize */
  faceInputSize: 224,

  // --- object / portrait 分 phase（engine.detectFrame auto）---
  /** true：YOLO 与 portrait 分 tick；false：每 tick detect-full */
  staggerYoloAndFace: true,
  /** 进房后仅跑 object 的时长（ms），期内 portrait 为 boot-yolo-only */
  bootYoloOnlyDurationMs: 15000,
  /** 每累计 N 次 object 成功后才进入 portrait 相位（0 表示每次都跑） */
  faceDetectEveryYoloCycles: 3,
  /** 每 N 次 portrait 才对 Worker/主线程跑换人 descriptor（降频） */
  changeFaceDetectEveryPortraitCycles: 2,

  // --- Recognition Worker（public/worker.js）---
  /** 是否优先用 Worker 跑识别（失败可降级主线程） */
  useRecognitionWorker: true,
  /** Worker 脚本 URL（相对页面根路径） */
  recognitionWorkerScriptUrl: './worker.js',
  /** Worker init / 单次 postMessage 超时（ms） */
  recognitionWorkerTimeoutMs: 8000,
  /** 连续失败达此次数则永久停用 Worker 直至重建引擎 */
  recognitionWorkerMaxFailures: 2
}

/** 将 detectVideo 输出的 COCO 类名列表映射为监考用 YoloDetectionFlags */
export const yoloNamesToFlags = (names: string[]): YoloDetectionFlags => {
  const personNumber = names.filter((item) => item === 'person').length
  return {
    not_person: personNumber < 1,
    multi_person: personNumber > 1,
    has_book: names.includes('book'),
    has_phone: names.includes('cell phone') || names.includes('remote')
  }
}

const numClass = YOLO_COCO_LABELS.length

// --- 主线程 YOLO 推理（Worker 降级、warmup）---

/** 可作为 detectVideo 输入的 DOM 源 */
export type YoloDetectSource = HTMLVideoElement | HTMLCanvasElement | HTMLImageElement

export interface YoloDetectOptions {
  inputSize?: number
  nmsMaxBoxes?: number
}

/** letterbox 填充并缩放到 modelWidth×modelHeight，返回 [tensor, xRatio, yRatio] */
const preprocess = (
  source: YoloDetectSource,
  modelWidth: number,
  modelHeight: number
): [tf.Tensor4D, number, number] => {
  let xRatio = 1
  let yRatio = 1

  const input = tf.tidy(() => {
    const img = tf.browser.fromPixels(source)
    const [h, w] = img.shape.slice(0, 2)
    const maxSize = Math.max(w, h)
    const imgPadded = img.pad([
      [0, maxSize - h],
      [0, maxSize - w],
      [0, 0]
    ])
    xRatio = maxSize / w
    yRatio = maxSize / h
    return tf.image
      .resizeBilinear(imgPadded as tf.Tensor3D, [modelWidth, modelHeight])
      .div(255.0)
      .expandDims(0) as tf.Tensor4D
  })

  return [input, xRatio, yRatio]
}

/** NMS 后按类阈值过滤，手机/遥控器与书单独用 0.2 阈值 */
const renderBoxes = (
  classThreshold: number,
  boxesData: Float32Array | Int32Array | Uint8Array,
  scoresData: Float32Array | Int32Array | Uint8Array,
  classesData: Float32Array | Int32Array | Uint8Array
): string[] => {
  const klasses: string[] = []
  for (let index = 0; index < scoresData.length; index += 1) {
    const labelName = YOLO_COCO_LABELS[classesData[index] as number]
    if (['remote', 'cell phone'].includes(labelName) && scoresData[index] > 0.2) {
      klasses.push(labelName)
    } else if (['book'].includes(labelName) && scoresData[index] > 0.2) {
      klasses.push(labelName)
    } else if (scoresData[index] > classThreshold) {
      klasses.push(labelName)
    }
  }
  return klasses
}

/** 对单帧执行 YOLO GraphModel 推理，返回命中的 COCO 类名列表 */
export const detectVideo = (
  source: YoloDetectSource,
  model: tf.GraphModel,
  onError?: (error: unknown) => void,
  options?: YoloDetectOptions
): Promise<string[]> => {
  return new Promise(async (resolve) => {
    try {
      const modelWidth = options?.inputSize ?? YOLOV_PERFORMANCE.yoloInputSize
      const modelHeight = modelWidth
      const nmsMaxBoxes = options?.nmsMaxBoxes ?? YOLOV_PERFORMANCE.nmsMaxBoxes

      tf.engine().startScope()
      const [input, ,] = preprocess(source, modelWidth, modelHeight)
      const res = model.execute(input) as tf.Tensor
      const transRes = res.transpose([0, 2, 1])
      const boxes = tf.tidy(() => {
        const w = transRes.slice([0, 0, 2], [-1, -1, 1])
        const h = transRes.slice([0, 0, 3], [-1, -1, 1])
        const x1 = tf.sub(transRes.slice([0, 0, 0], [-1, -1, 1]), tf.div(w, 2))
        const y1 = tf.sub(transRes.slice([0, 0, 1], [-1, -1, 1]), tf.div(h, 2))
        return tf
          .concat([y1, x1, tf.add(y1, h), tf.add(x1, w)], 2)
          .squeeze()
      })

      const [scores, classes] = tf.tidy(() => {
        const rawScores = transRes.slice([0, 0, 4], [-1, -1, numClass]).squeeze([0])
        return [rawScores.max(1), rawScores.argMax(1)]
      })

      const nms = await tf.image.nonMaxSuppressionAsync(
        boxes as tf.Tensor2D,
        scores as tf.Tensor1D,
        nmsMaxBoxes,
        0.45,
        0.2
      )
      const [boxesData, scoresData, classesData] = await Promise.all([
        boxes.gather(nms, 0).data(),
        scores.gather(nms, 0).data(),
        classes.gather(nms, 0).data()
      ])
      const names = renderBoxes(0.2, boxesData, scoresData, classesData)
      tf.dispose([res, transRes, boxes, scores, classes, nms, input])
      tf.engine().endScope()
      resolve(names)
    } catch (error) {
      tf.engine().endScope()
      onError?.(error)
      resolve([])
    }
  })
}

/** 加载模型后预热 GPU 图；可传入 inferenceCanvas 做真数据 warmup */
export const warmupYoloGraphModel = async (
  model: tf.GraphModel,
  source?: HTMLCanvasElement
): Promise<void> => {
  if (source) {
    await detectVideo(source, model)
    for (let sliceIndex = 0; sliceIndex < YOLOV_PERFORMANCE.warmupSliceCount; sliceIndex += 1) {
      await tf.nextFrame()
    }
    return
  }

  const inputShape = model.inputs[0].shape || [1, 640, 640, 3]
  const dummyInput = tf.ones(inputShape)
  const warmupResults = model.execute(dummyInput)
  const tensors = Array.isArray(warmupResults) ? warmupResults : [warmupResults]
  tf.dispose([...tensors, dummyInput])
}

// --- YoloModelService：WebGPU + GraphModel + face-api 权重 ---

/** 全局只 init 一次 WebGPU，避免并发 setBackend */
let backendReadyPromise: Promise<void> | null = null
/** face-api 四网权重是否已 loadFromUri */
let faceModelsReady = false

/** Worker init 与页面切换模型时使用的 model.json 绝对 URL */
export const getYoloModelUrl = (modelId: YoloModelId): string => {
  const modelOption = getYoloModelOption(modelId)
  return `${getModelsBaseUrl()}/${modelOption.modelDir}/model.json`
}

/** 主线程与 YoloModelService 共用：必须 webgpu，否则抛错供引擎关闭检测 */
export const initWebGpuBackend = async (): Promise<void> => {
  if (backendReadyPromise) {
    return backendReadyPromise
  }

  backendReadyPromise = (async () => {
    await tf.setBackend('webgpu')
    await tf.ready()
    const backend = tf.getBackend()
    if (backend !== 'webgpu') {
      throw new Error(`WebGPU 后端初始化失败，当前后端: ${backend}`)
    }
  })()

  return backendReadyPromise
}

export const getSelectedModelId = (): YoloModelId => {
  try {
    const stored = localStorage.getItem(YOLO_MODEL_STORAGE_KEY)
    if (stored && isValidYoloModelId(stored)) {
      return stored
    }
  } catch (error) {
    console.warn('[yolo-model] read storage failed', error)
  }
  return DEFAULT_YOLO_MODEL_ID
}

export const setSelectedModelId = (modelId: YoloModelId): void => {
  localStorage.setItem(YOLO_MODEL_STORAGE_KEY, modelId)
}

/**
 * 主线程 YOLO GraphModel + face-api 权重加载。
 * Worker 模式下页面 bootstrap 可不预加载；Worker 失败后由引擎 loadMainThreadModels 使用。
 */
export class YoloModelService {
  private yoloModel: tf.GraphModel | null = null
  private loadedModelId: YoloModelId | null = null
  /** 同 modelId 并发 loadModel 时复用同一 Promise */
  private loadingPromise: Promise<tf.GraphModel> | null = null

  get currentModelId(): YoloModelId | null {
    return this.loadedModelId
  }

  get model(): tf.GraphModel | null {
    return this.yoloModel
  }

  async ensureFaceModels(): Promise<void> {
    if (faceModelsReady) return
    await initWebGpuBackend()
    const baseUrl = `${getModelsBaseUrl()}/face-api`
    await Promise.all([
      faceApis.nets.faceRecognitionNet.loadFromUri(baseUrl),
      faceApis.nets.faceLandmark68Net.loadFromUri(baseUrl),
      faceApis.nets.ssdMobilenetv1.loadFromUri(baseUrl),
      faceApis.nets.tinyFaceDetector.loadFromUri(baseUrl)
    ])
    faceModelsReady = true
  }

  async loadModel(
    modelId: YoloModelId,
    options?: { fallbackModelId?: YoloModelId; onLog?: (message: string) => void }
  ): Promise<tf.GraphModel> {
    if (this.loadingPromise && this.loadedModelId === modelId) {
      return this.loadingPromise
    }

    const fallbackModelId = options?.fallbackModelId || DEFAULT_YOLO_MODEL_ID
    const runLoad = async (targetId: YoloModelId): Promise<tf.GraphModel> => {
      await initWebGpuBackend()
      const modelOption = getYoloModelOption(targetId)
      const modelUrl = `${getModelsBaseUrl()}/${modelOption.modelDir}/model.json`
      options?.onLog?.(`加载 YOLO 模型: ${modelOption.label} (${modelUrl})`)
      return tf.loadGraphModel(modelUrl)
    }

    this.loadingPromise = (async () => {
      try {
        if (this.yoloModel) {
          this.yoloModel.dispose()
          this.yoloModel = null
          this.loadedModelId = null
        }

        const graphModel = await runLoad(modelId)
        this.yoloModel = graphModel
        this.loadedModelId = modelId
        setSelectedModelId(modelId)
        return graphModel
      } catch (error) {
        if (modelId !== fallbackModelId) {
          options?.onLog?.(
            `模型 ${modelId} 加载失败，回退到 ${fallbackModelId}: ${(error as Error).message}`
          )
          const fallbackModel = await runLoad(fallbackModelId)
          this.yoloModel = fallbackModel
          this.loadedModelId = fallbackModelId
          setSelectedModelId(fallbackModelId)
          return fallbackModel
        }
        throw error
      } finally {
        this.loadingPromise = null
      }
    })()

    return this.loadingPromise
  }

  dispose(): void {
    if (this.yoloModel) {
      this.yoloModel.dispose()
      this.yoloModel = null
      this.loadedModelId = null
    }
  }
}

export { faceApis }
