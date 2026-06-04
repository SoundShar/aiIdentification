/**
 * 主线程推理：YOLO + face-api（Worker 不可用时的降级路径）
 */

import * as tf from '@tensorflow/tfjs'
import {
  detectVideo,
  faceApis,
  YOLOV_PERFORMANCE,
  yoloNamesToFlags,
  YoloModelService
} from '../model'
import type {
  DetectionDataMap,
  DetectionResultFlags,
  FenceRect,
  VideoInferenceContext,
  YoloDetectionFlags
} from '../types'

const FACE_USER_NAME = 'AI模型识别专用名'

type InferenceRunnerOptions = {
  yoloModelService: YoloModelService
  detectionConfig: DetectionDataMap
  onYoloError?: (message: string) => void
}

const emptyDetectionFlags = (): DetectionResultFlags => ({
  not_person: false,
  multi_person: false,
  has_book: false,
  has_phone: false,
  has_pitch: false,
  has_yaw: false,
  has_change_face: false,
  has_out_bounds: false
})

export class LocalInferenceRunner {
  private yoloModelService: YoloModelService
  private detectionConfig: DetectionDataMap
  private onYoloError?: (message: string) => void

  private facesList: faceApis.LabeledFaceDescriptors[] = []
  private faceMatcherCached: faceApis.FaceMatcher | null = null
  private faceMatcherListRef: faceApis.LabeledFaceDescriptors[] | null = null
  private userName = FACE_USER_NAME
  private masterFaceDataUrl: string | null = null

  private selectedValue: [string, number, number] = [
    YOLOV_PERFORMANCE.faceDetectorType,
    YOLOV_PERFORMANCE.faceScoreThreshold,
    YOLOV_PERFORMANCE.faceInputSize
  ]

  private detectionsAngle: any = null
  private isNoBody = false
  private isMultipleNoBody = false
  private isRangeBody = false
  private isAngleBody = false
  private isPerson = false
  private videoContext: VideoInferenceContext | null = null

  constructor(options: InferenceRunnerOptions) {
    this.yoloModelService = options.yoloModelService
    this.detectionConfig = options.detectionConfig
    this.onYoloError = options.onYoloError
  }

  setDetectionConfig(config: DetectionDataMap): void {
    this.detectionConfig = config
  }

  setVideoContext(context: VideoInferenceContext | null): void {
    this.videoContext = context
  }

  setMasterFace(dataUrl: string | null): void {
    this.masterFaceDataUrl = dataUrl
    this.facesList = []
    this.faceMatcherCached = null
    this.faceMatcherListRef = null
  }

  get hasMasterFace(): boolean {
    return Boolean(this.masterFaceDataUrl && this.facesList.length > 0)
  }

  getMasterDescriptor(): Float32Array | null {
    if (!this.facesList.length) {
      return null
    }
    const descriptors = this.facesList[0].descriptors
    if (!descriptors || !descriptors.length) {
      return null
    }
    return descriptors[0]
  }

  getInferenceCanvas(): HTMLCanvasElement | null {
    return this.videoContext?.inferenceCanvas ?? null
  }

  /** 从基准图 data URL 提取人脸 descriptor */
  async entryFaces(): Promise<boolean> {
    if (!this.masterFaceDataUrl) {
      return false
    }

    try {
      const imgDom = document.createElement('img')
      imgDom.src = this.masterFaceDataUrl
      await new Promise<void>((resolve, reject) => {
        imgDom.onload = () => resolve()
        imgDom.onerror = () => reject(new Error('基准图加载失败'))
      })

      const options = this.getFaceDetectorOptions()
      const singleFaceTask = faceApis.detectSingleFace(imgDom, options)
      const withLandmarks = singleFaceTask.withFaceLandmarks()
      const singleResult = await withLandmarks.withFaceDescriptor()

      if (singleResult) {
        const labeled = new faceApis.LabeledFaceDescriptors(this.userName, [
          singleResult.descriptor
        ])
        this.facesList = [labeled]
        this.faceMatcherCached = null
        this.faceMatcherListRef = null
        return true
      }
    } catch (error) {
      console.warn('[ai-inference] entryFaces failed', error)
    }

    return false
  }

  async run(): Promise<DetectionResultFlags> {
    if (!this.videoContext) {
      return emptyDetectionFlags()
    }

    const yoloFlags = await this.runYoloOnly()
    await tf.nextFrame()

    let faceFlags: Partial<DetectionResultFlags> = {}
    if (!this.isNoBody && !this.isMultipleNoBody) {
      faceFlags = await this.runFacePipeline()
      await tf.nextFrame()
    } else {
      this.detectionsAngle = null
    }

    const portraitFlags = await this.runPortraitChecks()
    return this.mergeDetectionFlags(yoloFlags, faceFlags, portraitFlags)
  }

  async runYoloOnly(): Promise<Partial<DetectionResultFlags>> {
    if (!this.videoContext) {
      return {}
    }
    return this.runYoloAnalysis()
  }

  applyYoloDetectionState(flags: Partial<DetectionResultFlags> | YoloDetectionFlags): void {
    this.isNoBody = Boolean(flags.not_person)
    this.isMultipleNoBody = Boolean(flags.multi_person)
    this.isPerson = !this.isNoBody && !this.isMultipleNoBody
    if (this.isNoBody || this.isMultipleNoBody) {
      this.detectionsAngle = null
    }
  }

  async runFaceAndPortrait(): Promise<Partial<DetectionResultFlags>> {
    if (!this.videoContext) {
      return {}
    }

    let faceFlags: Partial<DetectionResultFlags> = {}
    if (!this.isNoBody && !this.isMultipleNoBody) {
      faceFlags = await this.runFacePipeline()
      await tf.nextFrame()
    } else {
      this.detectionsAngle = null
    }

    const portraitFlags = await this.runPortraitChecks()
    return {
      ...faceFlags,
      ...portraitFlags
    }
  }

  mergeDetectionFlags(
    yoloFlags: Partial<DetectionResultFlags>,
    faceFlags: Partial<DetectionResultFlags>,
    portraitFlags: Partial<DetectionResultFlags>
  ): DetectionResultFlags {
    return {
      not_person: yoloFlags.not_person || false,
      multi_person: yoloFlags.multi_person || false,
      has_book: yoloFlags.has_book || false,
      has_phone: yoloFlags.has_phone || false,
      has_pitch: portraitFlags.has_pitch || false,
      has_yaw: portraitFlags.has_yaw || false,
      has_change_face: faceFlags.has_change_face || false,
      has_out_bounds: portraitFlags.has_out_bounds || false
    }
  }

  private async runYoloAnalysis(): Promise<Partial<DetectionResultFlags>> {
    const inferenceCanvas = this.getInferenceCanvas()
    const model = this.yoloModelService.model
    if (!inferenceCanvas || !model) {
      return {}
    }

    const names = await detectVideo(inferenceCanvas, model, (error) => {
      const message = (error as Error).message || String(error)
      this.onYoloError?.(message)
    })
    const flags = yoloNamesToFlags(names)
    this.applyYoloDetectionState(flags)
    return flags
  }

  private async runFacePipeline(): Promise<Partial<DetectionResultFlags>> {
    const inferenceCanvas = this.getInferenceCanvas()
    const videoCtx = this.videoContext
    if (!inferenceCanvas || !videoCtx) {
      return {}
    }

    const canvasWidth = videoCtx.canvasWidth
    const canvasHeight = videoCtx.canvasHeight
    const changePersonPC = this.detectionConfig.changePersonPC
    const options = this.getFaceDetectorOptions()
    const needSwapDescriptors =
      changePersonPC.switch &&
      Boolean(this.masterFaceDataUrl) &&
      this.facesList.length > 0

    let detections: any[] = []
    try {
      const allFacesTask = faceApis.detectAllFaces(inferenceCanvas, options)
      const facesWithLandmarks = allFacesTask.withFaceLandmarks()
      if (needSwapDescriptors) {
        detections = await facesWithLandmarks.withFaceDescriptors()
      } else {
        detections = await facesWithLandmarks
      }
    } catch (error) {
      console.warn('[ai-inference] face detect failed', error)
      this.detectionsAngle = null
      return {}
    }

    if (!detections.length || this.isNoBody) {
      this.detectionsAngle = null
      return {}
    }

    const resizeInput = { width: canvasWidth, height: canvasHeight }
    const resizedForDisplay = faceApis.resizeResults(detections, resizeInput)
    this.detectionsAngle = resizedForDisplay[0]

    const changeFaceEnabled =
      changePersonPC.switch && this.masterFaceDataUrl && this.facesList.length > 0
    if (!changeFaceEnabled) {
      return {}
    }

    try {
      const primaryIdx = this.getPrimaryFaceDisplayIndex(resizedForDisplay)
      const faceForSwap = resizedForDisplay[primaryIdx]
      if (!faceForSwap?.descriptor) {
        return {}
      }
      if (faceForSwap.detection.score < 0.85) {
        return {}
      }

      const faceMatcher = this.getOrCreateFaceMatcher()
      if (!faceMatcher) {
        return {}
      }

      const descriptor = faceForSwap.descriptor as Float32Array
      const bestMatch = faceMatcher.findBestMatch(descriptor)
      if (bestMatch?.label === this.userName) {
        return {}
      }
      return { has_change_face: true }
    } catch (error) {
      console.warn('[ai-inference] face swap check failed', error)
    }

    return {}
  }

  private async runPortraitChecks(): Promise<Partial<DetectionResultFlags>> {
    const flags: Partial<DetectionResultFlags> = {}
    const fence = this.videoContext!.fence

    this.isRangeBody = false
    this.isAngleBody = false

    if (this.isNoBody || this.isMultipleNoBody || !this.detectionsAngle) {
      return flags
    }

    try {
      const angle = this.detectionsAngle.angle
      if (angle.pitch < -9) {
        this.isAngleBody = true
        flags.has_pitch = true
      } else if (
        angle.yaw < -50 ||
        angle.yaw > 50 ||
        angle.roll < -25 ||
        angle.roll > 25 ||
        angle.pitch > 15
      ) {
        this.isAngleBody = true
        flags.has_yaw = true
      }
    } catch (error) {
      console.warn('[ai-inference] portrait movements failed', error)
    }

    try {
      const alignedRect = this.detectionsAngle.alignedRect
      const box = alignedRect.box
      const boxRange = [box.topLeft, box.topRight, box.bottomLeft, box.bottomRight]
      const isOutOfFence = boxRange.some((boxCoordinate: { x: number; y: number }) => {
        if (boxCoordinate.x < fence.x) return true
        if (boxCoordinate.x > fence.x + fence.width) return true
        if (boxCoordinate.y < fence.y) return true
        if (boxCoordinate.y > fence.y + fence.height) return true
        return false
      })
      if (isOutOfFence) {
        this.isRangeBody = true
        flags.has_out_bounds = true
      }
    } catch (error) {
      if (this.isPerson) {
        flags.has_out_bounds = true
      }
    }

    return flags
  }

  private getOrCreateFaceMatcher(): faceApis.FaceMatcher | null {
    if (!this.facesList.length) {
      return null
    }
    if (this.faceMatcherCached && this.faceMatcherListRef === this.facesList) {
      return this.faceMatcherCached
    }
    this.faceMatcherCached = new faceApis.FaceMatcher(this.facesList)
    this.faceMatcherListRef = this.facesList
    return this.faceMatcherCached
  }

  private getPrimaryFaceDisplayIndex(resizedFaces: any[]): number {
    if (!resizedFaces.length) {
      return 0
    }
    let bestIndex = 0
    let bestArea = -1
    resizedFaces.forEach((faceItem, faceIndex) => {
      const box = faceItem?.detection?.box
      if (!box) {
        return
      }
      const area = box.width * box.height
      if (area > bestArea) {
        bestArea = area
        bestIndex = faceIndex
      }
    })
    return bestIndex
  }

  private getFaceDetectorOptions():
    | faceApis.SsdMobilenetv1Options
    | faceApis.TinyFaceDetectorOptions {
    if (this.selectedValue[0] === 'SSD') {
      return new faceApis.SsdMobilenetv1Options({
        minConfidence: this.selectedValue[1]
      })
    }
    return new faceApis.TinyFaceDetectorOptions({
      scoreThreshold: this.selectedValue[1],
      inputSize: this.selectedValue[2]
    })
  }
}
