/**
 * Recognition Worker RPC 封装（public/worker.js）
 *
 * 仅负责 postMessage 请求/响应，不含 changeTest 与上报业务。
 */

import { getYoloModelUrl, YOLOV_PERFORMANCE } from '../model'
import type {
  DetectionResultFlags,
  FenceRect,
  RecognitionDetectPhase,
  RecognitionWorkerDetectResultMessage,
  RecognitionWorkerInboundPayload,
  RecognitionWorkerInitPayload,
  RecognitionWorkerOutboundMessage,
  RecognitionWorkerSetMasterFacePayload,
  YoloDetectionFlags,
  YoloModelId
} from '../types'
import { PROCTOR_WORKER_BUSY } from '../types'

type PendingWorkerRequest<T> = {
  resolve: (value: T) => void
  reject: (error: Error) => void
  timeoutId: number
}

const getFaceModelsBaseUrl = (): string => `${location.origin}/models/face-api`

export interface RecognitionWorkerClientOptions {
  onLog?: (tag: string, message: string) => void
}

export class ProctorRecognitionWorkerClient {
  private worker: Worker | null = null
  private workerReady = false
  private workerBusy = false
  private workerDisabled = false
  private workerFailCount = 0
  private workerRequestId = 0
  private workerSessionId = 0
  private initPromise: Promise<void> | null = null
  private pendingMap = new Map<number, PendingWorkerRequest<unknown>>()

  constructor(private clientOptions: RecognitionWorkerClientOptions = {}) {}

  get isActive(): boolean {
    return this.workerReady && !this.workerDisabled
  }

  get busy(): boolean {
    return this.workerBusy
  }

  get disabled(): boolean {
    return this.workerDisabled
  }

  async init(modelId: YoloModelId): Promise<void> {
    if (!YOLOV_PERFORMANCE.useRecognitionWorker) {
      return
    }
    if (this.initPromise) {
      return this.initPromise
    }
    this.initPromise = this.doInit(modelId)
    try {
      await this.initPromise
    } finally {
      this.initPromise = null
    }
  }

  async setMasterFace(params: {
    clear?: boolean
    descriptor?: Float32Array
    imageBase64?: string
  }): Promise<void> {
    if (!this.isActive) {
      return
    }
    const requestId = this.nextRequestId()
    const payload: RecognitionWorkerSetMasterFacePayload = {
      type: 'set-master-face',
      requestId,
      clear: params.clear
    }
    if (params.descriptor) {
      payload.descriptor = Array.from(params.descriptor)
    }
    if (params.imageBase64) {
      payload.imageBase64 = params.imageBase64
    }
    const message = await this.postRequest(payload)
    if (message.type !== 'set-master-face-done' || message.requestId !== requestId) {
      throw new Error('set-master-face 响应类型不匹配')
    }
    if (!message.success) {
      throw new Error(message.error || 'set-master-face failed')
    }
  }

  async detectObject(bitmap: ImageBitmap): Promise<YoloDetectionFlags> {
    const payload = {
      type: 'detect-object' as const,
      requestId: this.nextRequestId(),
      bitmap
    }
    const result = await this.detect('object', payload, [bitmap])
    if (!result.yolo_flags) {
      throw new Error('Worker 未返回 yolo_flags')
    }
    return result.yolo_flags
  }

  async detectPortrait(params: {
    bitmap: ImageBitmap
    lastYoloFlags: YoloDetectionFlags
    fence: FenceRect
    canvasWidth: number
    canvasHeight: number
    enableChangeFace: boolean
    runChangeFaceDescriptor: boolean
  }): Promise<DetectionResultFlags> {
    const payload = {
      type: 'detect-portrait' as const,
      requestId: this.nextRequestId(),
      bitmap: params.bitmap,
      lastYoloFlags: params.lastYoloFlags,
      fence: params.fence,
      canvasWidth: params.canvasWidth,
      canvasHeight: params.canvasHeight,
      enableChangeFace: params.enableChangeFace,
      runChangeFaceDescriptor: params.runChangeFaceDescriptor
    }
    const result = await this.detect('portrait', payload, [params.bitmap])
    if (!result.detection_result) {
      throw new Error('Worker 未返回 detection_result')
    }
    return result.detection_result
  }

  async detectFull(params: {
    bitmap: ImageBitmap
    fence: FenceRect
    canvasWidth: number
    canvasHeight: number
    enableChangeFace: boolean
    runChangeFaceDescriptor: boolean
  }): Promise<DetectionResultFlags> {
    const payload = {
      type: 'detect-full' as const,
      requestId: this.nextRequestId(),
      bitmap: params.bitmap,
      fence: params.fence,
      canvasWidth: params.canvasWidth,
      canvasHeight: params.canvasHeight,
      enableChangeFace: params.enableChangeFace,
      runChangeFaceDescriptor: params.runChangeFaceDescriptor
    }
    const result = await this.detect('full', payload, [params.bitmap])
    if (!result.detection_result) {
      throw new Error('Worker 未返回 detection_result')
    }
    return result.detection_result
  }

  async tryDetectObjectBusy(
    bitmap: ImageBitmap
  ): Promise<YoloDetectionFlags | typeof PROCTOR_WORKER_BUSY> {
    if (!this.isActive) {
      return Promise.reject(new Error('Recognition Worker 未就绪'))
    }
    if (this.workerBusy) {
      this.closeBitmap(bitmap)
      return PROCTOR_WORKER_BUSY
    }
    try {
      return await this.detectObject(bitmap)
    } catch (error) {
      if ((error as Error).message === PROCTOR_WORKER_BUSY) {
        return PROCTOR_WORKER_BUSY
      }
      throw error
    }
  }

  dispose(): void {
    this.pendingMap.forEach((pending) => {
      window.clearTimeout(pending.timeoutId)
      pending.reject(new Error('Recognition Worker 已销毁'))
    })
    this.pendingMap.clear()
    if (this.worker) {
      try {
        this.worker.postMessage({ type: 'dispose' })
      } catch (disposeError) {
        console.warn('[recognition-worker] dispose', disposeError)
      }
      this.worker.terminate()
      this.worker = null
    }
    this.workerReady = false
    this.workerBusy = false
    this.workerSessionId += 1
  }

  markDisabled(): void {
    this.workerDisabled = true
    this.dispose()
  }

  recordFailure(error: Error): void {
    this.workerFailCount += 1
    const failMessage = `Recognition Worker 失败 (${this.workerFailCount}): ${error.message}`
    this.clientOptions.onLog?.('ERROR', failMessage)
    if (this.workerFailCount >= YOLOV_PERFORMANCE.recognitionWorkerMaxFailures) {
      this.markDisabled()
    }
  }

  resetFailures(): void {
    this.workerFailCount = 0
    this.workerDisabled = false
  }

  private nextRequestId(): number {
    this.workerRequestId += 1
    return this.workerRequestId
  }

  private doInit(modelId: YoloModelId): Promise<void> {
    return new Promise((resolve, reject) => {
      this.dispose()
      const sessionId = this.workerSessionId + 1
      this.workerSessionId = sessionId
      const worker = new Worker(YOLOV_PERFORMANCE.recognitionWorkerScriptUrl)
      this.worker = worker
      const requestId = this.nextRequestId()

      const failInit = (message: string): void => {
        window.clearTimeout(initTimeoutId)
        this.dispose()
        reject(new Error(message))
      }

      const initTimeoutId = window.setTimeout(() => {
        const timeoutMsg = `Recognition Worker 初始化超时 ${YOLOV_PERFORMANCE.recognitionWorkerTimeoutMs}ms`
        failInit(timeoutMsg)
      }, YOLOV_PERFORMANCE.recognitionWorkerTimeoutMs)

      const handleInitMessage = (event: MessageEvent): void => {
        if (sessionId !== this.workerSessionId) {
          return
        }
        const payload = event.data as RecognitionWorkerOutboundMessage
        if (payload?.type === 'init-done' && payload.requestId === requestId) {
          window.clearTimeout(initTimeoutId)
          this.workerReady = true
          worker.onmessage = (messageEvent) => this.handleMessage(messageEvent, sessionId)
          this.clientOptions.onLog?.('MODEL', 'Recognition Worker 已启用（YOLO + face-api）')
          resolve()
        } else if (payload?.type === 'init-error' && payload.requestId === requestId) {
          failInit(payload.message || 'Recognition Worker 初始化失败')
        }
      }

      worker.onmessage = handleInitMessage
      worker.onerror = () => {
        failInit('Recognition Worker 脚本错误')
      }

      const initPayload: RecognitionWorkerInitPayload = {
        type: 'init',
        requestId,
        modelUrl: getYoloModelUrl(modelId),
        inputSize: YOLOV_PERFORMANCE.yoloInputSize,
        nmsMaxBoxes: YOLOV_PERFORMANCE.nmsMaxBoxes,
        faceModelsBaseUrl: getFaceModelsBaseUrl(),
        faceDetectorType: YOLOV_PERFORMANCE.faceDetectorType,
        faceScoreThreshold: YOLOV_PERFORMANCE.faceScoreThreshold,
        faceInputSize: YOLOV_PERFORMANCE.faceInputSize
      }
      worker.postMessage(initPayload)
    })
  }

  private handleMessage(event: MessageEvent, sessionId: number): void {
    if (sessionId !== this.workerSessionId) {
      return
    }
    const data = event.data as RecognitionWorkerOutboundMessage
    if (!data || typeof data.requestId !== 'number') {
      return
    }
    const pending = this.pendingMap.get(data.requestId)
    if (!pending) {
      return
    }
    if (data.type === 'detect-result' || data.type === 'set-master-face-done') {
      window.clearTimeout(pending.timeoutId)
      this.pendingMap.delete(data.requestId)
      pending.resolve(data)
    }
  }

  private async detect(
    phase: RecognitionDetectPhase,
    payload: RecognitionWorkerInboundPayload,
    transfer?: Transferable[]
  ): Promise<RecognitionWorkerDetectResultMessage> {
    if (!this.worker || !this.workerReady) {
      throw new Error('Recognition Worker 未就绪')
    }
    if (this.workerBusy) {
      throw new Error(PROCTOR_WORKER_BUSY)
    }
    this.workerBusy = true
    try {
      const message = await this.postRequest(payload, transfer)
      if (message.type !== 'detect-result') {
        throw new Error('detect 响应类型不匹配')
      }
      const detectMessage = message as RecognitionWorkerDetectResultMessage
      if (detectMessage.error === PROCTOR_WORKER_BUSY) {
        throw new Error(PROCTOR_WORKER_BUSY)
      }
      if (!detectMessage.success || detectMessage.error) {
        throw new Error(detectMessage.error || 'detect failed')
      }
      if (detectMessage.phase !== phase) {
        throw new Error(`detect phase 不匹配: ${detectMessage.phase}`)
      }
      return detectMessage
    } finally {
      this.workerBusy = false
    }
  }

  private postRequest(
    payload: RecognitionWorkerInboundPayload,
    transfer?: Transferable[]
  ): Promise<RecognitionWorkerOutboundMessage> {
    if (!this.worker) {
      return Promise.reject(new Error('Recognition Worker 未创建'))
    }
    const requestId =
      'requestId' in payload ? payload.requestId : this.nextRequestId()

    return new Promise((resolve, reject) => {
      const timeoutId = window.setTimeout(() => {
        this.pendingMap.delete(requestId)
        const timeoutMsg = `Recognition Worker 请求超时 ${YOLOV_PERFORMANCE.recognitionWorkerTimeoutMs}ms`
        reject(new Error(timeoutMsg))
      }, YOLOV_PERFORMANCE.recognitionWorkerTimeoutMs)

      this.pendingMap.set(requestId, {
        resolve: resolve as (value: unknown) => void,
        reject,
        timeoutId
      })

      try {
        if (transfer && transfer.length) {
          this.worker!.postMessage(payload, transfer)
        } else {
          this.worker!.postMessage(payload)
        }
      } catch (postError) {
        this.pendingMap.delete(requestId)
        window.clearTimeout(timeoutId)
        const bitmap = (payload as { bitmap?: ImageBitmap }).bitmap
        this.closeBitmap(bitmap)
        reject(postError as Error)
      }
    })
  }

  private closeBitmap(bitmap?: ImageBitmap): void {
    if (!bitmap || typeof bitmap.close !== 'function') {
      return
    }
    try {
      bitmap.close()
    } catch (error) {
      console.warn('[recognition-worker] close bitmap', error)
    }
  }
}
