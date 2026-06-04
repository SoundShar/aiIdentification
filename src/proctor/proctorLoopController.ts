/**
 * AI 检测循环：绘制帧 + 定时 detectFrame（从页面抽离，便于阅读与单测）
 */

import { DETECTION_FIELD_KEYS } from '@/yolo/meta'
import type { YksAiProctorEngine } from '@/yolo/engine'
import { YOLOV_PERFORMANCE } from '@/yolo/model'
import type { FenceRect } from '@/yolo/types'
import { InferenceCanvasHelper } from './inferenceCanvasHelper'
import { SnapshotHelper } from './snapshotHelper'

export type RuntimeLogHandler = (tag: string, message: string) => void

export type ProctorLoopControllerOptions = {
  aiEngine: YksAiProctorEngine
  displayWidth: number
  displayHeight: number
  drawFps: number
  detectIntervalMs: number
  onLog?: RuntimeLogHandler
  onStatusText?: (text: string) => void
}

/** 绘制循环与检测循环的状态机 */
export class ProctorLoopController {
  private aiEngine: YksAiProctorEngine
  private displayWidth: number
  private displayHeight: number
  private drawIntervalMs: number
  private detectIntervalMs: number
  private onLog?: RuntimeLogHandler
  private onStatusText?: (text: string) => void

  private inferenceHelper = new InferenceCanvasHelper()
  private snapshotHelper = new SnapshotHelper()

  private videoElement: HTMLVideoElement | null = null
  private displayCanvas: HTMLCanvasElement | null = null
  private displayContext: CanvasRenderingContext2D | null = null
  private fenceRect: FenceRect | null = null

  private drawIntervalId: number | null = null
  private detectTimeoutId: number | null = null
  private drawLoopPaused = false
  private isDetecting = false
  private isRunning = false

  constructor(options: ProctorLoopControllerOptions) {
    this.aiEngine = options.aiEngine
    this.displayWidth = options.displayWidth
    this.displayHeight = options.displayHeight
    this.detectIntervalMs = options.detectIntervalMs
    const fps = options.drawFps
    this.drawIntervalMs = Math.max(16, Math.round(1000 / fps))
    this.onLog = options.onLog
    this.onStatusText = options.onStatusText
  }

  /**
   * 绑定视频与显示 canvas，并同步引擎上下文
   */
  bindMediaContext(params: {
    video: HTMLVideoElement
    displayCanvas: HTMLCanvasElement
    fence: FenceRect
  }): void {
    this.videoElement = params.video
    this.displayCanvas = params.displayCanvas
    this.displayContext = params.displayCanvas.getContext('2d', { willReadFrequently: true })
    this.fenceRect = params.fence

    if (this.displayCanvas) {
      this.displayCanvas.width = this.displayWidth
      this.displayCanvas.height = this.displayHeight
    }

    const inferenceCanvas = this.inferenceHelper.resizeForDisplaySize(
      this.displayWidth,
      this.displayHeight
    )

    this.aiEngine.setVideoContext({
      video: params.video,
      inferenceCanvas,
      canvasWidth: this.displayWidth,
      canvasHeight: this.displayHeight,
      fence: params.fence
    })
  }

  startLoops(): void {
    this.isRunning = true
    this.drawLoopPaused = false
    this.startDrawInterval()
    this.scheduleNextDetect(0)
  }

  stopLoops(): void {
    this.isRunning = false
    this.clearDrawInterval()
    this.clearDetectTimeout()
    this.isDetecting = false
    this.aiEngine.disposeProctor()
  }

  /** 摄像头切换后刷新推理 canvas 与引擎上下文 */
  refreshInferenceContext(): void {
    const video = this.videoElement
    const fence = this.fenceRect
    if (!video || !fence) {
      return
    }
    const inferenceCanvas = this.inferenceHelper.syncFromVideo(
      video,
      this.displayWidth,
      this.displayHeight
    )
    this.aiEngine.setVideoContext({
      video,
      inferenceCanvas,
      canvasWidth: this.displayWidth,
      canvasHeight: this.displayHeight,
      fence
    })
  }

  private startDrawInterval(): void {
    if (this.drawIntervalId !== null) {
      return
    }
    this.drawIntervalId = window.setInterval(() => {
      if (!this.drawLoopPaused) {
        this.drawVideoFrame()
      }
    }, this.drawIntervalMs)
  }

  private clearDrawInterval(): void {
    if (this.drawIntervalId !== null) {
      clearInterval(this.drawIntervalId)
      this.drawIntervalId = null
    }
  }

  private pauseDrawLoop(): void {
    this.drawLoopPaused = true
  }

  private resumeDrawLoop(): void {
    if (!this.isRunning) {
      return
    }
    this.drawLoopPaused = false
    if (this.drawIntervalId === null) {
      this.startDrawInterval()
    }
  }

  private scheduleNextDetect(delayMs: number): void {
    this.clearDetectTimeout()
    this.detectTimeoutId = window.setTimeout(() => {
      this.runDetectFrame()
    }, delayMs)
  }

  private clearDetectTimeout(): void {
    if (this.detectTimeoutId !== null) {
      clearTimeout(this.detectTimeoutId)
      this.detectTimeoutId = null
    }
  }

  private drawVideoFrame(): void {
    const ctx = this.displayContext
    const video = this.videoElement
    const canvas = this.displayCanvas
    if (!ctx || !video || !canvas) {
      return
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    this.drawFenceOutline(ctx)
  }

  /** 透明描边围栏（与预览虚线框对应） */
  private drawFenceOutline(ctx: CanvasRenderingContext2D): void {
    const fence = this.fenceRect
    if (!fence) {
      return
    }
    ctx.beginPath()
    ctx.rect(fence.x, fence.y, fence.width, fence.height)
    ctx.strokeStyle = 'transparent'
    ctx.lineWidth = 5
    ctx.stroke()
    ctx.closePath()
  }

  private async runDetectFrame(): Promise<void> {
    if (!this.isRunning || this.isDetecting) {
      return
    }
    const video = this.videoElement
    const displayCanvas = this.displayCanvas
    if (!video || !displayCanvas) {
      return
    }

    this.isDetecting = true

    try {
      await this.executeDetectPass(video, displayCanvas)
    } catch (error) {
      const message = (error as Error).message || String(error)
      console.warn('[proctor-loop] detect', error)
      this.onLog?.('ERROR', `检测异常: ${message}`)
    } finally {
      this.isDetecting = false
      if (this.isRunning) {
        this.scheduleNextDetect(this.detectIntervalMs)
      } else {
        this.clearMessageStatus()
      }
    }
  }

  private async executeDetectPass(
    video: HTMLVideoElement,
    displayCanvas: HTMLCanvasElement
  ): Promise<void> {
    const inferenceCanvas = this.inferenceHelper.syncFromVideo(
      video,
      this.displayWidth,
      this.displayHeight
    )
    const imageBase64 = this.snapshotHelper.captureJpegFromCanvas(displayCanvas)
    this.onStatusText?.('正在检测…')

    this.pauseDrawLoop()
    try {
      const bitmap = await createImageBitmap(inferenceCanvas)
      const detectResult = await this.runDetectWithTimeout(bitmap, imageBase64)
      this.handleDetectResult(detectResult)
    } finally {
      this.resumeDrawLoop()
    }
  }

  private async runDetectWithTimeout(bitmap: ImageBitmap, imageBase64: string) {
    const timeoutMs = YOLOV_PERFORMANCE.detectTimeoutMs
    const detectPromise = this.aiEngine.detectFrame({
      bitmap,
      imageData: imageBase64
    })
    const timeoutPromise = new Promise<never>((_, reject) => {
      window.setTimeout(() => {
        reject(new Error(`单帧检测超时 ${timeoutMs}ms`))
      }, timeoutMs)
    })
    return Promise.race([detectPromise, timeoutPromise])
  }

  private handleDetectResult(detectResult: Awaited<ReturnType<YksAiProctorEngine['detectFrame']>>): void {
    if (detectResult.phase === 'skipped') {
      const statusMap: Record<string, string> = {
        disabled: 'WebGPU 不可用，AI 检测已关闭',
        'boot-yolo-only': '启动阶段仅做目标检测',
        schedule: '本周期仅目标检测，跳过人像',
        busy: '检测忙碌，跳过本帧'
      }
      const reason = detectResult.skipReason || 'busy'
      this.onStatusText?.(statusMap[reason] || '检测忙碌，跳过本帧')
      return
    }

    if (YOLOV_PERFORMANCE.enableDetectUiLog && detectResult.detection_result) {
      const phaseLabel = detectResult.phase
      const json = JSON.stringify(detectResult.detection_result)
      this.onLog?.('DETECT', `[${phaseLabel}] ${json}`)
    }

    if (!detectResult.success) {
      this.onStatusText?.('检测失败，请查看日志')
    }
  }

  private clearMessageStatus(): void {
    DETECTION_FIELD_KEYS.forEach((fieldKey) => {
      this.aiEngine.messageStatus[fieldKey] = false
    })
  }
}
