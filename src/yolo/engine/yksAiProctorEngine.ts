/**
 * AI 监考主引擎
 *
 * 负责：initProctor / detectFrame 调度、changeTest、messageStatus、行为上报
 * 不负责：页面 Canvas 绘制、Worker 内推理实现（见 public/worker.js）
 *
 * 生命周期：bootstrapModels -> initProctor -> detectFrame 循环 -> disposeProctor / disposeModels
 */

import * as tf from '@tensorflow/tfjs'
import {
  initWebGpuBackend,
  warmupYoloGraphModel,
  YOLOV_PERFORMANCE,
  YoloModelService
} from '../model'
import type {
  BehaviorReportItem,
  DetectionDataMap,
  DetectionResultFlags,
  FenceRect,
  FrameTestParams,
  InitializeParams,
  DetectPhase,
  ProctorDetectFrameInput,
  ProctorDetectFrameResult,
  ProctorDetectSkipReason,
  ProctorEngineInitOptions,
  SetBase64Params,
  SetBase64Response,
  VideoInferenceContext,
  YksAiMessageListItem,
  YoloDetectionFlags,
  YoloModelId
} from '../types'
import type { DetectionFieldKey } from '../types'
import { PROCTOR_WORKER_BUSY } from '../types'
import {
  DETECTION_FIELD_KEYS,
  DETECTION_FIELD_META,
  DETECTION_FIELD_UI_ORDER
} from '../meta'
import {
  buildCodeTimeCheck,
  buildLabelTimeCheck,
  createDefaultDetectionData,
  detectionResultToFrameTestParams
} from './detectionDefaults'
import { LocalInferenceRunner } from './inferenceRunner'
import { ProctorRecognitionWorkerClient } from './recognitionWorkerClient'
import { createTimeCheck, TimeCheck } from './timeCheck'

/** 页面构造 YksAiProctorEngine 时注入的依赖与回调 */
export interface YksAiProctorEngineOptions {
  yoloModelService: YoloModelService
  performanceConfig: typeof YOLOV_PERFORMANCE
  onLog?: (tag: string, message: string) => void
  onBehaviorReport?: (list: BehaviorReportItem[], behaviorType: number) => void
  /** 为 false 时仅打日志，不触发 onBehaviorReport */
  getTrtcIsAnswer?: () => boolean
}

const URL_PATTERN = new RegExp(
  '^(https?:\\/\\/)?' +
    '((([a-z0-9\\-]+\\.)+[a-z]{2,})|' +
    'localhost|' +
    '\\d{1,3}\\.\\d{1,3}\\.\\d{1,3}\\.\\d{1,3}|' +
    '\\[?[a-f0-9]*:[a-f0-9:%.~+\\-]*\\]?)' +
    '(\\:\\d+)?(\\/[-a-z0-9+&@#\\/%.~+\\-?=]*)*' +
    '(\\?[;&a-z0-9+%\\[\\]#=~\\-]*)?' +
    '(\\#[-a-z0-9+&@#\\/]*)?$',
  'i'
)

function isValidURL(str: string): boolean {
  return URL_PATTERN.test(str)
}

function isWebGpuUnavailableError(message: string): boolean {
  const normalized = message.toLowerCase()
  return (
    normalized.includes('webgpu') &&
    (normalized.includes('unavailable') ||
      normalized.includes('不可用') ||
      normalized.includes('失败') ||
      normalized.includes('backend'))
  )
}

/** 监考主引擎：调度识别、累计告警、触发上报（见文件头生命周期） */
export class YksAiProctorEngine {
  /** 各告警需连续命中次数初值（来自 DetectionParameter.check） */
  checkTime = createTimeCheck(0)
  /** 触发上报后的冷却帧数初值（来自 DetectionParameter.range） */
  rangeTime = createTimeCheck(0)
  /** 当前连续命中倒计时，减到 0 且仍命中则 saveAIMonitorBehavior */
  checkTimeIng = createTimeCheck(0)
  /** 冷却倒计时，>0 时不递减 checkTimeIng */
  rangeTimeIng = createTimeCheck(0)
  /** 各告警上报行为码（来自 DETECTION_FIELD_META） */
  checkCode = buildCodeTimeCheck()
  /** 各告警中文文案，用于日志 */
  checkCodeMsg = buildLabelTimeCheck()
  /** 各告警是否启用（来自 DetectionParameter.switch） */
  checkStatus = createTimeCheck(false)
  /** 当前帧是否命中，供 yolov.vue 角标高亮 */
  messageStatus = createTimeCheck(false)
  /** 服务端下发的 ai_config 原始字符串（按 DetectionFieldKey 存） */
  thresholdLevel = createTimeCheck('')

  /** 页面固定展示的八种告警列表（顺序见 DETECTION_FIELD_UI_ORDER） */
  messageList: YksAiMessageListItem[] = DETECTION_FIELD_UI_ORDER.map((type) => ({
    type,
    label: DETECTION_FIELD_META[type].label
  }))

  /** 近期帧快照队列，上报时取最后 10 条 */
  reportDataList: FrameTestParams[] = []
  /** initialize 失败重试计数（最多 3 次） */
  initializeIndex = 0

  private yoloModelService: YoloModelService
  private performanceConfig: YksAiProctorEngineOptions['performanceConfig']
  private onLog?: (tag: string, message: string) => void
  private onBehaviorReport?: (list: BehaviorReportItem[], behaviorType: number) => void
  /** 为 false 时 saveAIMonitorBehavior 只打日志不上报 */
  private getTrtcIsAnswer: () => boolean

  private inferenceRunner: LocalInferenceRunner
  /** 八种告警阈值（range/check/switch），驱动 LocalInferenceRunner 与 changeTest */
  private detectionConfig = createDefaultDetectionData()
  /** data URL 或纯 base64 基准人脸 */
  private masterFaceBase64: string | null = null
  /** http(s) 基准人脸地址 */
  private masterFaceUrl: string | null = null
  /** initialize 成功后为 true，setBase64 / detectFrame 才执行推理 */
  private initialized = false
  /** 上一帧 object 阶段结果，portrait 阶段传入 Worker */
  private lastYoloFlags: YoloDetectionFlags | null = null

  private recognitionClient: ProctorRecognitionWorkerClient | null = null
  private recognitionWorkerPreferred = YOLOV_PERFORMANCE.useRecognitionWorker
  /** initProctor 时刻，用于 bootYoloOnlyDurationMs */
  private proctorBootStartedAt = 0
  /** 累计 object 成功次数，用于 faceDetectEveryYoloCycles */
  private yoloCycleCount = 0
  /** 累计 portrait 次数，用于 changeFaceDetectEveryPortraitCycles */
  private portraitCycleCount = 0
  /** staggerYoloAndFace 时 object ↔ portrait 交替 */
  private detectPhase: 'object' | 'portrait' = 'object'
  private currentModelId: YoloModelId | null = null
  private cachedFence: FenceRect | null = null
  private cachedCanvasWidth = 0
  private cachedCanvasHeight = 0
  /** WebGPU 不可用等为 true，detectFrame 直接 skipped/disabled */
  private detectionDisabled = false
  private detectionDisabledReason = ''

  constructor(options: YksAiProctorEngineOptions) {
    this.yoloModelService = options.yoloModelService
    this.performanceConfig = options.performanceConfig
    this.onLog = options.onLog
    this.onBehaviorReport = options.onBehaviorReport
    this.getTrtcIsAnswer = options.getTrtcIsAnswer || (() => true)

    this.inferenceRunner = new LocalInferenceRunner({
      yoloModelService: this.yoloModelService,
      detectionConfig: this.detectionConfig,
      onYoloError: (message) => this.onLog?.('YOLO', message)
    })

    this.syncDetectionConfigFromDefaults()
  }

  /** 绑定 TRTC 视频与 inferenceCanvas、围栏尺寸（initProctor / 画布变化时调用） */
  setVideoContext(context: VideoInferenceContext | null): void {
    this.inferenceRunner.setVideoContext(context)
    if (context) {
      this.cachedFence = context.fence
      this.cachedCanvasWidth = context.canvasWidth
      this.cachedCanvasHeight = context.canvasHeight
    }
  }

  get usesRecognitionWorker(): boolean {
    return Boolean(this.recognitionClient?.isActive)
  }

  get isDetectionDisabled(): boolean {
    return this.detectionDisabled
  }

  get detectionDisabledMessage(): string {
    return this.detectionDisabledReason
  }

  get isInitialized(): boolean {
    return this.initialized
  }

  /** 页面 created：校验 WebGPU；Worker 模式不预加载主线程 GraphModel */
  async bootstrapModels(modelId: YoloModelId): Promise<void> {
    this.currentModelId = modelId
    try {
      await initWebGpuBackend()
      this.detectionDisabled = false
      this.detectionDisabledReason = ''
    } catch (error) {
      this.disableDetection(`WebGPU 不可用，已关闭 AI 检测: ${(error as Error).message}`)
      return
    }
    if (this.recognitionWorkerPreferred) {
      this.onLog?.('MODEL', 'Recognition Worker 模式：主线程不预加载 YOLO/face 模型')
      return
    }
    await Promise.all([
      this.yoloModelService.loadModel(modelId, {
        onLog: (message) => this.onLog?.('MODEL', message)
      }),
      this.yoloModelService.ensureFaceModels()
    ])
  }

  /** 切换 YOLO 模型：优先 Worker 重新 init，否则主线程 loadModel + warmup */
  async switchModel(modelId: YoloModelId): Promise<void> {
    this.currentModelId = modelId
    if (this.detectionDisabled) {
      this.onLog?.('WARN', `AI 检测已关闭，跳过模型切换: ${this.detectionDisabledReason}`)
      return
    }
    if (this.recognitionClient?.isActive) {
      try {
        await this.recognitionClient.init(modelId)
        await this.syncMasterFaceToRecognitionWorker()
      } catch (workerError) {
        const workerMessage = (workerError as Error).message || String(workerError)
        this.recognitionClient.markDisabled()
        if (isWebGpuUnavailableError(workerMessage)) {
          this.disableDetection(`切换模型时 WebGPU 不可用，已关闭 AI 检测: ${workerMessage}`)
        } else {
          this.onLog?.('WARN', `切换模型时 Worker 失败，降级主线程: ${workerMessage}`)
          await this.loadMainThreadModels(modelId)
        }
      }
      return
    }
    if (!this.recognitionWorkerPreferred) {
      await this.yoloModelService.loadModel(modelId, {
        onLog: (message) => this.onLog?.('MODEL', message)
      })
      const graphModel = this.yoloModelService.model
      if (graphModel) {
        await warmupYoloGraphModel(graphModel)
      }
    }
  }

  /** 进房后：Worker init、基准人脸、initialize；options.masterFace 可选 */
  async initProctor(options: ProctorEngineInitOptions): Promise<{ success: boolean }> {
    this.proctorBootStartedAt = Date.now()
    this.yoloCycleCount = 0
    this.portraitCycleCount = 0
    this.detectPhase = 'object'
    this.currentModelId = options.modelId

    this.setVideoContext({
      video: options.video,
      inferenceCanvas: options.inferenceCanvas,
      canvasWidth: options.canvasWidth,
      canvasHeight: options.canvasHeight,
      fence: options.fence
    })

    if (options.aiConfig) {
      DETECTION_FIELD_KEYS.forEach((fieldKey) => {
        this.thresholdLevel[fieldKey] = options.aiConfig![fieldKey] || ''
      })
    }

    const masterFace = options.masterFace || undefined
    this.setMasterFace(masterFace || null)

    if (!this.detectionDisabled) {
      this.recognitionClient = new ProctorRecognitionWorkerClient({
        onLog: (tag, message) => this.onLog?.(tag, message)
      })
      this.recognitionClient.resetFailures()
    }

    if (!this.detectionDisabled && this.recognitionWorkerPreferred) {
      try {
        await this.recognitionClient!.init(options.modelId)
        await this.syncMasterFaceToRecognitionWorker()
      } catch (workerError) {
        const workerMessage = (workerError as Error).message || String(workerError)
        this.recognitionClient?.markDisabled()
        if (isWebGpuUnavailableError(workerMessage)) {
          this.disableDetection(`Recognition Worker WebGPU 不可用，已关闭 AI 检测: ${workerMessage}`)
        } else {
          this.onLog?.(
            'WARN',
            `Recognition Worker 初始化失败，降级主线程: ${workerMessage}`
          )
          await this.loadMainThreadModels(options.modelId)
        }
      }
    } else if (!this.detectionDisabled) {
      try {
        await this.loadMainThreadModels(options.modelId)
      } catch (error) {
        const message = (error as Error).message || String(error)
        if (isWebGpuUnavailableError(message)) {
          this.disableDetection(`WebGPU 不可用，已关闭 AI 检测: ${message}`)
        } else {
          throw error
        }
      }
    }

    const initParams = {
      master_face_base64: '',
      master_face_url: '',
      ai_config: this.thresholdLevel
    }
    if (masterFace) {
      if (/^(https?:\/\/)?/.test(masterFace) && !masterFace.startsWith('data:')) {
        initParams.master_face_url = masterFace
      } else {
        initParams.master_face_base64 = masterFace
      }
    }

    return this.initialize(initParams)
  }

  /** 每帧入口：auto 时 object↔portrait 调度；bitmap 用完由引擎 close */
  async detectFrame(input: ProctorDetectFrameInput): Promise<ProctorDetectFrameResult> {
    if (this.detectionDisabled) {
      this.closeBitmap(input.bitmap)
      return { success: true, phase: 'skipped', skipReason: 'disabled' }
    }

    const mode = input.mode || 'auto'
    const imageData = input.imageData

    if (!YOLOV_PERFORMANCE.staggerYoloAndFace && mode === 'auto') {
      return this.detectFullFrame(input.bitmap, imageData)
    }

    if (mode === 'portrait') {
      return this.detectPortraitFrame(input.bitmap, imageData)
    }

    if (mode === 'object') {
      return this.detectObjectFrame(input.bitmap, imageData)
    }

    const phase = this.detectPhase
    if (phase === 'object') {
      try {
        const objectResult = await this.detectObjectFrame(input.bitmap, imageData)
        if (!objectResult.success) {
          return { success: false, phase: 'object' }
        }
        this.yoloCycleCount += 1
        this.detectPhase = this.shouldRunPortraitPhase() ? 'portrait' : 'object'
        return objectResult
      } catch (error) {
        if ((error as Error).message === PROCTOR_WORKER_BUSY) {
          return { success: true, phase: 'skipped', skipReason: 'busy' }
        }
        throw error
      }
    }

    if (this.recognitionClient?.busy) {
      this.closeBitmap(input.bitmap)
      this.detectPhase = 'object'
      return { success: true, phase: 'skipped', skipReason: 'busy' }
    }

    if (!this.shouldRunPortraitPhase()) {
      this.closeBitmap(input.bitmap)
      this.detectPhase = 'object'
      const skipReason: ProctorDetectSkipReason =
        Date.now() - this.proctorBootStartedAt < YOLOV_PERFORMANCE.bootYoloOnlyDurationMs
          ? 'boot-yolo-only'
          : 'schedule'
      return { success: true, phase: 'skipped', skipReason }
    }

    const portraitResult = await this.detectPortraitFrame(input.bitmap, imageData)
    this.detectPhase = 'object'
    return portraitResult
  }

  /** 停止监考：销毁 Worker、重置会话，不释放 GraphModel */
  disposeProctor(): void {
    this.recognitionClient?.dispose()
    this.recognitionClient = null
    this.resetSession()
    this.proctorBootStartedAt = 0
    this.yoloCycleCount = 0
    this.portraitCycleCount = 0
    this.detectPhase = 'object'
  }

  /** 页面 beforeDestroy：Worker + YoloModelService 一并释放 */
  disposeModels(): void {
    this.recognitionClient?.dispose()
    this.recognitionClient = null
    this.yoloModelService.dispose()
  }

  setMasterFace(dataUrl: string | null): void {
    this.masterFaceBase64 = dataUrl && !isValidURL(dataUrl) ? dataUrl : null
    this.masterFaceUrl = dataUrl && isValidURL(dataUrl) ? dataUrl : null
    const resolved = this.masterFaceBase64 || this.masterFaceUrl
    this.inferenceRunner.setMasterFace(resolved)
  }

  /** 运行中更新基准人脸 descriptor（未传基准人脸则不启用换人检测） */
  async reloadMasterFaceDescriptor(): Promise<void> {
    const resolved = this.masterFaceBase64 || this.masterFaceUrl
    this.inferenceRunner.setMasterFace(resolved)
    if (this.recognitionClient?.isActive) {
      await this.syncMasterFaceToRecognitionWorker()
      return
    }
    if (!this.initialized) {
      return
    }
    if (this.checkStatus.changePersonPC && resolved) {
      await this.inferenceRunner.entryFaces()
    }
  }

  /**
   * 对齐 yksAI setInitialize / initialize API
   */
  async initialize(params?: InitializeParams): Promise<{ success: boolean }> {
    if (params?.ai_config) {
      DETECTION_FIELD_KEYS.forEach((key) => {
        this.thresholdLevel[key] = params.ai_config![key] || ''
      })
    }

    if (params?.master_face_base64) {
      this.setMasterFace(params.master_face_base64)
    } else if (params?.master_face_url) {
      this.setMasterFace(params.master_face_url)
    } else if (this.masterFaceBase64 || this.masterFaceUrl) {
      this.inferenceRunner.setMasterFace(this.masterFaceBase64 || this.masterFaceUrl)
    }

    try {
      if (!this.detectionDisabled && !this.recognitionClient?.isActive) {
        await this.yoloModelService.ensureFaceModels()
        if (this.checkStatus.changePersonPC && (this.masterFaceBase64 || this.masterFaceUrl)) {
          await this.inferenceRunner.entryFaces()
        }
      }

      this.syncDetectionConfigFromDefaults()
      this.resetCountdownState()
      this.initialized = true
      this.initializeIndex = 0
      this.onLog?.('INIT', 'AI 模型初始化成功')
      return { success: true }
    } catch (error) {
      console.warn('[yks-ai-engine] initialize failed', error)
      this.onLog?.('ERROR', `初始化失败: ${(error as Error).message || String(error)}`)
      if (this.initializeIndex < 2) {
        this.initializeIndex += 1
        await new Promise((resolve) => setTimeout(resolve, 2000))
        return this.initialize(params)
      }
      return { success: false }
    }
  }

  /**
   * 对齐 yksAI setBase64 API（本地 WebGPU 推理）
   */
  async setBase64(params: SetBase64Params): Promise<SetBase64Response> {
    if (!this.initialized) {
      return { success: false }
    }

    try {
      const timeStamp = Date.now()
      const phase = this.resolveDetectPhase(params.phase)

      if (phase === 'yolo') {
        const yoloFlags = await this.inferenceRunner.runYoloOnly()
        this.lastYoloFlags = this.normalizeYoloFlags(yoloFlags)
        const detectionResult = this.yoloFlagsToDetectionResult(yoloFlags)
        const testParams = detectionResultToFrameTestParams(
          params.image_data,
          timeStamp,
          detectionResult
        )
        this.changeTestYoloOnly(testParams)
        return {
          success: true,
          detection_result: detectionResult,
          testParams
        }
      }

      if (phase === 'face') {
        const facePortraitFlags = await this.inferenceRunner.runFaceAndPortrait()
        const yoloBase = this.yoloFlagsToDetectionResult(this.lastYoloFlags || {})
        const detectionResult: DetectionResultFlags = {
          ...yoloBase,
          has_pitch: facePortraitFlags.has_pitch ?? yoloBase.has_pitch,
          has_yaw: facePortraitFlags.has_yaw ?? yoloBase.has_yaw,
          has_change_face: facePortraitFlags.has_change_face ?? yoloBase.has_change_face,
          has_out_bounds: facePortraitFlags.has_out_bounds ?? yoloBase.has_out_bounds
        }
        const testParams = detectionResultToFrameTestParams(
          params.image_data,
          timeStamp,
          detectionResult
        )
        while (this.reportDataList.length >= this.performanceConfig.reportDataMaxEntries) {
          this.reportDataList.shift()
        }
        this.reportDataList.push(testParams)
        this.changeTest(testParams)
        return {
          success: true,
          detection_result: detectionResult,
          testParams
        }
      }

      const detectionResult = await this.inferenceRunner.run()
      this.lastYoloFlags = {
        not_person: detectionResult.not_person,
        multi_person: detectionResult.multi_person,
        has_book: detectionResult.has_book,
        has_phone: detectionResult.has_phone
      }
      const testParams = detectionResultToFrameTestParams(
        params.image_data,
        timeStamp,
        detectionResult
      )

      while (this.reportDataList.length >= this.performanceConfig.reportDataMaxEntries) {
        this.reportDataList.shift()
      }
      this.reportDataList.push(testParams)
      this.changeTest(testParams)

      return {
        success: true,
        detection_result: detectionResult,
        testParams
      }
    } catch (error) {
      console.warn('[yks-ai-engine] setBase64 failed', error)
      this.onLog?.('ERROR', `检测失败: ${(error as Error).message || String(error)}`)
      return { success: false }
    }
  }

  /** Worker 返回的 YOLO flags，仅更新目标类告警（与 phase=yolo 一致） */
  async applyYoloFlags(params: {
    image_data: string
    flags: YoloDetectionFlags
  }): Promise<SetBase64Response> {
    if (!this.initialized) {
      return { success: false }
    }

    try {
      const timeStamp = Date.now()
      this.inferenceRunner.applyYoloDetectionState(params.flags)
      this.lastYoloFlags = params.flags
      const detectionResult = this.yoloFlagsToDetectionResult(params.flags)
      const testParams = detectionResultToFrameTestParams(
        params.image_data,
        timeStamp,
        detectionResult
      )
      while (this.reportDataList.length >= this.performanceConfig.reportDataMaxEntries) {
        this.reportDataList.shift()
      }
      this.reportDataList.push(testParams)
      this.changeTestYoloOnly(testParams)
      return {
        success: true,
        detection_result: detectionResult,
        testParams
      }
    } catch (error) {
      console.warn('[yks-ai-engine] applyYoloFlags failed', error)
      this.onLog?.('ERROR', `YOLO Worker 结果应用失败: ${(error as Error).message || String(error)}`)
      return { success: false }
    }
  }

  private resolveDetectPhase(phase?: DetectPhase): DetectPhase {
    return phase || 'full'
  }

  private yoloFlagsToDetectionResult(
    yoloFlags: Partial<DetectionResultFlags>
  ): DetectionResultFlags {
    return {
      not_person: yoloFlags.not_person || false,
      multi_person: yoloFlags.multi_person || false,
      has_book: yoloFlags.has_book || false,
      has_phone: yoloFlags.has_phone || false,
      has_pitch: false,
      has_yaw: false,
      has_change_face: false,
      has_out_bounds: false
    }
  }

  /** 仅处理 YOLO 四类告警（无人/多人/书/手机），object 阶段用 */
  changeTestYoloOnly(testParams: FrameTestParams): void {
    if (this.checkStatus.nobodyPC) {
      this.updateRangeTime('nobodyPC', testParams.nobodyPC)
    }
    if (this.checkStatus.multiplePersonPC) {
      this.updateRangeTime('multiplePersonPC', testParams.multiplePersonPC)
    }
    if (this.checkStatus.findBookPC) {
      this.updateRangeTime('findBookPC', testParams.findBookPC)
    }
    if (this.checkStatus.findPhonePC) {
      this.updateRangeTime('findPhonePC', testParams.findPhonePC)
    }
  }

  /** 根据本帧 FrameTestParams 更新 messageStatus 与上报倒计时（八种全开） */
  changeTest(testParams: FrameTestParams): void {
    if (this.checkStatus.nobodyPC) {
      this.updateRangeTime('nobodyPC', testParams.nobodyPC)
    }
    if (this.checkStatus.multiplePersonPC) {
      this.updateRangeTime('multiplePersonPC', testParams.multiplePersonPC)
    }
    if (this.checkStatus.findBookPC) {
      this.updateRangeTime('findBookPC', testParams.findBookPC)
    }
    if (this.checkStatus.findPhonePC) {
      this.updateRangeTime('findPhonePC', testParams.findPhonePC)
    }
    if (this.checkStatus.lowerHeadPC) {
      this.updateRangeTime('lowerHeadPC', testParams.lowerHeadPC)
    }
    if (this.checkStatus.turnheadPC) {
      this.updateRangeTime('turnheadPC', testParams.turnheadPC)
    }
    if (this.checkStatus.changePersonPC) {
      this.updateRangeTime('changePersonPC', testParams.changePersonPC)
    }
    if (this.checkStatus.rangeTestPC) {
      this.updateRangeTime('rangeTestPC', testParams.rangeTestPC)
    }
  }

  /** 单条告警：冷却期内只递减 rangeTimeIng；否则累计命中并可能触发上报 */
  updateRangeTime(key: DetectionFieldKey, isActive: boolean): void {
    this.messageStatus[key] = isActive
    if (this.rangeTimeIng[key] > 0) {
      this.rangeTimeIng[key] -= 1
    } else if (isActive) {
      if (this.checkTimeIng[key] > 0) {
        this.checkTimeIng[key] -= 1
      } else {
        this.saveAIMonitorBehavior(this.checkCode[key])
        this.checkTimeIng[key] = this.checkTime[key]
        if (this.getTrtcIsAnswer()) {
          this.rangeTimeIng[key] = this.rangeTime[key]
        }
      }
    } else {
      this.checkTimeIng[key] = this.checkTime[key]
    }
  }

  /** Web 端不调用 getSimilarity，直接回调上报 */
  saveAIMonitorBehavior(behaviorType: number): void {
    const list: BehaviorReportItem[] = this.reportDataList.slice(-10).map((item) => ({
      base64: item.base64,
      timeStamp: item.timeStamp,
      code: behaviorType
    }))

    if (!this.getTrtcIsAnswer()) {
      this.onLog?.('REPORT', `跳过上报（非答题页）code=${behaviorType}`)
      return
    }

    const fieldKey = DETECTION_FIELD_KEYS.find((key) => this.checkCode[key] === behaviorType)
    const msgLabel = fieldKey ? this.checkCodeMsg[fieldKey] : String(behaviorType)
    this.onLog?.('REPORT', `${msgLabel} (${behaviorType}) 触发上报，共 ${list.length} 条快照`)
    this.onBehaviorReport?.(list, behaviorType)
  }

  /** 退房或 disposeProctor：清空会话态，保留模型与 detectionConfig */
  resetSession(): void {
    this.initialized = false
    this.lastYoloFlags = null
    this.reportDataList = []
    this.resetCountdownState()
    this.inferenceRunner.setVideoContext(null)
  }

  /** WebGPU 永久不可用等：置 detectionDisabled 并销毁 Worker */
  private disableDetection(reason: string): void {
    if (!this.detectionDisabled || this.detectionDisabledReason !== reason) {
      this.onLog?.('WARN', reason)
    }
    this.detectionDisabled = true
    this.detectionDisabledReason = reason
    this.recognitionClient?.dispose()
    this.recognitionClient = null
  }

  private async loadMainThreadModels(modelId: YoloModelId): Promise<void> {
    await this.yoloModelService.loadModel(modelId, {
      onLog: (message) => this.onLog?.('MODEL', message)
    })
    await this.yoloModelService.ensureFaceModels()
    const graphModel = this.yoloModelService.model
    if (graphModel) {
      await warmupYoloGraphModel(graphModel)
    }
  }

  /** Worker 不可用时的主线程兜底，避免从未加载过 GraphModel */
  private async ensureMainThreadModelsForFallback(): Promise<void> {
    if (this.detectionDisabled || !this.currentModelId) {
      return
    }
    if (this.yoloModelService.model) {
      return
    }
    await this.loadMainThreadModels(this.currentModelId)
  }

  private async syncMasterFaceToRecognitionWorker(): Promise<void> {
    if (!this.recognitionClient?.isActive) {
      return
    }
    const resolved = this.masterFaceBase64 || this.masterFaceUrl
    if (!resolved) {
      await this.recognitionClient.setMasterFace({ clear: true })
      return
    }
    if (this.inferenceRunner.hasMasterFace) {
      const descriptor = this.inferenceRunner.getMasterDescriptor()
      if (descriptor) {
        await this.recognitionClient.setMasterFace({ descriptor })
        return
      }
    }
    await this.recognitionClient.setMasterFace({ imageBase64: resolved })
  }

  /** boot 期内或未到 faceDetectEveryYoloCycles 倍数时不跑 portrait */
  private shouldRunPortraitPhase(): boolean {
    if (Date.now() - this.proctorBootStartedAt < YOLOV_PERFORMANCE.bootYoloOnlyDurationMs) {
      return false
    }
    if (this.recognitionClient?.busy) {
      return false
    }
    const every = YOLOV_PERFORMANCE.faceDetectEveryYoloCycles
    if (every <= 0) {
      return true
    }
    return this.yoloCycleCount > 0 && this.yoloCycleCount % every === 0
  }

  /** 按 changeFaceDetectEveryPortraitCycles 决定是否在本帧算换人 descriptor */
  private shouldRunChangeFaceDescriptor(): boolean {
    const every = YOLOV_PERFORMANCE.changeFaceDetectEveryPortraitCycles
    if (every <= 0) {
      return true
    }
    return this.portraitCycleCount === 0 || this.portraitCycleCount % every === 0
  }

  /** changePersonPC 开关且已配置基准人脸时，Worker/portrait 才跑换人 */
  private enableChangeFaceRecognition(): boolean {
    return Boolean(
      this.checkStatus.changePersonPC &&
        (this.masterFaceBase64 || this.masterFaceUrl)
    )
  }

  private getFenceRect(): FenceRect {
    return (
      this.cachedFence || {
        x: 0,
        y: 0,
        width: this.cachedCanvasWidth,
        height: this.cachedCanvasHeight
      }
    )
  }

  /** object 阶段：Worker tryDetectObjectBusy 或主线程 setBase64(phase=yolo) */
  private async detectObjectFrame(
    bitmap: ImageBitmap,
    imageData: string
  ): Promise<ProctorDetectFrameResult> {
    if (this.recognitionClient?.isActive) {
      try {
        const workerResult = await this.recognitionClient.tryDetectObjectBusy(bitmap)
        if (workerResult === PROCTOR_WORKER_BUSY) {
          throw new Error(PROCTOR_WORKER_BUSY)
        }
        const response = await this.applyYoloFlags({
          image_data: imageData,
          flags: workerResult
        })
        return {
          success: response.success,
          phase: 'object' as const,
          detection_result: response.detection_result,
          testParams: response.testParams
        }
      } catch (error) {
        if ((error as Error).message === PROCTOR_WORKER_BUSY) {
          throw error
        }
        this.recognitionClient.recordFailure(error as Error)
        this.onLog?.(
          'WARN',
          `Worker 目标检测失败，本帧跳过: ${(error as Error).message || String(error)}`
        )
      }
    }
    this.closeBitmap(bitmap)
    await this.ensureMainThreadModelsForFallback()
    const response = await this.setBase64({ image_data: imageData, phase: 'yolo' })
    return {
      success: response.success,
      phase: 'object',
      detection_result: response.detection_result,
      testParams: response.testParams
    }
  }

  /** portrait 阶段：Worker detectPortrait 或主线程 setBase64(phase=face) */
  private async detectPortraitFrame(
    bitmap: ImageBitmap,
    imageData: string
  ): Promise<ProctorDetectFrameResult> {
    this.portraitCycleCount += 1

    if (this.recognitionClient?.isActive && this.cachedCanvasWidth > 0) {
      try {
        const detectionResult = await this.recognitionClient.detectPortrait({
          bitmap,
          lastYoloFlags: this.normalizeYoloFlags(this.lastYoloFlags),
          fence: this.getFenceRect(),
          canvasWidth: this.cachedCanvasWidth,
          canvasHeight: this.cachedCanvasHeight,
          enableChangeFace: this.enableChangeFaceRecognition(),
          runChangeFaceDescriptor: this.shouldRunChangeFaceDescriptor()
        })
        const testParams = detectionResultToFrameTestParams(
          imageData,
          Date.now(),
          detectionResult
        )
        while (this.reportDataList.length >= this.performanceConfig.reportDataMaxEntries) {
          this.reportDataList.shift()
        }
        this.reportDataList.push(testParams)
        this.changeTest(testParams)
        this.inferenceRunner.applyYoloDetectionState(this.normalizeYoloFlags(this.lastYoloFlags))
        return {
          success: true,
          phase: 'portrait',
          detection_result: detectionResult,
          testParams
        }
      } catch (error) {
        this.closeBitmap(bitmap)
        this.recognitionClient.recordFailure(error as Error)
        this.onLog?.(
          'WARN',
          `Worker 人像检测失败，本帧跳过: ${(error as Error).message || String(error)}`
        )
        return { success: true, phase: 'skipped', skipReason: 'busy' }
      }
    } else {
      this.closeBitmap(bitmap)
    }

    await this.ensureMainThreadModelsForFallback()
    const response = await this.setBase64({ image_data: imageData, phase: 'face' })
    return {
      success: response.success,
      phase: 'portrait',
      detection_result: response.detection_result,
      testParams: response.testParams
    }
  }

  /** staggerYoloAndFace=false 时单帧全量 detect-full */
  private async detectFullFrame(
    bitmap: ImageBitmap,
    imageData: string
  ): Promise<ProctorDetectFrameResult> {
    if (this.recognitionClient?.isActive && this.cachedCanvasWidth > 0) {
      try {
        const detectionResult = await this.recognitionClient.detectFull({
          bitmap,
          fence: this.getFenceRect(),
          canvasWidth: this.cachedCanvasWidth,
          canvasHeight: this.cachedCanvasHeight,
          enableChangeFace: this.enableChangeFaceRecognition(),
          runChangeFaceDescriptor: this.shouldRunChangeFaceDescriptor()
        })
        this.lastYoloFlags = {
          not_person: detectionResult.not_person,
          multi_person: detectionResult.multi_person,
          has_book: detectionResult.has_book,
          has_phone: detectionResult.has_phone
        }
        this.inferenceRunner.applyYoloDetectionState(this.lastYoloFlags)
        const testParams = detectionResultToFrameTestParams(
          imageData,
          Date.now(),
          detectionResult
        )
        while (this.reportDataList.length >= this.performanceConfig.reportDataMaxEntries) {
          this.reportDataList.shift()
        }
        this.reportDataList.push(testParams)
        this.changeTest(testParams)
        return {
          success: true,
          phase: 'portrait',
          detection_result: detectionResult,
          testParams
        }
      } catch (error) {
        this.recognitionClient.recordFailure(error as Error)
        this.onLog?.(
          'WARN',
          `Worker 全量检测失败，本帧跳过: ${(error as Error).message || String(error)}`
        )
        this.closeBitmap(bitmap)
        return { success: true, phase: 'skipped', skipReason: 'busy' }
      }
    } else {
      this.closeBitmap(bitmap)
    }
    await this.ensureMainThreadModelsForFallback()
    const response = await this.setBase64({ image_data: imageData, phase: 'full' })
    return {
      success: response.success,
      phase: 'portrait',
      detection_result: response.detection_result,
      testParams: response.testParams
    }
  }

  /** 从完整结果或 null 抽出四类 YOLO 标志，供 Worker portrait 入参 */
  private normalizeYoloFlags(flags: Partial<DetectionResultFlags> | null): YoloDetectionFlags {
    return {
      not_person: Boolean(flags?.not_person),
      multi_person: Boolean(flags?.multi_person),
      has_book: Boolean(flags?.has_book),
      has_phone: Boolean(flags?.has_phone)
    }
  }

  private closeBitmap(bitmap?: ImageBitmap): void {
    if (!bitmap || typeof bitmap.close !== 'function') {
      return
    }
    try {
      bitmap.close()
    } catch (error) {
      console.warn('[yks-ai-engine] close bitmap', error)
    }
  }

  /** 用 createDefaultDetectionData 刷新 detectionConfig 与 checkTime/rangeTime/checkStatus */
  private syncDetectionConfigFromDefaults(): void {
    const defaults = createDefaultDetectionData()
    this.detectionConfig = defaults
    this.inferenceRunner.setDetectionConfig(defaults)
    DETECTION_FIELD_KEYS.forEach((key) => {
      this.checkTime[key] = defaults[key].check
      this.rangeTime[key] = defaults[key].range
      this.checkStatus[key] = defaults[key].switch
    })
  }

  /** 初始化或 resetSession 时重置各告警倒计时与 messageStatus */
  private resetCountdownState(): void {
    DETECTION_FIELD_KEYS.forEach((key) => {
      this.checkTimeIng[key] = this.checkTime[key]
      this.rangeTimeIng[key] = 0
      this.messageStatus[key] = false
    })
  }

  /**
   * 扩展启动预热：仅加载 Worker + 跑若干次 object 推理，不触发 changeTest/上报。
   */
  async runPrewarm(modelId: YoloModelId, frameCount: number): Promise<void> {
    if (this.detectionDisabled) {
      return
    }
    await this.bootstrapModels(modelId)
    if (!this.recognitionWorkerPreferred) {
      await this.loadMainThreadModels(modelId)
      const graphModel = this.yoloModelService.model
      const canvas = document.createElement('canvas')
      canvas.width = YOLOV_PERFORMANCE.yoloInputSize
      canvas.height = YOLOV_PERFORMANCE.yoloInputSize
      if (graphModel) {
        await warmupYoloGraphModel(graphModel, canvas)
      }
      return
    }

    this.recognitionClient = new ProctorRecognitionWorkerClient({
      onLog: (tag, message) => this.onLog?.(tag, message)
    })
    this.recognitionClient.resetFailures()
    try {
      await this.recognitionClient.init(modelId)
    } catch (error) {
      this.recognitionClient.markDisabled()
      this.onLog?.('WARN', `预热 Worker 初始化失败: ${(error as Error).message}`)
      return
    }

    const warmupCanvas = document.createElement('canvas')
    warmupCanvas.width = YOLOV_PERFORMANCE.yoloInputSize
    warmupCanvas.height = YOLOV_PERFORMANCE.yoloInputSize
    const ctx = warmupCanvas.getContext('2d')
    if (ctx) {
      ctx.fillStyle = '#808080'
      ctx.fillRect(0, 0, warmupCanvas.width, warmupCanvas.height)
    }

    const cycles = Math.max(1, frameCount)
    for (let cycleIndex = 0; cycleIndex < cycles; cycleIndex += 1) {
      const bitmap = await createImageBitmap(warmupCanvas)
      try {
        await this.recognitionClient.tryDetectObjectBusy(bitmap)
      } catch (error) {
        this.onLog?.('WARN', `预热帧失败: ${(error as Error).message}`)
      }
    }
    this.onLog?.('MODEL', `预热完成（${cycles} 帧 object）`)
  }
}
