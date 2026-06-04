<template>
  <div class="ai-proctor-page">
    <el-card class="ai-proctor-config-card" shadow="never">
      <div slot="header" class="ai-proctor-card-header">
        <span>AI 监考识别（WebGPU）</span>
        <span class="ai-proctor-backend-tag">后端: {{ backendLabel }}</span>
      </div>

      <el-alert
        class="ai-proctor-alert"
        type="info"
        :closable="false"
        title="需 Chrome/Edge 113+ 且支持 WebGPU；摄像头需 HTTPS 或 localhost"
      />

      <el-form label-width="100px">
        <el-form-item label="YOLO 模型">
          <el-select
            v-model="selectedYoloModelId"
            :disabled="isAnalysisRunning || isModelSwitching"
            placeholder="选择模型"
            @change="handleYoloModelChange"
          >
            <el-option
              v-for="modelItem in yoloModelOptions"
              :key="modelItem.id"
              :label="modelItem.label"
              :value="modelItem.id"
            />
          </el-select>
        </el-form-item>
        <el-form-item label="摄像头">
          <el-select
            v-model="selectedCameraId"
            :disabled="isAnalysisRunning || isSwitchingCamera"
            placeholder="选择摄像头"
            filterable
            class="ai-proctor-camera-select"
            @visible-change="handleCameraSelectVisibleChange"
          >
            <el-option
              v-for="cameraItem in cameraDeviceList"
              :key="cameraItem.deviceId"
              :label="cameraItem.label"
              :value="cameraItem.deviceId"
            />
          </el-select>
          <el-button
            type="text"
            class="ai-proctor-refresh-camera-btn"
            :disabled="isAnalysisRunning || isSwitchingCamera"
            @click="handleRefreshCameraList"
          >
            刷新设备
          </el-button>
        </el-form-item>
        <el-form-item label="基准人脸">
          <input
            ref="baselineFileInputRef"
            type="file"
            accept="image/*"
            class="ai-proctor-baseline-input"
            @change="handleBaselineFileChange"
          />
        </el-form-item>
      </el-form>

      <div class="ai-proctor-actions">
        <el-button
          type="primary"
          :loading="isStarting"
          :disabled="isAnalysisRunning"
          @click="handleStartAnalysis"
        >
          开始 AI 分析
        </el-button>
        <el-button :loading="isStopping" :disabled="!isAnalysisRunning" @click="handleStopAnalysis">
          停止分析
        </el-button>
        <el-button
          type="success"
          :disabled="!isAnalysisRunning"
          @click="handleCaptureBaselineFromVideo"
        >
          拍照设为换人基准
        </el-button>
        <el-button
          :loading="isSwitchingCamera"
          :disabled="!isAnalysisRunning || cameraDeviceList.length < 2"
          @click="handleSwitchCamera"
        >
          切换摄像头
        </el-button>
      </div>
      <p class="ai-proctor-status-text">{{ statusText }}</p>
    </el-card>

    <div class="ai-proctor-main-layout">
      <div
        class="ai-proctor-video-panel"
        :style="{ width: displayWidth + 'px', height: displayHeight + 'px' }"
      >
        <video
          ref="previewVideoRef"
          class="ai-proctor-preview-video"
          autoplay
          muted
          playsinline
        />
        <canvas ref="displayCanvasRef" class="ai-proctor-display-canvas" />
        <div class="ai-proctor-message-list">
          <div
            v-for="messageItem in aiEngine.messageList"
            :key="messageItem.type"
            v-show="aiEngine.messageStatus[messageItem.type]"
            class="ai-proctor-message-tag"
          >
            {{ messageItem.label }}
          </div>
        </div>
        <div
          v-show="fenceLayout !== null"
          class="ai-proctor-fence-outline"
          :style="fenceOutlineStyle"
        />
      </div>

      <el-card class="ai-proctor-log-card" shadow="never">
        <div slot="header" class="ai-proctor-card-header">
          <span>运行日志</span>
          <el-button type="text" @click="handleClearLogs">清空</el-button>
        </div>
        <div class="ai-proctor-log-panel">
          <div v-for="(logItem, logIndex) in runtimeLogs" :key="logIndex" class="ai-proctor-log-line">
            <span class="ai-proctor-log-time">{{ logItem.timestamp }}</span>
            <span>{{ logItem.message }}</span>
          </div>
        </div>
      </el-card>
    </div>
  </div>
</template>

<script lang="ts">
import { Component, Vue } from 'vue-property-decorator'
import * as tf from '@tensorflow/tfjs'
import { YksAiProctorEngine } from '@/yolo/engine'
import {
  getSelectedModelId,
  YoloModelService,
  YOLO_MODEL_OPTIONS,
  YOLOV_PERFORMANCE
} from '@/yolo/model'
import type { YoloModelId } from '@/yolo/types'
import { CameraDeviceService, CameraDeviceOption } from '@/services/cameraDeviceService'
import { computeFenceLayout, toFenceRect, FenceLayout } from '@/proctor/fenceHelper'
import { InferenceCanvasHelper } from '@/proctor/inferenceCanvasHelper'
import { ProctorLoopController } from '@/proctor/proctorLoopController'
import { SnapshotHelper } from '@/proctor/snapshotHelper'

type RuntimeLogItem = {
  timestamp: string
  message: string
}

@Component
export default class AiProctorPage extends Vue {
  /** 摄像头枚举与预览 */
  private cameraService = new CameraDeviceService()

  /** YOLO / face-api 模型加载 */
  private yoloModelService = new YoloModelService()

  /** AI 监考主引擎 */
  private aiEngine = new YksAiProctorEngine({
    yoloModelService: this.yoloModelService,
    performanceConfig: YOLOV_PERFORMANCE,
    onLog: (tag, message) => this.appendRuntimeLog(tag, message),
    onBehaviorReport: (list, behaviorType) => {
      console.debug('[ai-proctor][BEHAVIOR]', behaviorType, list.length)
    },
    getTrtcIsAnswer: () => true
  })

  private loopController: ProctorLoopController | null = null
  private inferenceCanvasHelper = new InferenceCanvasHelper()
  private snapshotHelper = new SnapshotHelper()

  private isStarting = false
  private isStopping = false
  private isAnalysisRunning = false
  private isModelSwitching = false
  private isSwitchingCamera = false
  private modelsReady = false

  private cameraDeviceList: CameraDeviceOption[] = []
  private selectedCameraId = ''
  private masterFaceDataUrl: string | null = null

  private displayWidth = YOLOV_PERFORMANCE.aiCanvasWidth
  private displayHeight = YOLOV_PERFORMANCE.aiCanvasHeight
  private selectedYoloModelId: YoloModelId = getSelectedModelId()
  private yoloModelOptions = YOLO_MODEL_OPTIONS

  private backendLabel = '未初始化'
  private statusText = '正在初始化 WebGPU 与模型…'
  private runtimeLogs: RuntimeLogItem[] = []
  private fenceLayout: FenceLayout | null = null

  /** 围栏虚线框样式 */
  get fenceOutlineStyle(): Record<string, string> {
    const layout = this.fenceLayout
    if (!layout) {
      return {}
    }
    return {
      left: `${layout.x}px`,
      top: `${layout.y}px`,
      width: `${layout.width}px`,
      height: `${layout.height}px`
    }
  }

  created(): void {
    this.bootstrapModels()
    this.handleRefreshCameraList()
  }

  beforeDestroy(): void {
    this.handleStopAnalysis()
    this.aiEngine.disposeModels()
  }

  /** 应用启动时预加载模型 */
  private async bootstrapModels(): Promise<void> {
    try {
      await this.aiEngine.bootstrapModels(this.selectedYoloModelId)
      this.backendLabel = tf.getBackend() || '未启用'
      this.modelsReady = true
      if (this.aiEngine.isDetectionDisabled) {
        this.statusText = 'WebGPU 不可用，AI 检测已关闭'
        this.appendRuntimeLog('WARN', this.aiEngine.detectionDisabledMessage || 'WebGPU 不可用')
      } else if (this.aiEngine.usesRecognitionWorker || this.backendLabel === 'webgpu') {
        this.statusText = `模型就绪（${this.selectedYoloModelId} / WebGPU）`
        this.appendRuntimeLog('MODEL', `WebGPU 后端: ${this.backendLabel}`)
      } else {
        this.statusText = `模型就绪（${this.selectedYoloModelId}）`
        this.appendRuntimeLog('MODEL', `检测后端: ${this.backendLabel}`)
      }
    } catch (error) {
      this.modelsReady = true
      this.backendLabel = '检测关闭'
      this.statusText = 'AI 检测初始化失败，已关闭检测'
      const message = (error as Error).message || String(error)
      this.appendRuntimeLog('WARN', `AI 检测已关闭: ${message}`)
    }
  }

  private appendRuntimeLog(tag: string, message: string): void {
    const timeLabel = new Date().toLocaleTimeString('zh-CN', { hour12: false })
    this.runtimeLogs.unshift({ timestamp: `[${tag}] ${timeLabel}`, message })
    if (this.runtimeLogs.length > 200) {
      this.runtimeLogs.pop()
    }
    console.info(`[ai-proctor][${tag}]`, message)
  }

  private handleClearLogs(): void {
    this.runtimeLogs = []
  }

  private async handleYoloModelChange(modelId: YoloModelId): Promise<void> {
    if (this.isModelSwitching) {
      return
    }
    this.isModelSwitching = true
    const wasRunning = this.isAnalysisRunning
    try {
      if (wasRunning) {
        this.loopController?.stopLoops()
      }
      this.statusText = `正在切换模型 ${modelId}…`
      await this.aiEngine.switchModel(modelId)
      this.selectedYoloModelId = modelId
      this.appendRuntimeLog('MODEL', `已切换至 ${modelId}`)
      if (wasRunning) {
        await this.startAnalysisLoops()
      }
      this.statusText = `当前模型: ${modelId}`
    } catch (error) {
      this.appendRuntimeLog('ERROR', `切换模型失败: ${(error as Error).message}`)
      this.$message.error('模型切换失败')
    } finally {
      this.isModelSwitching = false
    }
  }

  private async handleStartAnalysis(): Promise<void> {
    if (!this.modelsReady) {
      this.$message.warning('模型尚未就绪，请稍后重试')
      return
    }

    this.isStarting = true
    try {
      const videoElement = this.$refs.previewVideoRef as HTMLVideoElement
      await this.cameraService.startPreview(videoElement, this.selectedCameraId)
      await this.waitForVideoReady(videoElement)

      this.isAnalysisRunning = true
      await this.startAnalysisLoops()
      this.appendRuntimeLog('CAMERA', '摄像头预览与 AI 分析已启动')
      this.$message.success('AI 分析已启动')
    } catch (error) {
      console.error('[ai-proctor] start failed', error)
      this.cameraService.stopPreview()
      this.$message.error((error as Error).message || '启动失败')
    } finally {
      this.isStarting = false
    }
  }

  private async startAnalysisLoops(): Promise<void> {
    const videoElement = this.$refs.previewVideoRef as HTMLVideoElement
    const displayCanvas = this.$refs.displayCanvasRef as HTMLCanvasElement

    const layout = computeFenceLayout(this.displayWidth, this.displayHeight)
    this.fenceLayout = layout
    const fence = toFenceRect(layout)

    const inferenceCanvas = this.inferenceCanvasHelper.syncFromVideo(
      videoElement,
      this.displayWidth,
      this.displayHeight
    )

    const initResult = await this.aiEngine.initProctor({
      modelId: this.selectedYoloModelId,
      fence,
      canvasWidth: this.displayWidth,
      canvasHeight: this.displayHeight,
      video: videoElement,
      inferenceCanvas,
      aiConfig: this.aiEngine.thresholdLevel,
      masterFace: this.masterFaceDataUrl || undefined
    })

    if (!initResult.success) {
      throw new Error('AI 引擎初始化失败')
    }

    if (this.loopController) {
      this.loopController.stopLoops()
    }

    this.loopController = new ProctorLoopController({
      aiEngine: this.aiEngine,
      displayWidth: this.displayWidth,
      displayHeight: this.displayHeight,
      drawFps: YOLOV_PERFORMANCE.drawFps,
      detectIntervalMs: YOLOV_PERFORMANCE.detectIntervalMs,
      onLog: (tag, message) => this.appendRuntimeLog(tag, message),
      onStatusText: (text) => {
        this.statusText = text
      }
    })

    this.loopController.bindMediaContext({
      video: videoElement,
      displayCanvas,
      fence
    })
    this.loopController.startLoops()
  }

  private async handleStopAnalysis(): Promise<void> {
    if (this.isStopping) {
      return
    }
    this.isStopping = true
    try {
      this.loopController?.stopLoops()
      this.loopController = null
      this.cameraService.stopPreview()
      this.isAnalysisRunning = false
      this.fenceLayout = null
      this.statusText = '分析已停止'
      this.appendRuntimeLog('CAMERA', '已停止摄像头与 AI 检测')
    } finally {
      this.isStopping = false
    }
  }

  private async handleRefreshCameraList(): Promise<void> {
    try {
      const devices = await this.cameraService.listCameraDevices()
      this.cameraDeviceList = devices
      if (!devices.length) {
        this.selectedCameraId = ''
        return
      }
      const stillValid = devices.some((item) => item.deviceId === this.selectedCameraId)
      if (!stillValid) {
        this.selectedCameraId = devices[0].deviceId
      }
    } catch (error) {
      console.warn('[ai-proctor] refresh camera list failed', error)
      this.appendRuntimeLog('CAMERA', `刷新摄像头列表失败: ${(error as Error).message}`)
    }
  }

  private handleCameraSelectVisibleChange(visible: boolean): void {
    if (visible) {
      this.handleRefreshCameraList()
    }
  }

  private async handleSwitchCamera(): Promise<void> {
    if (!this.isAnalysisRunning || this.isSwitchingCamera) {
      return
    }
    this.isSwitchingCamera = true
    try {
      const videoElement = this.$refs.previewVideoRef as HTMLVideoElement
      const nextId = await this.cameraService.switchToNextCamera(
        videoElement,
        this.cameraDeviceList,
        this.selectedCameraId
      )
      this.selectedCameraId = nextId
      await this.waitForVideoReady(videoElement)
      this.loopController?.refreshInferenceContext()
      const label =
        this.cameraDeviceList.find((item) => item.deviceId === nextId)?.label || nextId
      this.appendRuntimeLog('CAMERA', `已切换摄像头: ${label}`)
      this.$message.success(`已切换至 ${label}`)
    } catch (error) {
      this.$message.error((error as Error).message || '切换摄像头失败')
      this.appendRuntimeLog('ERROR', `切换摄像头失败: ${(error as Error).message}`)
    } finally {
      this.isSwitchingCamera = false
    }
  }

  private async waitForVideoReady(videoElement: HTMLVideoElement): Promise<void> {
    for (let attempt = 0; attempt < 40; attempt += 1) {
      if (videoElement.videoWidth > 0 && videoElement.readyState >= 2) {
        return
      }
      await new Promise((resolve) => setTimeout(resolve, 150))
    }
    throw new Error('摄像头画面未就绪')
  }

  private async applyMasterFaceAndReinit(): Promise<void> {
    this.aiEngine.setMasterFace(this.masterFaceDataUrl)
    await this.aiEngine.reloadMasterFaceDescriptor()
  }

  private handleBaselineFileChange(event: Event): void {
    const inputElement = event.target as HTMLInputElement
    const file = inputElement.files && inputElement.files[0]
    if (!file) {
      return
    }
    const reader = new FileReader()
    reader.onload = () => {
      this.masterFaceDataUrl = String(reader.result || '')
      this.applyMasterFaceAndReinit()
      this.$message.success('基准图已加载')
    }
    reader.readAsDataURL(file)
  }

  private async handleCaptureBaselineFromVideo(): Promise<void> {
    const displayCanvas = this.$refs.displayCanvasRef as HTMLCanvasElement
    if (!displayCanvas || !displayCanvas.width) {
      this.$message.warning('画布未就绪')
      return
    }
    this.masterFaceDataUrl = this.snapshotHelper.captureJpegFromCanvas(displayCanvas)
    await this.applyMasterFaceAndReinit()
    this.$message.success('已从当前画面设置换人基准')
  }
}
</script>

<style lang="scss" scoped>
.ai-proctor-page {
  padding: 16px;
  min-height: 100vh;
  background: #f5f6f8;
}

.ai-proctor-config-card {
  margin-bottom: 16px;
}

.ai-proctor-card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.ai-proctor-backend-tag {
  font-size: 12px;
  color: #606266;
}

.ai-proctor-alert {
  margin-bottom: 12px;
}

.ai-proctor-actions {
  margin-top: 8px;
}

.ai-proctor-status-text {
  margin-top: 12px;
  color: #606266;
  font-size: 13px;
}

.ai-proctor-camera-select {
  width: 280px;
  margin-right: 8px;
}

.ai-proctor-refresh-camera-btn {
  padding-left: 4px;
}

.ai-proctor-baseline-input {
  display: block;
}

.ai-proctor-main-layout {
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
}

.ai-proctor-video-panel {
  position: relative;
  background: #000;
  flex-shrink: 0;
  overflow: hidden;
}

.ai-proctor-preview-video {
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.ai-proctor-display-canvas {
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  z-index: 2;
}

.ai-proctor-message-list {
  position: absolute;
  left: 12px;
  top: 12px;
  z-index: 3;
}

.ai-proctor-message-tag {
  background: rgba(255, 106, 112, 0.9);
  color: #fff;
  padding: 6px 10px;
  border-radius: 4px;
  margin-bottom: 6px;
  font-size: 14px;
}

.ai-proctor-fence-outline {
  position: absolute;
  border: 2px dashed rgba(64, 158, 255, 0.8);
  pointer-events: none;
  z-index: 4;
  box-sizing: border-box;
}

.ai-proctor-log-card {
  flex: 1;
  min-width: 320px;
}

.ai-proctor-log-panel {
  max-height: 520px;
  overflow-y: auto;
  font-size: 12px;
  line-height: 1.5;
}

.ai-proctor-log-line {
  padding: 4px 0;
  border-bottom: 1px solid #ebeef5;
}

.ai-proctor-log-time {
  color: #909399;
  margin-right: 8px;
}
</style>
