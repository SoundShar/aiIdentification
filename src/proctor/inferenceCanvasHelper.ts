/**
 * 推理用离屏 canvas：从 video 抽帧并缩放到 inferenceSourceMaxWidth
 */

import { YOLOV_PERFORMANCE } from '@/yolo/model'

export class InferenceCanvasHelper {
  private inferenceCanvas: HTMLCanvasElement | null = null
  private inferenceContext: CanvasRenderingContext2D | null = null

  /** 按显示画布尺寸调整推理 canvas 大小 */
  resizeForDisplaySize(displayWidth: number, displayHeight: number): HTMLCanvasElement {
    const canvas = this.ensureCanvas()
    const maxWidth = YOLOV_PERFORMANCE.inferenceSourceMaxWidth
    const scale = Math.min(1, maxWidth / displayWidth)
    const inferenceWidth = Math.round(displayWidth * scale)
    const inferenceHeight = Math.round(displayHeight * scale)

    if (canvas.width !== inferenceWidth || canvas.height !== inferenceHeight) {
      canvas.width = inferenceWidth
      canvas.height = inferenceHeight
    }
    return canvas
  }

  /** 将 video 当前帧绘制到推理 canvas */
  syncFromVideo(video: HTMLVideoElement, displayWidth: number, displayHeight: number): HTMLCanvasElement {
    const canvas = this.resizeForDisplaySize(displayWidth, displayHeight)
    const ctx = this.inferenceContext
    if (!ctx) {
      return canvas
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    return canvas
  }

  getCanvas(): HTMLCanvasElement | null {
    return this.inferenceCanvas
  }

  private ensureCanvas(): HTMLCanvasElement {
    if (!this.inferenceCanvas) {
      this.inferenceCanvas = document.createElement('canvas')
      this.inferenceContext = this.inferenceCanvas.getContext('2d', {
        willReadFrequently: true
      })
    }
    return this.inferenceCanvas
  }
}
