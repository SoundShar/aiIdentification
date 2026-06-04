/**
 * 从显示 canvas 生成上报用 JPEG base64
 */

import { YOLOV_PERFORMANCE } from '@/yolo/model'

/** 复用离屏 canvas，避免每帧 new */
export class SnapshotHelper {
  private snapshotCanvas: HTMLCanvasElement | null = null
  private snapshotContext: CanvasRenderingContext2D | null = null

  /**
   * 将源 canvas 缩放到 snapshotMaxWidth 后导出 JPEG
   */
  captureJpegFromCanvas(sourceCanvas: HTMLCanvasElement): string {
    const maxWidth = YOLOV_PERFORMANCE.snapshotMaxWidth
    const sourceWidth = sourceCanvas.width
    const sourceHeight = sourceCanvas.height
    const scale = Math.min(1, maxWidth / sourceWidth)
    const targetWidth = Math.round(sourceWidth * scale)
    const targetHeight = Math.round(sourceHeight * scale)

    this.ensureSnapshotCanvas(targetWidth, targetHeight)
    const ctx = this.snapshotContext
    const canvas = this.snapshotCanvas
    if (!ctx || !canvas) {
      return ''
    }

    ctx.drawImage(sourceCanvas, 0, 0, targetWidth, targetHeight)
    return canvas.toDataURL('image/jpeg', YOLOV_PERFORMANCE.snapshotJpegQuality)
  }

  private ensureSnapshotCanvas(width: number, height: number): void {
    if (!this.snapshotCanvas) {
      this.snapshotCanvas = document.createElement('canvas')
      this.snapshotContext = this.snapshotCanvas.getContext('2d', {
        willReadFrequently: true
      })
    }
    const canvas = this.snapshotCanvas
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
  }
}
