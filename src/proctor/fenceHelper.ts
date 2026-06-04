/**
 * 检测围栏（画面中央矩形）计算
 */

import { YOLOV_PERFORMANCE } from '@/yolo/model'
import type { FenceRect } from '@/yolo/types'

export type FenceLayout = FenceRect & {
  canvasWidth: number
  canvasHeight: number
}

/**
 * 按画布尺寸与配置比例计算居中围栏
 */
export function computeFenceLayout(canvasWidth: number, canvasHeight: number): FenceLayout {
  const fenceWidth = Math.round(canvasWidth * YOLOV_PERFORMANCE.fenceWidthRatio)
  const fenceHeight = Math.round(canvasHeight * YOLOV_PERFORMANCE.fenceHeightRatio)
  const fenceX = Math.round((canvasWidth - fenceWidth) / 2)
  const fenceY = Math.round((canvasHeight - fenceHeight) / 2)

  return {
    canvasWidth,
    canvasHeight,
    x: fenceX,
    y: fenceY,
    width: fenceWidth,
    height: fenceHeight
  }
}

/** 仅围栏矩形，供引擎 initProctor 使用 */
export function toFenceRect(layout: FenceLayout): FenceRect {
  return {
    x: layout.x,
    y: layout.y,
    width: layout.width,
    height: layout.height
  }
}
