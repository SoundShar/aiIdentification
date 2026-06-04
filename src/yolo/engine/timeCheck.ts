/**
 * 八种告警字段的泛型状态桶（TimeCheck）
 */

import type { DetectionFieldKey, TimeCheckValues } from '../types'

/**
 * 按 DetectionFieldKey 存同类型值。
 * 引擎内用于 checkTime、messageStatus、thresholdLevel 等并行状态。
 */
export class TimeCheck<T> implements TimeCheckValues<T> {
  rangeTestPC: T
  lowerHeadPC: T
  turnheadPC: T
  findPhonePC: T
  findBookPC: T
  multiplePersonPC: T
  nobodyPC: T
  changePersonPC: T

  constructor(option: TimeCheckValues<T>) {
    this.rangeTestPC = option.rangeTestPC
    this.lowerHeadPC = option.lowerHeadPC
    this.turnheadPC = option.turnheadPC
    this.findPhonePC = option.findPhonePC
    this.findBookPC = option.findBookPC
    this.multiplePersonPC = option.multiplePersonPC
    this.nobodyPC = option.nobodyPC
    this.changePersonPC = option.changePersonPC
  }

  /** 按告警键读取 */
  get(key: DetectionFieldKey): T {
    return this[key]
  }

  /** 按告警键写入 */
  set(key: DetectionFieldKey, value: T): void {
    this[key] = value
  }
}

/** 八个字段使用同一初值 */
export const createTimeCheck = <T>(value: T): TimeCheck<T> =>
  new TimeCheck({
    rangeTestPC: value,
    lowerHeadPC: value,
    turnheadPC: value,
    findPhonePC: value,
    findBookPC: value,
    multiplePersonPC: value,
    nobodyPC: value,
    changePersonPC: value
  })
