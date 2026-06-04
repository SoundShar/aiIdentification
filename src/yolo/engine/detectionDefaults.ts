/**
 * 默认检测阈值与 DetectionResultFlags → FrameTestParams 转换
 */

import { DETECTION_FIELD_KEYS, DETECTION_FIELD_META, DETECTION_RESULT_TO_FIELD } from '../meta'
import type {
  DetectionDataMap,
  DetectionFieldKey,
  DetectionResultFlags,
  FrameTestParams
} from '../types'
import { TimeCheck } from './timeCheck'

const createParameter = (fieldKey: DetectionFieldKey) => {
  const meta = DETECTION_FIELD_META[fieldKey]
  return {
    range: 5,
    check: 3,
    switch: true,
    prompt: meta.label,
    rangeTime: 0,
    checkTime: 0,
    code: meta.code,
    timeStamp: 0
  }
}

/** 各告警默认 range / check / switch */
export const createDefaultDetectionData = (): DetectionDataMap => {
  const map = {} as DetectionDataMap
  DETECTION_FIELD_KEYS.forEach((fieldKey) => {
    map[fieldKey] = createParameter(fieldKey)
  })
  return map
}

/** 由 meta 构建上报行为码 TimeCheck */
export const buildCodeTimeCheck = (): TimeCheck<number> => {
  const values = {} as Record<DetectionFieldKey, number>
  DETECTION_FIELD_KEYS.forEach((fieldKey) => {
    values[fieldKey] = DETECTION_FIELD_META[fieldKey].code
  })
  return new TimeCheck(values)
}

/** 由 meta 构建中文文案 TimeCheck */
export const buildLabelTimeCheck = (): TimeCheck<string> => {
  const values = {} as Record<DetectionFieldKey, string>
  DETECTION_FIELD_KEYS.forEach((fieldKey) => {
    values[fieldKey] = DETECTION_FIELD_META[fieldKey].label
  })
  return new TimeCheck(values)
}

/** 将推理结果转为 changeTest 使用的 FrameTestParams */
export const detectionResultToFrameTestParams = (
  base64: string,
  timeStamp: number,
  detectionResult: DetectionResultFlags
): FrameTestParams => {
  const params: FrameTestParams = {
    base64,
    timeStamp,
    nobodyPC: false,
    multiplePersonPC: false,
    findBookPC: false,
    findPhonePC: false,
    lowerHeadPC: false,
    turnheadPC: false,
    changePersonPC: false,
    rangeTestPC: false
  }

  const flagKeys = Object.keys(DETECTION_RESULT_TO_FIELD) as (keyof DetectionResultFlags)[]
  flagKeys.forEach((flagKey) => {
    const fieldKey = DETECTION_RESULT_TO_FIELD[flagKey]
    params[fieldKey] = Boolean(detectionResult[flagKey])
  })

  return params
}
