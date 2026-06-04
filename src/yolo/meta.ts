/**
 * AI 监考 — 业务元数据
 *
 * 负责：八种告警中文、上报 code、推理结果与告警键映射
 */

import type { DetectionFieldKey, DetectionResultFlags } from './types'

/** 告警键 → 页面展示文案与上报行为码 */
export const DETECTION_FIELD_META: Record<
  DetectionFieldKey,
  { label: string; code: number }
> = {
  rangeTestPC: { label: '人像不在检测框内', code: 2003 },
  lowerHeadPC: { label: '请勿低头', code: 2001 },
  turnheadPC: { label: '请勿左右转头', code: 2002 },
  findPhonePC: { label: '疑似手机', code: 1003 },
  findBookPC: { label: '疑似书籍', code: 1004 },
  multiplePersonPC: { label: '疑似多人', code: 1002 },
  nobodyPC: { label: '无人', code: 1001 },
  changePersonPC: { label: '疑似换人', code: 1005 }
}

/** 角标展示顺序 */
export const DETECTION_FIELD_UI_ORDER: DetectionFieldKey[] = [
  'changePersonPC',
  'lowerHeadPC',
  'turnheadPC',
  'rangeTestPC',
  'multiplePersonPC',
  'nobodyPC',
  'findPhonePC',
  'findBookPC'
]

/** 遍历所有告警键 */
export const DETECTION_FIELD_KEYS: DetectionFieldKey[] = [
  'rangeTestPC',
  'lowerHeadPC',
  'turnheadPC',
  'findPhonePC',
  'findBookPC',
  'multiplePersonPC',
  'nobodyPC',
  'changePersonPC'
]

/** 推理布尔字段 → 告警键 */
export const DETECTION_RESULT_TO_FIELD: Record<keyof DetectionResultFlags, DetectionFieldKey> =
  {
    not_person: 'nobodyPC',
    multi_person: 'multiplePersonPC',
    has_book: 'findBookPC',
    has_phone: 'findPhonePC',
    has_pitch: 'lowerHeadPC',
    has_yaw: 'turnheadPC',
    has_change_face: 'changePersonPC',
    has_out_bounds: 'rangeTestPC'
  }
