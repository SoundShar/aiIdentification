/* eslint-disable no-undef */
/**
 * 监考识别 Worker：YOLO + face-api（与 yksAiProctor LocalInferenceRunner 逻辑对齐，需手动同步）
 */
importScripts('./js/face-api.js')

var tf = faceapi.tf
var PROCTOR_WORKER_BUSY = 'PROCTOR_WORKER_BUSY'
var FACE_USER_NAME = 'AI模型识别专用名'

var YOLO_COCO_LABELS = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
  'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
  'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
  'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
  'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
  'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
  'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
  'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
  'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

var numClass = YOLO_COCO_LABELS.length
var yoloModel = null
var detectBusy = false
var inputSize = 640
var nmsMaxBoxes = 100
var faceModelsReady = false
var faceDetectorType = 'Tiny'
var faceScoreThreshold = 0.2
var faceInputSize = 224
var masterDescriptor = null

faceapi.env.monkeyPatch({
  Canvas: OffscreenCanvas,
  CanvasRenderingContext2D: typeof OffscreenCanvasRenderingContext2D !== 'undefined'
    ? OffscreenCanvasRenderingContext2D
    : undefined,
  ImageData: typeof ImageData !== 'undefined' ? ImageData : undefined,
  createCanvasElement: function () {
    return new OffscreenCanvas(1, 1)
  }
})

function emptyDetectionFlags() {
  return {
    not_person: false,
    multi_person: false,
    has_book: false,
    has_phone: false,
    has_pitch: false,
    has_yaw: false,
    has_change_face: false,
    has_out_bounds: false
  }
}

function mergeYoloAndPortrait(yoloFlags, portraitFlags) {
  return {
    not_person: Boolean(yoloFlags.not_person),
    multi_person: Boolean(yoloFlags.multi_person),
    has_book: Boolean(yoloFlags.has_book),
    has_phone: Boolean(yoloFlags.has_phone),
    has_pitch: Boolean(portraitFlags.has_pitch),
    has_yaw: Boolean(portraitFlags.has_yaw),
    has_change_face: Boolean(portraitFlags.has_change_face),
    has_out_bounds: Boolean(portraitFlags.has_out_bounds)
  }
}

function closeBitmap(bitmap) {
  if (bitmap && typeof bitmap.close === 'function') {
    try {
      bitmap.close()
    } catch (closeError) {
      console.warn('[recognition-worker] close bitmap', closeError)
    }
  }
}

function bitmapToCanvas(bitmap) {
  var canvas = new OffscreenCanvas(bitmap.width, bitmap.height)
  var ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) {
    throw new Error('OffscreenCanvas 2d context unavailable')
  }
  ctx.drawImage(bitmap, 0, 0)
  return canvas
}

function preprocessFromBitmap(bitmap, modelWidth, modelHeight) {
  return tf.tidy(function () {
    var img = tf.browser.fromPixels(bitmap)
    var shape = img.shape
    var h = shape[0]
    var w = shape[1]
    var maxSize = Math.max(w, h)
    var imgPadded = img.pad([
      [0, maxSize - h],
      [0, maxSize - w],
      [0, 0]
    ])
    return tf.image
      .resizeBilinear(imgPadded, [modelWidth, modelHeight])
      .div(255.0)
      .expandDims(0)
  })
}

function renderBoxes(classThreshold, boxesData, scoresData, classesData) {
  var klasses = []
  for (var index = 0; index < scoresData.length; index += 1) {
    var labelName = YOLO_COCO_LABELS[classesData[index]]
    if (['remote', 'cell phone'].indexOf(labelName) >= 0 && scoresData[index] > 0.2) {
      klasses.push(labelName)
    } else if (['book'].indexOf(labelName) >= 0 && scoresData[index] > 0.2) {
      klasses.push(labelName)
    } else if (scoresData[index] > classThreshold) {
      klasses.push(labelName)
    }
  }
  return klasses
}

function namesToFlags(names) {
  var personNumber = names.filter(function (item) {
    return item === 'person'
  }).length
  return {
    not_person: personNumber < 1,
    multi_person: personNumber > 1,
    has_book: names.indexOf('book') >= 0,
    has_phone: names.indexOf('cell phone') >= 0 || names.indexOf('remote') >= 0
  }
}

async function detectYoloFromBitmap(bitmap, shouldCloseBitmap) {
  if (!yoloModel) {
    throw new Error('YOLO model not loaded in worker')
  }
  var modelWidth = inputSize
  var modelHeight = modelWidth
  tf.engine().startScope()
  try {
    var input = preprocessFromBitmap(bitmap, modelWidth, modelHeight)
    var res = yoloModel.execute(input)
    var transRes = res.transpose([0, 2, 1])
    var boxes = tf.tidy(function () {
      var w = transRes.slice([0, 0, 2], [-1, -1, 1])
      var h = transRes.slice([0, 0, 3], [-1, -1, 1])
      var x1 = tf.sub(transRes.slice([0, 0, 0], [-1, -1, 1]), tf.div(w, 2))
      var y1 = tf.sub(transRes.slice([0, 0, 1], [-1, -1, 1]), tf.div(h, 2))
      return tf
        .concat([y1, x1, tf.add(y1, h), tf.add(x1, w)], 2)
        .squeeze()
    })
    var scoreClass = tf.tidy(function () {
      var rawScores = transRes.slice([0, 0, 4], [-1, -1, numClass]).squeeze([0])
      return [rawScores.max(1), rawScores.argMax(1)]
    })
    var scores = scoreClass[0]
    var classes = scoreClass[1]
    var nms = await tf.image.nonMaxSuppressionAsync(boxes, scores, nmsMaxBoxes, 0.45, 0.2)
    var gathered = await Promise.all([
      boxes.gather(nms, 0).data(),
      scores.gather(nms, 0).data(),
      classes.gather(nms, 0).data()
    ])
    var names = renderBoxes(0.2, gathered[0], gathered[1], gathered[2])
    tf.dispose([res, transRes, boxes, scores, classes, nms, input])
    return namesToFlags(names)
  } finally {
    tf.engine().endScope()
    if (shouldCloseBitmap) {
      closeBitmap(bitmap)
    }
  }
}

function getFaceDetectorOptions() {
  if (faceDetectorType === 'SSD') {
    return new faceapi.SsdMobilenetv1Options({
      minConfidence: faceScoreThreshold
    })
  }
  return new faceapi.TinyFaceDetectorOptions({
    scoreThreshold: faceScoreThreshold,
    inputSize: faceInputSize
  })
}

function getPrimaryFaceIndex(resizedFaces) {
  if (!resizedFaces.length) {
    return 0
  }
  var bestIndex = 0
  var bestArea = -1
  resizedFaces.forEach(function (faceItem, faceIndex) {
    var box = faceItem && faceItem.detection && faceItem.detection.box
    if (!box) {
      return
    }
    var area = box.width * box.height
    if (area > bestArea) {
      bestArea = area
      bestIndex = faceIndex
    }
  })
  return bestIndex
}

async function base64ToCanvas(imageBase64) {
  var response = await fetch(imageBase64)
  var blob = await response.blob()
  var bitmap = await createImageBitmap(blob)
  var canvas = bitmapToCanvas(bitmap)
  closeBitmap(bitmap)
  return canvas
}

async function runPortraitPipeline(params) {
  var flags = {
    has_pitch: false,
    has_yaw: false,
    has_change_face: false,
    has_out_bounds: false
  }
  var lastYoloFlags = params.lastYoloFlags || {}
  if (lastYoloFlags.not_person || lastYoloFlags.multi_person) {
    return flags
  }
  if (!faceModelsReady) {
    return flags
  }

  var canvas = bitmapToCanvas(params.bitmap)
  var options = getFaceDetectorOptions()
  var needDescriptors = Boolean(params.enableChangeFace && params.runChangeFaceDescriptor && masterDescriptor)
  var detections = []

  try {
    var landmarkChain = faceapi.detectAllFaces(canvas, options).withFaceLandmarks()
    detections = needDescriptors ? await landmarkChain.withFaceDescriptors() : await landmarkChain
  } catch (faceError) {
    console.warn('[recognition-worker] face detect failed', faceError)
    return flags
  }

  if (!detections.length) {
    return flags
  }

  var resizedForDisplay = faceapi.resizeResults(detections, {
    width: params.canvasWidth,
    height: params.canvasHeight
  })
  var detectionAngle = resizedForDisplay[0]

  try {
    var angle = detectionAngle.angle
    if (angle.pitch < -9) {
      flags.has_pitch = true
    } else if (
      angle.yaw < -50 ||
      angle.yaw > 50 ||
      angle.roll < -25 ||
      angle.roll > 25 ||
      angle.pitch > 15
    ) {
      flags.has_yaw = true
    }
  } catch (angleError) {
    console.warn('[recognition-worker] portrait angle failed', angleError)
  }

  try {
    var fence = params.fence
    var box = detectionAngle.alignedRect.box
    var boxRange = [box.topLeft, box.topRight, box.bottomLeft, box.bottomRight]
    var isOutOfFence = boxRange.some(function (boxCoordinate) {
      if (boxCoordinate.x < fence.x) return true
      if (boxCoordinate.x > fence.x + fence.width) return true
      if (boxCoordinate.y < fence.y) return true
      if (boxCoordinate.y > fence.y + fence.height) return true
      return false
    })
    if (isOutOfFence) {
      flags.has_out_bounds = true
    }
  } catch (fenceError) {
    flags.has_out_bounds = true
  }

  if (needDescriptors && masterDescriptor) {
    try {
      var primaryIdx = getPrimaryFaceIndex(resizedForDisplay)
      var faceForSwap = resizedForDisplay[primaryIdx]
      if (faceForSwap && faceForSwap.descriptor && faceForSwap.detection.score >= 0.85) {
        var labeled = new faceapi.LabeledFaceDescriptors(FACE_USER_NAME, [masterDescriptor])
        var faceMatcher = new faceapi.FaceMatcher(labeled)
        var bestMatch = faceMatcher.findBestMatch(faceForSwap.descriptor)
        if (bestMatch && bestMatch.label !== FACE_USER_NAME) {
          flags.has_change_face = true
        }
      }
    } catch (swapError) {
      console.warn('[recognition-worker] change face failed', swapError)
    }
  }

  return flags
}

function postDetectResult(requestId, phase, payload) {
  self.postMessage({
    type: 'detect-result',
    requestId: requestId,
    success: true,
    phase: phase,
    detection_result: payload.detection_result,
    yolo_flags: payload.yolo_flags
  })
}

function postDetectError(requestId, phase, errorMessage) {
  self.postMessage({
    type: 'detect-result',
    requestId: requestId,
    success: false,
    phase: phase,
    error: errorMessage
  })
}

async function handleInit(data) {
  var requestId = data.requestId
  try {
    if (yoloModel) {
      yoloModel.dispose()
      yoloModel = null
    }
    faceModelsReady = false
    inputSize = data.inputSize || 640
    nmsMaxBoxes = data.nmsMaxBoxes || 100
    faceDetectorType = data.faceDetectorType || 'Tiny'
    faceScoreThreshold = data.faceScoreThreshold != null ? data.faceScoreThreshold : 0.2
    faceInputSize = data.faceInputSize || 224

    await tf.setBackend('webgpu')
    await tf.ready()
    if (tf.getBackend() !== 'webgpu') {
      throw new Error('Worker WebGPU backend unavailable: ' + tf.getBackend())
    }

    var faceBase = data.faceModelsBaseUrl || ''
    await Promise.all([
      faceapi.nets.faceRecognitionNet.loadFromUri(faceBase),
      faceapi.nets.faceLandmark68Net.loadFromUri(faceBase),
      faceapi.nets.ssdMobilenetv1.loadFromUri(faceBase),
      faceapi.nets.tinyFaceDetector.loadFromUri(faceBase)
    ])
    faceModelsReady = true

    yoloModel = await tf.loadGraphModel(data.modelUrl)
    self.postMessage({ type: 'init-done', requestId: requestId })
  } catch (error) {
    self.postMessage({
      type: 'init-error',
      requestId: requestId,
      message: (error && error.message) || String(error)
    })
  }
}

async function handleSetMasterFace(data) {
  var requestId = data.requestId
  try {
    if (data.clear) {
      masterDescriptor = null
      self.postMessage({ type: 'set-master-face-done', requestId: requestId, success: true })
      return
    }
    if (data.descriptor && data.descriptor.length) {
      masterDescriptor = new Float32Array(data.descriptor)
      self.postMessage({ type: 'set-master-face-done', requestId: requestId, success: true })
      return
    }
    if (data.imageBase64) {
      if (!faceModelsReady) {
        throw new Error('face models not loaded')
      }
      var canvas = await base64ToCanvas(data.imageBase64)
      var options = getFaceDetectorOptions()
      var singleResult = await faceapi
        .detectSingleFace(canvas, options)
        .withFaceLandmarks()
        .withFaceDescriptor()
      if (!singleResult || !singleResult.descriptor) {
        throw new Error('基准人脸 descriptor 提取失败')
      }
      masterDescriptor = singleResult.descriptor
      self.postMessage({ type: 'set-master-face-done', requestId: requestId, success: true })
      return
    }
    masterDescriptor = null
    self.postMessage({ type: 'set-master-face-done', requestId: requestId, success: true })
  } catch (error) {
    self.postMessage({
      type: 'set-master-face-done',
      requestId: requestId,
      success: false,
      error: (error && error.message) || String(error)
    })
  }
}

async function handleDetectObject(data) {
  var requestId = data.requestId
  if (detectBusy) {
    postDetectError(requestId, 'object', PROCTOR_WORKER_BUSY)
    closeBitmap(data.bitmap)
    return
  }
  detectBusy = true
  try {
    var yoloFlags = await detectYoloFromBitmap(data.bitmap, true)
    postDetectResult(requestId, 'object', { yolo_flags: yoloFlags })
  } catch (error) {
    postDetectError(requestId, 'object', (error && error.message) || String(error))
    closeBitmap(data.bitmap)
  } finally {
    detectBusy = false
  }
}

async function handleDetectPortrait(data) {
  var requestId = data.requestId
  if (detectBusy) {
    postDetectError(requestId, 'portrait', PROCTOR_WORKER_BUSY)
    closeBitmap(data.bitmap)
    return
  }
  detectBusy = true
  try {
    var portraitFlags = await runPortraitPipeline({
      bitmap: data.bitmap,
      lastYoloFlags: data.lastYoloFlags,
      fence: data.fence,
      canvasWidth: data.canvasWidth,
      canvasHeight: data.canvasHeight,
      enableChangeFace: data.enableChangeFace,
      runChangeFaceDescriptor: data.runChangeFaceDescriptor
    })
    closeBitmap(data.bitmap)
    var merged = mergeYoloAndPortrait(data.lastYoloFlags, portraitFlags)
    postDetectResult(requestId, 'portrait', { detection_result: merged })
  } catch (error) {
    postDetectError(requestId, 'portrait', (error && error.message) || String(error))
    closeBitmap(data.bitmap)
  } finally {
    detectBusy = false
  }
}

async function handleDetectFull(data) {
  var requestId = data.requestId
  if (detectBusy) {
    postDetectError(requestId, 'full', PROCTOR_WORKER_BUSY)
    closeBitmap(data.bitmap)
    return
  }
  detectBusy = true
  try {
    var yoloFlags = await detectYoloFromBitmap(data.bitmap, false)
    var portraitFlags = await runPortraitPipeline({
      bitmap: data.bitmap,
      lastYoloFlags: yoloFlags,
      fence: data.fence,
      canvasWidth: data.canvasWidth,
      canvasHeight: data.canvasHeight,
      enableChangeFace: data.enableChangeFace,
      runChangeFaceDescriptor: data.runChangeFaceDescriptor
    })
    closeBitmap(data.bitmap)
    var merged = mergeYoloAndPortrait(yoloFlags, portraitFlags)
    postDetectResult(requestId, 'full', {
      detection_result: merged,
      yolo_flags: yoloFlags
    })
  } catch (error) {
    postDetectError(requestId, 'full', (error && error.message) || String(error))
    closeBitmap(data.bitmap)
  } finally {
    detectBusy = false
  }
}

function handleDispose() {
  if (yoloModel) {
    yoloModel.dispose()
    yoloModel = null
  }
  masterDescriptor = null
  faceModelsReady = false
  detectBusy = false
}

self.onmessage = function (event) {
  var data = event.data || {}
  if (data.type === 'init') {
    handleInit(data)
    return
  }
  if (data.type === 'set-master-face') {
    handleSetMasterFace(data)
    return
  }
  if (data.type === 'detect-object') {
    handleDetectObject(data)
    return
  }
  if (data.type === 'detect-portrait') {
    handleDetectPortrait(data)
    return
  }
  if (data.type === 'detect-full') {
    handleDetectFull(data)
    return
  }
  if (data.type === 'dispose') {
    handleDispose()
  }
}
