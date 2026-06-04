/**
 * 本地摄像头服务（getUserMedia，不依赖 TRTC）
 */

/** 下拉框使用的摄像头设备项 */
export interface CameraDeviceOption {
  deviceId: string
  label: string
}

export class CameraDeviceService {
  /** 当前 MediaStream，停止时需 track.stop */
  private mediaStream: MediaStream | null = null

  /** 枚举本机摄像头；需先授权一次才能拿到可读 label */
  async listCameraDevices(): Promise<CameraDeviceOption[]> {
    const rawDevices = await navigator.mediaDevices.enumerateDevices()
    const videoInputs = rawDevices.filter((device) => device.kind === 'videoinput')
    return videoInputs.map((device, index) => ({
      deviceId: device.deviceId,
      label: device.label || `摄像头 ${index + 1}`
    }))
  }

  /**
   * 在指定 video 元素上打开摄像头
   * @param deviceId 空字符串表示默认设备
   */
  async startPreview(videoElement: HTMLVideoElement, deviceId: string): Promise<void> {
    this.stopPreview()

    const videoConstraint: MediaTrackConstraints = {
      width: { ideal: 1280 },
      height: { ideal: 720 }
    }
    if (deviceId) {
      videoConstraint.deviceId = { exact: deviceId }
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: videoConstraint,
      audio: false
    })

    this.mediaStream = stream
    videoElement.srcObject = stream
    videoElement.muted = true
    videoElement.playsInline = true
    await videoElement.play()
  }

  /** 在已授权设备列表中切换到下一项，返回新 deviceId */
  async switchToNextCamera(
    videoElement: HTMLVideoElement,
    deviceList: CameraDeviceOption[],
    currentDeviceId: string
  ): Promise<string> {
    if (deviceList.length < 2) {
      return currentDeviceId
    }
    const currentIndex = deviceList.findIndex((item) => item.deviceId === currentDeviceId)
    const nextIndex = currentIndex < 0 ? 0 : (currentIndex + 1) % deviceList.length
    const nextDevice = deviceList[nextIndex]
    await this.startPreview(videoElement, nextDevice.deviceId)
    return nextDevice.deviceId
  }

  /** 释放摄像头占用 */
  stopPreview(): void {
    if (!this.mediaStream) {
      return
    }
    const tracks = this.mediaStream.getTracks()
    tracks.forEach((track) => track.stop())
    this.mediaStream = null
  }

  /** 是否已有活动流 */
  get isActive(): boolean {
    return Boolean(this.mediaStream)
  }
}
