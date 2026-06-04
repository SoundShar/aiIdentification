const path = require('path')

/** 设为 '0' 则 dev 使用 HTTP（部分环境 http + 局域网 IP 可能限制摄像头） */
const devUseHttps = process.env.VUE_DEV_SERVER_HTTPS !== '0'

module.exports = {
  publicPath: './',
  productionSourceMap: false,
  transpileDependencies: [
    'element-ui',
    '@tensorflow/tfjs',
    '@tensorflow/tfjs-backend-webgpu',
    '@vladmandic/face-api'
  ],
  devServer: {
    port: 8090,
    host: '0.0.0.0',
    open: true,
    https: devUseHttps,
    disableHostCheck: true
  },
  configureWebpack: {
    resolve: {
      alias: {
        '@': path.resolve(__dirname, 'src')
      }
    }
  }
}
