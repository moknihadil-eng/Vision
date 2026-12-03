import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'
import { createReadStream, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'

const require = createRequire(import.meta.url)
const runtimeDirectory = dirname(require.resolve('@mediapipe/hands'))
const runtimeAssets = [
  'hands.binarypb', 'hand_landmark_full.tflite', 'hand_landmark_lite.tflite',
  'hands_solution_packed_assets.data', 'hands_solution_packed_assets_loader.js',
  'hands_solution_simd_wasm_bin.data', 'hands_solution_simd_wasm_bin.js',
  'hands_solution_simd_wasm_bin.wasm', 'hands_solution_wasm_bin.js', 'hands_solution_wasm_bin.wasm',
]

function localHandAssets(): Plugin {
  return {
    name: 'local-mediapipe-hands',
    configureServer(server) {
      server.middlewares.use(server.config.base + 'mediapipe/hands/', (request, response, next) => {
        const file = request.url?.split('?')[0].replace(/^\//, '')
        if (!file || !runtimeAssets.includes(file)) return next()
        const type = file.endsWith('.js') ? 'text/javascript'
          : file.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream'
        response.setHeader('Content-Type', type)
        if (request.method === 'HEAD') return response.end()
        const input = createReadStream(join(runtimeDirectory, file))
        input.on('error', next)
        input.pipe(response)
      })
    },
    generateBundle() {
      for (const file of runtimeAssets) {
        this.emitFile({ type: 'asset', fileName: 'mediapipe/hands/' + file, source: readFileSync(join(runtimeDirectory, file)) })
      }
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    localHandAssets(),
    react({
      babel: {
        plugins: [['babel-plugin-react-compiler']],
      },
    }),
  ],
})
