import { NativeModules } from 'react-native'
import { initLlama } from '..'

jest.mock('..', () => require('../../jest/mock'))

// Own file: the first initLlama moves the JSI globals into a module cache, so
// the mock must be captured before any other test initializes a context.
let llamaInitMultimodal: jest.Mock

beforeAll(async () => {
  await NativeModules.RNLlama.install()
  ;({ llamaInitMultimodal } = global as typeof globalThis & {
    llamaInitMultimodal: jest.Mock
  })
})

test('initMultimodal passes flash_attn_type to native, omitted when unset', async () => {
  const context = await initLlama({ model: 'test.gguf' })
  const paramsFor = async (
    flashAttnType?: 'auto' | 'on' | 'off',
  ): Promise<Record<string, unknown>> => {
    await context.initMultimodal({
      path: 'file://mmproj-test.gguf',
      ...(flashAttnType ? { flash_attn_type: flashAttnType } : {}),
    })
    await context.releaseMultimodal()
    return llamaInitMultimodal.mock.calls.at(-1)?.[1]
  }

  expect((await paramsFor('on')).flash_attn_type).toBe('on')
  expect((await paramsFor('off')).flash_attn_type).toBe('off')
  expect((await paramsFor('auto')).flash_attn_type).toBe('auto')
  const omitted = await paramsFor()
  expect(omitted.flash_attn_type).toBeUndefined()
  expect(omitted.path).toBe('mmproj-test.gguf')

  await context.release()
})
