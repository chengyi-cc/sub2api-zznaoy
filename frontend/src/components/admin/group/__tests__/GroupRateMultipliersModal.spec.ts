import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import type { AdminGroup } from '@/types'
import GroupRateMultipliersModal from '../GroupRateMultipliersModal.vue'

const mocks = vi.hoisted(() => ({ list: vi.fn(), getGroupRateMultipliers: vi.fn(), batchSetGroupRateMultipliers: vi.fn() }))
vi.mock('@/api/admin', () => ({ adminAPI: { users: { list: mocks.list }, groups: mocks } }))
vi.mock('@/stores/app', () => ({ useAppStore: () => ({ showSuccess: vi.fn(), showError: vi.fn() }) }))
vi.mock('vue-i18n', () => ({ useI18n: () => ({ t: (key: string) => key }) }))
enableAutoUnmount(afterEach)
afterEach(() => vi.useRealTimers())
beforeEach(() => {
  vi.clearAllMocks()
  vi.useFakeTimers()
  mocks.getGroupRateMultipliers.mockResolvedValue([])
  mocks.list.mockResolvedValue({ items: [{ id: 7, email: 'user@example.com', status: 'active' }] })
  mocks.batchSetGroupRateMultipliers.mockResolvedValue(undefined)
})

async function selectUser() {
  const wrapper = mount(GroupRateMultipliersModal, {
    props: { show: false, group: { id: 1, name: 'Group', platform: 'openai' } as AdminGroup },
    global: { stubs: {
      BaseDialog: { props: ['show'], template: '<div v-if="show"><slot /></div>' },
      Icon: true, PlatformIcon: true, Pagination: true
    } }
  })
  await wrapper.setProps({ show: true })
  await flushPromises()
  await wrapper.get('input[type="text"]').setValue('user')
  await vi.advanceTimersByTimeAsync(300)
  await flushPromises()
  await wrapper.findAll('button').find(b => b.text().includes('user@example.com'))!.trigger('click')
  return wrapper
}

describe('GroupRateMultipliersModal new override validation', () => {
  it.each(['', '0', '-1'])('does not add invalid rate %j', async (value) => {
    const wrapper = await selectUser()
    const input = wrapper.get('input[placeholder="1.0"]')
    await input.setValue('100')
    await input.setValue(value)
    const add = wrapper.findAll('button').find(b => b.text() === 'common.add')!
    expect(add.attributes('disabled')).toBeDefined()
    await add.trigger('click')
    expect(wrapper.find('tbody tr').exists()).toBe(false)
    expect(mocks.batchSetGroupRateMultipliers).not.toHaveBeenCalled()
  })

  it.each([0.25, 1])('saves positive rate %s', async (value) => {
    const wrapper = await selectUser()
    await wrapper.get('input[placeholder="1.0"]').setValue(String(value))
    await wrapper.findAll('button').find(b => b.text() === 'common.add')!.trigger('click')
    await wrapper.findAll('button').find(b => b.text() === 'common.save')!.trigger('click')
    await flushPromises()
    expect(mocks.batchSetGroupRateMultipliers).toHaveBeenCalledWith(1, [{ user_id: 7, rate_multiplier: value, peak_rate_multiplier: null }])
  })
})

describe('GroupRateMultipliersModal exclusive peak rate', () => {
  const peakGroup = {
    id: 1,
    name: 'DeepSeek',
    platform: 'deepseek',
    rate_multiplier: 0.06,
    peak_rate_enabled: true,
    peak_schedule: 'deepseek_official',
    peak_rate_multiplier: 0.12
  } as unknown as AdminGroup

  async function mountWithEntries(entries: unknown[]) {
    mocks.getGroupRateMultipliers.mockResolvedValue(entries)
    const wrapper = mount(GroupRateMultipliersModal, {
      props: { show: false, group: peakGroup },
      global: { stubs: {
        BaseDialog: { props: ['show'], template: '<div v-if="show"><slot /></div>' },
        Icon: true, PlatformIcon: true, Pagination: true
      } }
    })
    await wrapper.setProps({ show: true })
    await flushPromises()
    return wrapper
  }

  it('shows the peak column with the ratio-derived placeholder and saves explicit and empty peak rates', async () => {
    const wrapper = await mountWithEntries([
      { user_id: 7, user_name: 'a', user_email: 'a@x', user_notes: '', user_status: 'active', rate_multiplier: 0.05 },
      { user_id: 8, user_name: 'b', user_email: 'b@x', user_notes: '', user_status: 'active', rate_multiplier: 0.04, peak_rate_multiplier: 0.07 }
    ])
    const peakInputs = wrapper.findAll('[data-testid="entry-peak-rate"]')
    expect(peakInputs).toHaveLength(2)
    // 未设专属高峰：按分组 0.12/0.06 比例推算 0.05 → 0.1
    expect(peakInputs[0].attributes('placeholder')).toBe('admin.groups.peakRateAuto')
    expect((peakInputs[1].element as HTMLInputElement).value).toBe('0.07')

    await peakInputs[0].setValue('0.09')
    await peakInputs[0].trigger('change')
    await peakInputs[1].setValue('')
    await peakInputs[1].trigger('change')
    await wrapper.findAll('button').find(b => b.text() === 'common.save')!.trigger('click')
    await flushPromises()
    expect(mocks.batchSetGroupRateMultipliers).toHaveBeenCalledWith(1, [
      { user_id: 7, rate_multiplier: 0.05, peak_rate_multiplier: 0.09 },
      { user_id: 8, rate_multiplier: 0.04, peak_rate_multiplier: null }
    ])
  })

  it('hides the peak column when the group has no peak pricing and no entry carries one', async () => {
    mocks.getGroupRateMultipliers.mockResolvedValue([
      { user_id: 7, user_name: 'a', user_email: 'a@x', user_notes: '', user_status: 'active', rate_multiplier: 0.05 }
    ])
    const wrapper = mount(GroupRateMultipliersModal, {
      props: { show: false, group: { id: 1, name: 'Group', platform: 'openai', rate_multiplier: 1 } as AdminGroup },
      global: { stubs: {
        BaseDialog: { props: ['show'], template: '<div v-if="show"><slot /></div>' },
        Icon: true, PlatformIcon: true, Pagination: true
      } }
    })
    await wrapper.setProps({ show: true })
    await flushPromises()
    expect(wrapper.find('[data-testid="entry-peak-rate"]').exists()).toBe(false)
  })
})
