import { describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import AnthropicUpstreamProtocolSelector from '../AnthropicUpstreamProtocolSelector.vue'
import {
  applyAnthropicUpstreamProtocol,
  readAnthropicUpstreamProtocol
} from '@/utils/anthropicUpstreamProtocol'

vi.mock('vue-i18n', () => ({ useI18n: () => ({ t: (key: string) => key }) }))

describe('AnthropicUpstreamProtocolSelector', () => {
  it('emits the selected protocol and shows the matching hint', async () => {
    const wrapper = mount(AnthropicUpstreamProtocolSelector, { props: { modelValue: 'messages' } })
    expect(wrapper.text()).toContain('admin.accounts.anthropicUpstreamProtocol.messagesHint')
    expect(wrapper.get('[data-testid="anthropic-upstream-protocol-messages"]').attributes('aria-pressed')).toBe('true')

    await wrapper.get('[data-testid="anthropic-upstream-protocol-chat_completions"]').trigger('click')
    expect(wrapper.emitted('update:modelValue')?.[0]).toEqual(['chat_completions'])

    await wrapper.setProps({ modelValue: 'chat_completions' })
    expect(wrapper.text()).toContain('admin.accounts.anthropicUpstreamProtocol.chatCompletionsHint')
  })
})

describe('anthropicUpstreamProtocol credentials', () => {
  it('defaults to messages and round-trips chat_completions', () => {
    expect(readAnthropicUpstreamProtocol(undefined)).toBe('messages')
    expect(readAnthropicUpstreamProtocol({ upstream_protocol: 'bogus' })).toBe('messages')
    expect(readAnthropicUpstreamProtocol({ upstream_protocol: 'chat_completions' })).toBe('chat_completions')

    const credentials: Record<string, unknown> = { api_key: 'k' }
    applyAnthropicUpstreamProtocol(credentials, 'chat_completions')
    expect(credentials.upstream_protocol).toBe('chat_completions')
    applyAnthropicUpstreamProtocol(credentials, 'messages')
    expect('upstream_protocol' in credentials).toBe(false)
  })
})
