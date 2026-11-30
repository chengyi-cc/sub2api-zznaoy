<template>
  <div>
    <label class="input-label">{{ t('admin.accounts.anthropicUpstreamProtocol.label') }}</label>
    <div class="flex gap-2">
      <button
        v-for="option in options"
        :key="option.value"
        type="button"
        :data-testid="`anthropic-upstream-protocol-${option.value}`"
        :aria-pressed="modelValue === option.value"
        :class="[
          'flex-1 rounded-lg px-4 py-2 text-sm font-medium transition-all',
          modelValue === option.value
            ? 'bg-primary-100 text-primary-700 dark:bg-primary-900/30 dark:text-primary-400'
            : 'bg-gray-100 text-gray-600 hover:bg-gray-200 dark:bg-dark-600 dark:text-gray-400 dark:hover:bg-dark-500'
        ]"
        @click="emit('update:modelValue', option.value)"
      >
        {{ t(option.labelKey) }}
      </button>
    </div>
    <p class="input-hint">
      {{
        modelValue === 'chat_completions'
          ? t('admin.accounts.anthropicUpstreamProtocol.chatCompletionsHint')
          : t('admin.accounts.anthropicUpstreamProtocol.messagesHint')
      }}
    </p>
  </div>
</template>

<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import type { AnthropicUpstreamProtocol } from '@/utils/anthropicUpstreamProtocol'

defineProps<{ modelValue: AnthropicUpstreamProtocol }>()
const emit = defineEmits<{ 'update:modelValue': [value: AnthropicUpstreamProtocol] }>()
const { t } = useI18n()

const options: Array<{ value: AnthropicUpstreamProtocol; labelKey: string }> = [
  { value: 'messages', labelKey: 'admin.accounts.anthropicUpstreamProtocol.messages' },
  { value: 'chat_completions', labelKey: 'admin.accounts.anthropicUpstreamProtocol.chatCompletions' }
]
</script>
