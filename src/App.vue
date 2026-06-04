<template>
  <div id="ai-identification-app">
    <router-view />
  </div>
</template>

<script lang="ts">
import { Component, Vue } from 'vue-property-decorator'

@Component
export default class App extends Vue {}
</script>

<style lang="scss">
#ai-identification-app {
  min-height: 100vh;
}
</style>
