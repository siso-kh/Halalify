// Data layer for Voice Isolator.
// One interface, two adapters:
//   - api-web.js    : the manual-test harness. Calls webapp/server.py over HTTP.
//   - api-native.js : the offline Android app. Calls the OfflineSeparator Capacitor plugin.
// app.js imports `api` and never calls a server URL itself.
import { webApi } from "./api-web.js";
import { nativeApi } from "./api-native.js";

function isNativePlatform() {
  try {
    return !!(window.Capacitor && typeof window.Capacitor.isNativePlatform === "function" && window.Capacitor.isNativePlatform());
  } catch (_) {
    return false;
  }
}

export const api = isNativePlatform() ? nativeApi : webApi;
export default api;
