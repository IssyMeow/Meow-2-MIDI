const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("meow", {
  separate(sampleRate, leftBuffer, rightBuffer) {
    return ipcRenderer.invoke("meow:separate", sampleRate, leftBuffer, rightBuffer);
  },
});
