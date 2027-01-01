const { app, BrowserWindow, ipcMain, net, protocol } = require("electron");
const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");

protocol.registerSchemesAsPrivileged([
  {
    scheme: "app",
    privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true, stream: true },
  },
]);

function locate(www, pathname) {
  const relative = pathname.replace(/^\/+/, "");
  const root = path.resolve(www);
  const packed = path.resolve(www, relative);
  if (packed !== root && !packed.startsWith(`${root}${path.sep}`)) return null;
  if (www.includes(`${path.sep}app.asar`)) {
    const unpacked = path.resolve(www.replace(`${path.sep}app.asar`, `${path.sep}app.asar.unpacked`), relative);
    if (fs.existsSync(unpacked)) return unpacked;
  }
  return packed;
}

function create() {
  const www = path.join(__dirname, "www");
  protocol.handle("app", (request) => {
    const url = new URL(request.url);
    let pathname = decodeURIComponent(url.pathname);
    if (pathname === "/" || pathname === "") pathname = "/index.html";
    const file = locate(www, pathname);
    if (!file) return new Response("forbidden", { status: 403 });
    return net.fetch(pathToFileURL(file).toString());
  });
  const win = new BrowserWindow({
    width: 1180,
    height: 800,
    minWidth: 920,
    minHeight: 640,
    backgroundColor: "#101113",
    autoHideMenuBar: true,
    title: "MEOW 2 MIDI",
    icon: path.join(__dirname, "build", "icon.png"),
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  win.loadURL("app://local/index.html");
}

app.whenReady().then(() => {
  const { separate } = require("./stem.cjs");
  ipcMain.handle("meow:separate", async (_event, sampleRate, leftBuffer, rightBuffer) => {
    const left = new Float32Array(leftBuffer);
    const right = new Float32Array(rightBuffer);
    const stems = await separate(left, right, sampleRate);
    const pack = (audio) => audio.buffer.slice(audio.byteOffset, audio.byteOffset + audio.byteLength);
    return {
      drums: pack(stems.drums),
      bass: pack(stems.bass),
      other: pack(stems.other),
      vocals: pack(stems.vocals),
    };
  });
  create();
});
app.on("window-all-closed", () => app.quit());
