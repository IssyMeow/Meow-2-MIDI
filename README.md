<p align="center">
  <img src="public/brand.png" alt="MEOW 2 MIDI — Audio to MIDI Converter" width="480">
</p>

# MEOW 2 MIDI

Audio lokal in vier MIDI-Spuren verwandeln: Melodie, Bass, Gesang, Drums. Nichts wird hochgeladen.

Turn audio into four MIDI tracks on your own machine: melody, bass, vocal, drums. Nothing is uploaded.

## So geht es

1. Audio laden oder die Demo starten. Dateien bis 256 MB, verwendet werden die ersten 15 Minuten.
2. **Analyse** ist der schnelle Weg (Basic Pitch und ADTOF). **Stem-Analyse** trennt zuerst mit Demucs und dauert länger.
3. Die Strenge gilt nur für die Spur, an der du ziehst.
4. Synthesizer: Piano, Trance, Acid, Wave. Play, Stumm, Export pro Spur oder alle zusammen.

Deutsch und Englisch sitzen oben rechts. Die Hilfe im Programm erklärt dasselbe und den Verlauf.

## Download

Fertige Pakete: [github.com/IssyMeow/meow-2-midi/releases](https://github.com/IssyMeow/meow-2-midi/releases)

- `MEOW-2-MIDI-1.0.0-linux-x86_64.AppImage`
- `MEOW-2-MIDI-1.0.0-linux-amd64.deb`
- `MEOW-2-MIDI-1.0.0-windows-portable.exe`

Für Windows gibt es keine Installation. Die portable Datei starten, fertig.

## Pakete

Die Veröffentlichung enthält:

- Linux AppImage
- Debian-Paket amd64 (`.deb`)
- Windows portable

Das App-Symbol ist das komplette Bild oben, nicht nur der Katzenkopf.

## Selbst bauen

```bash
node scripts/fetch-stem-model.mjs
npm install
cd desktop && npm install
cd ..
npx vite build --config vite.desktop.config.ts
cd desktop && npx electron-builder --linux AppImage deb --win portable --x64
```

Das Stem-Modell (HTDemucs, etwa 173 MB) liegt nicht im Git, weil es das Dateilimit sprengt. `scripts/fetch-stem-model.mjs` holt es. Die fertigen Pakete haben es schon dabei.

## Lizenzen

Der Programmcode steht unter MIT. Modelle und Bibliotheken Dritter stehen in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Die ADTOF-Gewichte sind CC BY-NC-SA und damit nicht für kommerzielle Nutzung.
