// Escalas de color y rasterizado de grillas a imágenes para Leaflet.
import type { Var } from './api'

type Stop = [number, [number, number, number]]

// Temperatura (°C): violetas/azules bajo 0 °C (heladas), verdes/amarillos templados, rojos cálidos.
const T_STOPS: Stop[] = [
  [-20, [61, 23, 105]], [-12, [94, 60, 170]], [-6, [58, 104, 214]], [-2, [72, 160, 230]],
  [0, [150, 215, 240]], [3, [120, 200, 170]], [8, [150, 210, 110]], [13, [235, 220, 100]],
  [18, [245, 165, 70]], [24, [225, 90, 60]], [32, [150, 25, 45]],
]
const RH_STOPS: Stop[] = [[0, [140, 81, 10]], [30, [216, 179, 101]], [60, [199, 234, 229]], [80, [90, 180, 172]], [100, [1, 102, 94]]]
const WIND_STOPS: Stop[] = [[-12, [33, 102, 172]], [-4, [146, 197, 222]], [0, [247, 247, 247]], [4, [244, 165, 130]], [12, [178, 24, 43]]]

export const stopsFor = (v: Var): Stop[] => (v === 'T' ? T_STOPS : v === 'RH' ? RH_STOPS : WIND_STOPS)

export function colorAt(stops: Stop[], x: number): [number, number, number] {
  if (x <= stops[0][0]) return stops[0][1]
  for (let i = 1; i < stops.length; i++) {
    if (x <= stops[i][0]) {
      const [x0, c0] = stops[i - 1]
      const [x1, c1] = stops[i]
      const f = (x - x0) / (x1 - x0)
      return [0, 1, 2].map(k => Math.round(c0[k] + f * (c1[k] - c0[k]))) as [number, number, number]
    }
  }
  return stops[stops.length - 1][1]
}

export const rgb = (c: [number, number, number]) => `rgb(${c[0]},${c[1]},${c[2]})`

/** Convierte una grilla (fila 0 = sur) en dataURL PNG (fila superior = norte). Píxeles nítidos: 1 celda = 1 px. */
export function gridToDataURL(values: number[][], stops: Stop[], alpha = 235): string {
  const H = values.length
  const W = values[0].length
  const c = document.createElement('canvas')
  c.width = W
  c.height = H
  const ctx = c.getContext('2d')!
  const img = ctx.createImageData(W, H)
  for (let i = 0; i < H; i++) {
    const row = values[H - 1 - i]
    for (let j = 0; j < W; j++) {
      const [r, g, b] = colorAt(stops, row[j])
      const p = (i * W + j) * 4
      img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = alpha
    }
  }
  ctx.putImageData(img, 0, 0)
  return c.toDataURL()
}

/** Bordes [[sur, oeste], [norte, este]] a partir de los centros de celda. */
export function cellBounds(lats: number[], lons: number[]): [[number, number], [number, number]] {
  const dlat = Math.abs(lats[1] - lats[0]) / 2
  const dlon = Math.abs(lons[1] - lons[0]) / 2
  return [[Math.min(...lats) - dlat, Math.min(...lons) - dlon], [Math.max(...lats) + dlat, Math.max(...lons) + dlon]]
}

export const fmtT = (x: number) => `${x > 0 ? '' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(1)} °C`

export const fmtLima = (iso: string) => {
  // '2026-12-09T05:00-05:00' -> 'mié 09 dic · 05:00'
  const [d, rest] = iso.split('T')
  const dt = new Date(d + 'T12:00:00')
  const dias = ['dom', 'lun', 'mar', 'mié', 'jue', 'vie', 'sáb']
  const meses = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic']
  return `${dias[dt.getDay()]} ${d.slice(8, 10)} ${meses[dt.getMonth()]} · ${rest.slice(0, 5)}`
}
