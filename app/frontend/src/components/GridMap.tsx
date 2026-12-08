import { useEffect, useMemo, useState } from 'react'
import { CircleMarker, ImageOverlay, MapContainer, Rectangle, TileLayer, Tooltip, useMap, useMapEvents } from 'react-leaflet'
import type { LatLngBoundsExpression } from 'leaflet'
import type { Field, Location } from '../api'
import { cellBounds, gridToDataURL, stopsFor } from '../colors'

/** Valor de la grilla en una coordenada (celda más cercana) o null si cae fuera. */
export function sampleField(f: Pick<Field, 'lats' | 'lons' | 'values'>, lat: number, lon: number): number | null {
  const [[s, w], [n, e]] = cellBounds(f.lats, f.lons)
  if (lat < s || lat > n || lon < w || lon > e) return null
  let i = 0, j = 0
  f.lats.forEach((v, k) => { if (Math.abs(v - lat) < Math.abs(f.lats[i] - lat)) i = k })
  f.lons.forEach((v, k) => { if (Math.abs(v - lon) < Math.abs(f.lons[j] - lon)) j = k })
  return f.values[i][j]
}

function Events({ onMove, onClick }: { onMove: (ll: [number, number] | null) => void; onClick?: (lat: number, lon: number) => void }) {
  useMapEvents({
    mousemove: e => onMove([e.latlng.lat, e.latlng.lng]),
    mouseout: () => onMove(null),
    click: e => onClick?.(e.latlng.lat, e.latlng.lng),
  })
  return null
}

function SyncView({ view, onView }: { view?: { c: [number, number]; z: number }; onView?: (v: { c: [number, number]; z: number }) => void }) {
  const map = useMap()
  useMapEvents({ moveend: () => onView?.({ c: [map.getCenter().lat, map.getCenter().lng], z: map.getZoom() }) })
  useEffect(() => {
    if (!view) return
    const c = map.getCenter()
    if (Math.abs(c.lat - view.c[0]) > 1e-6 || Math.abs(c.lng - view.c[1]) > 1e-6 || map.getZoom() !== view.z)
      map.setView(view.c, view.z, { animate: false })
  }, [view, map])
  return null
}

interface Props {
  field: Field | null
  scale?: { min: number; max: number }
  locations?: Location[]
  selected?: [number, number] | null
  onPick?: (lat: number, lon: number) => void
  domain?: [[number, number], [number, number]]
  showCells?: boolean
  height?: string
  view?: { c: [number, number]; z: number }
  onView?: (v: { c: [number, number]; z: number }) => void
  markerColor?: (loc: Location) => string
  opacity?: number
}

export default function GridMap({ field, locations, selected, onPick, domain, showCells, height = '100%', view, onView, markerColor, opacity = 0.85 }: Props) {
  const [hover, setHover] = useState<[number, number] | null>(null)
  const url = useMemo(() => (field ? gridToDataURL(field.values, stopsFor(field.var)) : null), [field])
  const bounds = field ? cellBounds(field.lats, field.lons) : null
  const fit = (domain ?? bounds ?? [[-10.3, -78.1], [-8.4, -77.0]]) as LatLngBoundsExpression
  const hv = hover && field ? sampleField(field, hover[0], hover[1]) : null

  return (
    <div className="relative h-full w-full overflow-hidden rounded-xl border border-white/10" style={{ height }}>
      <MapContainer bounds={fit} className="h-full w-full" zoomSnap={0.25} scrollWheelZoom attributionControl>
        <TileLayer className="basemap-relief" maxNativeZoom={13}
          url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}"
          attribution="Relieve &copy; Esri"
        />
        <TileLayer
          url="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
          attribution="Lugares &copy; Esri" zIndex={650}
        />
        {url && bounds && <ImageOverlay url={url} bounds={bounds} opacity={opacity} className="pixelated" />}
        {domain && <Rectangle bounds={domain} pathOptions={{ color: '#7dd3fc', weight: 1.5, dashArray: '6 4', fill: false }} />}
        {showCells && field && field.lats.length < 30 && field.lats.map(la => field.lons.map(lo => (
          <Rectangle key={`${la}_${lo}`} bounds={[[la - 0.125, lo - 0.125], [la + 0.125, lo + 0.125]]}
            pathOptions={{ color: '#ffffff', weight: 0.4, opacity: 0.35, fill: false }} />
        )))}
        {locations?.map(l => (
          <CircleMarker key={l.id} center={[l.lat, l.lon]} radius={5}
            pathOptions={{ color: '#0b1220', weight: 1.5, fillColor: markerColor?.(l) ?? '#f8fafc', fillOpacity: 1 }}
            eventHandlers={{ click: () => onPick?.(l.lat, l.lon) }}>
            <Tooltip direction="top" offset={[0, -6]}>
              <b>{l.name}</b><br />{l.elevation_m.toFixed(0)} m{field ? <> · {(sampleField(field, l.lat, l.lon) ?? NaN).toFixed(1)} {field.unit}</> : null}
            </Tooltip>
          </CircleMarker>
        ))}
        {selected && <CircleMarker center={selected} radius={8} pathOptions={{ color: '#fbbf24', weight: 3, fill: false }} />}
        <Events onMove={setHover} onClick={onPick} />
        <SyncView view={view} onView={onView} />
      </MapContainer>
      <div className="pointer-events-none absolute bottom-2 left-2 z-[1000] rounded-md bg-navy-950/85 px-2.5 py-1.5 font-mono text-[11px] text-slate-200 ring-1 ring-white/10">
        {hover ? <>lat {hover[0].toFixed(3)} · lon {hover[1].toFixed(3)}{hv !== null && field ? <> · <b className="text-white">{hv.toFixed(1)} {field.unit}</b></> : null}</> : 'Mueve el cursor sobre el mapa'}
      </div>
    </div>
  )
}
