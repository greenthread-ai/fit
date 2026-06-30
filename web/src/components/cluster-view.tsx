import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'
import type { ColorMap } from '@/lib/colors'
import type { ClusterView, GPUOccupancy } from '@/types'

interface ClusterViewProps {
  cluster: ClusterView
  colors: ColorMap
}

// ClusterMap renders one stacked bar per GPU (tenants + free), grouped by node,
// so you can see how models share GPUs at a glance.
export function ClusterMap({ cluster, colors }: ClusterViewProps) {
  if (!cluster.gpus.length) return null
  const nodes = groupByNode(cluster.gpus)

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span>
          <span className="font-semibold text-foreground">{cluster.used_gpus}</span>/{cluster.total_gpus} GPUs in use
        </span>
        <span>
          <span className="font-semibold text-foreground">{cluster.used_mem_gb.toFixed(0)}</span> GB used ·{' '}
          {cluster.free_mem_gb.toFixed(0)} GB free of {cluster.total_mem_gb.toFixed(0)} GB
        </span>
      </div>

      {nodes.map(([node, gpus]) => (
        <div key={node} className="space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
            {node}
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {gpus.map((g) => (
              <GpuCell key={g.id} g={g} colors={colors} />
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

function GpuCell({ g, colors }: { g: GPUOccupancy; colors: ColorMap }) {
  const cap = g.usable_gb || g.capacity_gb || 1
  const pctUsed = Math.min(100, (g.used_gb / cap) * 100)
  return (
    <div
      className={cn(
        'rounded-md border bg-background p-2.5',
        g.dedicated && 'border-foreground/30',
        g.tenants?.length ? '' : 'opacity-70',
      )}
    >
      <div className="mb-1.5 flex items-baseline justify-between gap-2">
        <span className="truncate font-mono text-[11px] font-medium">{g.id}</span>
        <span className="shrink-0 text-[10px] text-muted-foreground">{g.sku}</span>
      </div>

      <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-muted" role="img" aria-label={`${g.id} usage`}>
        {(g.tenants ?? []).map((t, i) => {
          const pct = (Math.max(0, t.used_gb) / cap) * 100
          if (pct <= 0) return null
          return (
            <Tooltip key={`${t.label}-${i}`}>
              <TooltipTrigger asChild>
                <div style={{ width: `${pct}%` }} className={cn('h-full', colors[t.label] ?? 'bg-foreground')} />
              </TooltipTrigger>
              <TooltipContent>
                {t.label}: {t.used_gb.toFixed(1)} GB
              </TooltipContent>
            </Tooltip>
          )
        })}
      </div>

      <div className="mt-1 flex items-center justify-between text-[10px] text-muted-foreground">
        <span>
          {g.used_gb.toFixed(0)} / {g.usable_gb.toFixed(0)} GB ({pctUsed.toFixed(0)}%)
        </span>
        {g.dedicated && <span className="text-foreground/70">dedicated</span>}
      </div>
    </div>
  )
}

function groupByNode(gpus: GPUOccupancy[]): [string, GPUOccupancy[]][] {
  const map = new Map<string, GPUOccupancy[]>()
  for (const g of gpus) {
    const arr = map.get(g.node) ?? []
    arr.push(g)
    map.set(g.node, arr)
  }
  return [...map.entries()]
}
