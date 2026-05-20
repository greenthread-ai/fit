import { Copy, Plus, Trash2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import type { GPU, Interconnect, Node, SkuRow } from './types'

interface Props {
  nodes: Node[]
  setNodes: (n: Node[] | ((prev: Node[]) => Node[])) => void
  skus: SkuRow[]
}

const INTERCONNECTS: Interconnect[] = [
  'nvlink',
  'nvswitch',
  'pcie',
  'infiniband',
  'ethernet',
]

export function InventoryEditor({ nodes, setNodes, skus }: Props) {
  const skusByVendor = groupBy(skus, (s) => s.vendor || 'other')

  const addNode = () => {
    const idx = nodes.length
    setNodes((prev) => [
      ...prev,
      {
        name: `node-${String(idx + 1).padStart(2, '0')}`,
        interconnect: 'nvlink',
        intra_node_bandwidth_gbps: 900,
        inter_node_bandwidth_gbps: 25,
        gpus: [],
      },
    ])
  }

  const removeNode = (i: number) =>
    setNodes((prev) => prev.filter((_, idx) => idx !== i))

  const updateNode = (i: number, patch: Partial<Node>) =>
    setNodes((prev) => prev.map((n, idx) => (idx === i ? { ...n, ...patch } : n)))

  const addGPU = (ni: number) => {
    setNodes((prev) =>
      prev.map((n, idx) => {
        if (idx !== ni) return n
        const sku = skus[0]
        const id = `${n.name}-gpu-${n.gpus.length}`
        const mem = sku?.memory_gb ?? 80
        return {
          ...n,
          gpus: [
            ...n.gpus,
            {
              id,
              model: sku?.id ?? 'H100-SXM5',
              memory_total_gb: mem,
              memory_free_gb: mem,
              in_use: false,
            },
          ],
        }
      }),
    )
  }

  const removeGPU = (ni: number, gi: number) =>
    setNodes((prev) =>
      prev.map((n, idx) =>
        idx === ni ? { ...n, gpus: n.gpus.filter((_, j) => j !== gi) } : n,
      ),
    )

  const updateGPU = (ni: number, gi: number, patch: Partial<GPU>) =>
    setNodes((prev) =>
      prev.map((n, idx) => {
        if (idx !== ni) return n
        return {
          ...n,
          gpus: n.gpus.map((g, j) => {
            if (j !== gi) return g
            const next = { ...g, ...patch }
            // When SKU changes, snap memory to the catalog default unless user overrode it.
            if (patch.model && patch.model !== g.model) {
              const sku = skus.find((s) => s.id === patch.model)
              if (sku) {
                next.memory_total_gb = sku.memory_gb
                next.memory_free_gb = sku.memory_gb
              }
            }
            return next
          }),
        }
      }),
    )

  const cloneGPU = (ni: number, gi: number) =>
    setNodes((prev) =>
      prev.map((n, idx) => {
        if (idx !== ni) return n
        const src = n.gpus[gi]
        const newGPU: GPU = { ...src, id: `${n.name}-gpu-${n.gpus.length}` }
        return { ...n, gpus: [...n.gpus, newGPU] }
      }),
    )

  return (
    <div className="space-y-3">
      {nodes.map((node, ni) => {
        const totalMem = node.gpus.reduce((a, g) => a + g.memory_free_gb, 0)
        return (
          <div
            key={ni}
            className="rounded-lg border bg-background p-3"
          >
            <div className="flex items-center gap-2">
              <Input
                value={node.name}
                onChange={(e) => updateNode(ni, { name: e.target.value })}
                placeholder="node name"
                aria-label="Node name"
                className="h-8 flex-1 text-sm"
              />
              <Select
                value={node.interconnect ?? 'nvlink'}
                onValueChange={(v) => updateNode(ni, { interconnect: v as Interconnect })}
              >
                <SelectTrigger className="h-8 w-[130px] text-xs" aria-label="Interconnect">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {INTERCONNECTS.map((ic) => (
                    <SelectItem key={ic} value={ic}>
                      {ic}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-8 w-8 text-muted-foreground hover:text-destructive"
                    onClick={() => removeNode(ni)}
                    aria-label={`Remove ${node.name}`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Remove node</TooltipContent>
              </Tooltip>
            </div>
            <p className="mt-1.5 text-[11px] text-muted-foreground">
              {node.gpus.length} GPU{node.gpus.length === 1 ? '' : 's'} ·{' '}
              {totalMem.toFixed(0)} GB free
            </p>

            <div className="mt-2 space-y-1.5">
              {node.gpus.map((g, gi) => (
                <div
                  key={gi}
                  className="space-y-1.5 rounded-md border bg-card/50 p-2"
                >
                  <div className="flex items-center gap-1.5">
                    <Input
                      value={g.id}
                      onChange={(e) => updateGPU(ni, gi, { id: e.target.value })}
                      aria-label="GPU id"
                      className="h-7 flex-1 font-mono text-[11px]"
                    />
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Button
                          variant="ghost"
                          size="icon"
                          className="h-7 w-7 text-muted-foreground"
                          onClick={() => cloneGPU(ni, gi)}
                          aria-label="Clone GPU"
                        >
                          <Copy className="h-3 w-3" />
                        </Button>
                      </TooltipTrigger>
                      <TooltipContent>Clone GPU</TooltipContent>
                    </Tooltip>
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Button
                          variant="ghost"
                          size="icon"
                          className="h-7 w-7 text-muted-foreground hover:text-destructive"
                          onClick={() => removeGPU(ni, gi)}
                          aria-label="Remove GPU"
                        >
                          <Trash2 className="h-3 w-3" />
                        </Button>
                      </TooltipTrigger>
                      <TooltipContent>Remove GPU</TooltipContent>
                    </Tooltip>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Select
                      value={g.model}
                      onValueChange={(v) => updateGPU(ni, gi, { model: v })}
                    >
                      <SelectTrigger className="h-7 flex-1 text-xs" aria-label="GPU model">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        {Object.entries(skusByVendor).map(([vendor, list]) => (
                          <SelectGroup key={vendor}>
                            <SelectLabel>{vendor}</SelectLabel>
                            {list.map((s) => (
                              <SelectItem key={s.id} value={s.id}>
                                {s.id}{' '}
                                <span className="text-muted-foreground">
                                  ({s.memory_gb} GB)
                                </span>
                              </SelectItem>
                            ))}
                          </SelectGroup>
                        ))}
                      </SelectContent>
                    </Select>
                    <div className="flex items-center gap-1">
                      <span className="text-[10.5px] text-muted-foreground">total</span>
                      <Input
                        type="number"
                        value={g.memory_total_gb}
                        onChange={(e) =>
                          updateGPU(ni, gi, { memory_total_gb: Number(e.target.value) })
                        }
                        className="h-7 w-16 text-right text-xs"
                        aria-label="Total memory (GB)"
                      />
                    </div>
                    <div className="flex items-center gap-1">
                      <span className="text-[10.5px] text-muted-foreground">free</span>
                      <Input
                        type="number"
                        value={g.memory_free_gb}
                        onChange={(e) =>
                          updateGPU(ni, gi, { memory_free_gb: Number(e.target.value) })
                        }
                        className="h-7 w-16 text-right text-xs"
                        aria-label="Free memory (GB)"
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <Button
              variant="outline"
              size="sm"
              onClick={() => addGPU(ni)}
              className="mt-2 h-7 w-full text-xs"
              disabled={skus.length === 0}
            >
              <Plus className="h-3 w-3" />
              Add GPU
            </Button>
          </div>
        )
      })}

      <Button variant="outline" size="sm" onClick={addNode} className="w-full">
        <Plus className="h-3.5 w-3.5" />
        Add node
      </Button>
    </div>
  )
}

function groupBy<T>(arr: T[], key: (t: T) => string): Record<string, T[]> {
  const out: Record<string, T[]> = {}
  for (const item of arr) {
    const k = key(item)
    if (!out[k]) out[k] = []
    out[k].push(item)
  }
  return out
}
