import { Trash2 } from 'lucide-react'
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
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import type { GPU, Interconnect, Node, SkuRow } from './types'

interface Props {
  nodes: Node[]
  setNodes: (n: Node[] | ((prev: Node[]) => Node[])) => void
  skus: SkuRow[]
}

const INTERCONNECTS: Interconnect[] = ['nvlink', 'nvswitch', 'pcie', 'infiniband', 'ethernet']
const FALLBACK_SKU = 'H100-SXM5'
const FALLBACK_MEM = 80

// A node is homogeneous: one GPU type × a count. NodeShape is the editable view;
// the GPU array (wire format) is regenerated from it on every change.
interface NodeShape {
  model: string
  count: number
  total: number
  free: number
}

function shapeOf(n: Node): NodeShape {
  const g = n.gpus[0]
  return {
    model: g?.model ?? FALLBACK_SKU,
    count: n.gpus.length || 1,
    total: g?.memory_total_gb ?? FALLBACK_MEM,
    free: g?.memory_free_gb ?? FALLBACK_MEM,
  }
}

function buildGPUs(name: string, s: NodeShape): GPU[] {
  return Array.from({ length: Math.max(1, s.count) }, (_, i) => ({
    id: `${name}-gpu-${i}`,
    model: s.model,
    memory_total_gb: s.total,
    memory_free_gb: s.free,
    in_use: false,
  }))
}

export function InventoryEditor({ nodes, setNodes, skus }: Props) {
  const skusByVendor = groupBy(skus, (s) => s.vendor || 'other')

  const addNode = () => {
    const idx = nodes.length
    const name = `node-${String(idx + 1).padStart(2, '0')}`
    const sku = skus[0]
    const mem = sku?.memory_gb ?? FALLBACK_MEM
    const shape: NodeShape = { model: sku?.id ?? FALLBACK_SKU, count: 1, total: mem, free: mem }
    setNodes((prev) => [
      ...prev,
      { name, interconnect: 'nvlink', intra_node_bandwidth_gbps: 900, inter_node_bandwidth_gbps: 25, gpus: buildGPUs(name, shape) },
    ])
  }

  const removeNode = (i: number) => setNodes((prev) => prev.filter((_, idx) => idx !== i))

  // patchInterconnect leaves the GPU array untouched.
  const setInterconnect = (i: number, ic: Interconnect) =>
    setNodes((prev) => prev.map((n, idx) => (idx === i ? { ...n, interconnect: ic } : n)))

  // setShape regenerates the GPU array from the homogeneous shape (+ name).
  const setShape = (i: number, patch: Partial<NodeShape> & { name?: string }) =>
    setNodes((prev) =>
      prev.map((n, idx) => {
        if (idx !== i) return n
        const name = patch.name ?? n.name
        const shape = { ...shapeOf(n), ...patch }
        // Changing the GPU type snaps memory to the catalog default.
        if (patch.model && patch.model !== shapeOf(n).model) {
          const sku = skus.find((s) => s.id === patch.model)
          if (sku) {
            shape.total = sku.memory_gb
            shape.free = sku.memory_gb
          }
        }
        return { ...n, name, gpus: buildGPUs(name, shape) }
      }),
    )

  return (
    <div className="space-y-2.5">
      {nodes.map((node, ni) => {
        const s = shapeOf(node)
        const totalFree = s.count * s.free
        return (
          <div key={ni} className="rounded-lg border bg-background p-2.5">
            <div className="flex items-center gap-2">
              <Input
                value={node.name}
                onChange={(e) => setShape(ni, { name: e.target.value })}
                placeholder="node name"
                aria-label="Node name"
                className="h-8 flex-1 text-sm"
              />
              <Select value={node.interconnect ?? 'nvlink'} onValueChange={(v) => setInterconnect(ni, v as Interconnect)}>
                <SelectTrigger className="h-8 w-[120px] text-xs" aria-label="Interconnect">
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
                    className="h-8 w-8 shrink-0 text-muted-foreground hover:text-destructive"
                    onClick={() => removeNode(ni)}
                    aria-label={`Remove ${node.name}`}
                    disabled={nodes.length <= 1}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Remove node</TooltipContent>
              </Tooltip>
            </div>

            <div className="mt-2 flex items-end gap-2">
              <label className="flex-1 space-y-1">
                <span className="text-[10.5px] text-muted-foreground">GPU type</span>
                <Select value={s.model} onValueChange={(v) => setShape(ni, { model: v })}>
                  <SelectTrigger className="h-8 text-xs" aria-label="GPU type">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {Object.entries(skusByVendor).map(([vendor, list]) => (
                      <SelectGroup key={vendor}>
                        <SelectLabel>{vendor}</SelectLabel>
                        {list.map((sku) => (
                          <SelectItem key={sku.id} value={sku.id}>
                            {sku.id} <span className="text-muted-foreground">({sku.memory_gb} GB)</span>
                          </SelectItem>
                        ))}
                      </SelectGroup>
                    ))}
                  </SelectContent>
                </Select>
              </label>
              <label className="w-16 space-y-1">
                <span className="text-[10.5px] text-muted-foreground">count</span>
                <Input
                  type="number"
                  min={1}
                  value={s.count}
                  onChange={(e) => setShape(ni, { count: Math.max(1, Number(e.target.value) || 1) })}
                  className="h-8 text-center text-xs"
                  aria-label="GPU count"
                />
              </label>
              <label className="w-20 space-y-1">
                <span className="text-[10.5px] text-muted-foreground">free GB</span>
                <Input
                  type="number"
                  value={s.free}
                  onChange={(e) => setShape(ni, { free: Number(e.target.value) })}
                  className="h-8 text-right text-xs"
                  aria-label="Free memory per GPU (GB)"
                />
              </label>
            </div>

            <p className="mt-1.5 text-[11px] text-muted-foreground">
              {s.count}× {s.model} · {totalFree.toFixed(0)} GB free
            </p>
          </div>
        )
      })}

      <Button variant="outline" size="sm" onClick={addNode} className="w-full">
        + Add node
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
