import type { Node, GPU, Interconnect, SkuRow } from './types'

interface Props {
  nodes: Node[]
  setNodes: (n: Node[] | ((prev: Node[]) => Node[])) => void
  skus: SkuRow[]
}

const INTERCONNECTS: Interconnect[] = ['nvlink', 'nvswitch', 'pcie', 'infiniband', 'ethernet']

export function InventoryEditor({ nodes, setNodes, skus }: Props) {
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

  const removeNode = (i: number) => setNodes((prev) => prev.filter((_, idx) => idx !== i))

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
    <div>
      {nodes.map((node, ni) => {
        const totalMem = node.gpus.reduce((a, g) => a + g.memory_free_gb, 0)
        return (
          <div className="node" key={ni}>
            <div className="node-head">
              <input
                value={node.name}
                onChange={(e) => updateNode(ni, { name: e.target.value })}
                placeholder="node name"
              />
              <select
                value={node.interconnect ?? 'nvlink'}
                onChange={(e) => updateNode(ni, { interconnect: e.target.value as Interconnect })}
              >
                {INTERCONNECTS.map((ic) => (
                  <option key={ic} value={ic}>
                    {ic}
                  </option>
                ))}
              </select>
              <button className="danger" onClick={() => removeNode(ni)} title="remove node">
                ×
              </button>
            </div>
            <div className="node-meta">
              {node.gpus.length} GPU{node.gpus.length === 1 ? '' : 's'} · {totalMem.toFixed(0)} GB free
            </div>

            {node.gpus.map((g, gi) => (
              <div className="gpu" key={gi}>
                <div className="gpu-line">
                  <input
                    className="id-input"
                    value={g.id}
                    onChange={(e) => updateGPU(ni, gi, { id: e.target.value })}
                    title="GPU ID"
                  />
                  <span className="actions">
                    <button onClick={() => cloneGPU(ni, gi)} title="clone">⧉</button>
                    <button className="danger" onClick={() => removeGPU(ni, gi)} title="remove">×</button>
                  </span>
                </div>
                <div className="gpu-line">
                  <select
                    className="sku-select"
                    value={g.model}
                    onChange={(e) => updateGPU(ni, gi, { model: e.target.value })}
                  >
                    {skus.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.id} ({s.memory_gb}GB)
                      </option>
                    ))}
                  </select>
                  <span className="num-label">total</span>
                  <input
                    className="num-input"
                    type="number"
                    value={g.memory_total_gb}
                    onChange={(e) => updateGPU(ni, gi, { memory_total_gb: Number(e.target.value) })}
                    title="total GB"
                  />
                  <span className="num-label">free</span>
                  <input
                    className="num-input"
                    type="number"
                    value={g.memory_free_gb}
                    onChange={(e) => updateGPU(ni, gi, { memory_free_gb: Number(e.target.value) })}
                    title="free GB"
                  />
                </div>
              </div>
            ))}
            <button onClick={() => addGPU(ni)} style={{ marginTop: 4, fontSize: 11 }}>
              + GPU
            </button>
          </div>
        )
      })}

      <button onClick={addNode}>+ Node</button>
    </div>
  )
}
