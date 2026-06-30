export type VerdictTone = 'success' | 'destructive' | 'warn' | 'muted'

interface VerdictMeta {
  label: string
  tone: VerdictTone
  description?: string
}

const VERDICTS: Record<string, VerdictMeta> = {
  feasible: { label: 'Feasible', tone: 'success', description: 'At least one configuration fits and meets the SLOs.' },
  fit_ok: { label: 'Fits', tone: 'success' },
  all_fit: { label: 'All models fit', tone: 'success', description: 'Every model was placed on the shared GPU inventory.' },
  partial_fit: { label: 'Partial fit', tone: 'warn', description: 'Some models fit; others could not be placed.' },
  none_fit: { label: 'Nothing fits', tone: 'destructive', description: 'No model could be placed on the inventory.' },
  no_models: { label: 'No models', tone: 'muted', description: 'Add a model to plan.' },
  infeasible_oom: {
    label: 'Out of memory',
    tone: 'destructive',
    description: 'No configuration fits within the available GPU memory.',
  },
  infeasible_slo: {
    label: 'SLO miss',
    tone: 'destructive',
    description: 'Configurations fit but none meet the requested latency targets.',
  },
  infeasible_topology: {
    label: 'Topology infeasible',
    tone: 'destructive',
    description: 'No legal placement exists for the requested parallelism.',
  },
  model_unsupported: {
    label: 'Model unsupported',
    tone: 'destructive',
    description: 'The model architecture is not recognized by the planner.',
  },
  model_unreachable: {
    label: 'Model unreachable',
    tone: 'destructive',
    description: 'Could not fetch the model metadata from Hugging Face.',
  },
}

export function verdictMeta(verdict: string): VerdictMeta {
  return (
    VERDICTS[verdict] ?? {
      label: verdict.replace(/_/g, ' '),
      tone: 'muted',
    }
  )
}
