import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'

interface MemorySegment {
  key: string
  label: string
  gb: number
  className: string
}

interface MemoryBarProps {
  capacity: number
  segments: MemorySegment[]
  className?: string
}

export function MemoryBar({ capacity, segments, className }: MemoryBarProps) {
  const cap = capacity || 1
  const used = segments.filter((s) => s.key !== 'headroom').reduce((a, s) => a + Math.max(0, s.gb), 0)

  return (
    <div className={cn('space-y-2', className)}>
      <div
        className="flex h-2.5 w-full overflow-hidden rounded-full bg-muted"
        role="img"
        aria-label={`Memory: ${used.toFixed(1)} of ${capacity.toFixed(0)} GB used`}
      >
        {segments.map((s) => {
          const pct = (Math.max(0, s.gb) / cap) * 100
          if (pct <= 0) return null
          return (
            <Tooltip key={s.key}>
              <TooltipTrigger asChild>
                <div
                  style={{ width: `${pct}%` }}
                  className={cn('h-full transition-all', s.className)}
                />
              </TooltipTrigger>
              <TooltipContent>
                {s.label}: {s.gb.toFixed(1)} GB ({pct.toFixed(1)}%)
              </TooltipContent>
            </Tooltip>
          )
        })}
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
        {segments.map((s) => (
          <span key={s.key} className="inline-flex items-center gap-1.5">
            <span className={cn('h-2 w-2 rounded-sm', s.className)} aria-hidden />
            {s.label} {s.gb.toFixed(1)} GB
          </span>
        ))}
      </div>
    </div>
  )
}
