import type { ReactNode } from 'react'
import { Moon, Sun } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Separator } from '@/components/ui/separator'
import { useTheme } from '@/components/theme-provider'

interface AppShellProps {
  title: string
  lede?: string
  actions?: ReactNode
  children: ReactNode
}

export function AppShell({ title, lede, actions, children }: AppShellProps) {
  const { theme, toggle } = useTheme()

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-background">
      <header className="flex h-14 shrink-0 items-center gap-3 border-b bg-card px-4 lg:px-6">
        <img
          src="/logo.png"
          alt="GreenThread"
          className="h-7 w-auto dark:invert dark:hue-rotate-180"
        />
        <Separator orientation="vertical" className="h-6" />
        <div className="flex min-w-0 flex-col">
          <span className="truncate text-sm font-semibold leading-tight">{title}</span>
          {lede && (
            <span className="truncate text-[11px] text-muted-foreground">{lede}</span>
          )}
        </div>
        <div className="ml-auto flex items-center gap-2">
          {actions}
          <Button
            variant="ghost"
            size="icon"
            onClick={toggle}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
        </div>
      </header>
      <div className="flex flex-1 overflow-hidden">{children}</div>
    </div>
  )
}
