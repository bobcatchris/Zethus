import { Moon, Sun, Monitor } from "lucide-react";
import { useThemeStore, type ThemePreference } from "@/store/useThemeStore";
import { cn } from "@/lib/utils";

/**
 * Three-way theme switcher: Editorial Studio (light) · System ·
 * Cinema Obsidian (dark). Switching is instant — the store toggles the
 * `dark` class on <html> directly with no reload.
 */

const OPTIONS: Array<{
  value: ThemePreference;
  label: string;
  icon: typeof Sun;
}> = [
  { value: "light", label: "Editorial Studio (Light)", icon: Sun },
  { value: "system", label: "Follow System", icon: Monitor },
  { value: "dark", label: "Cinema Obsidian (Dark)", icon: Moon },
];

export function ThemeToggle({ className }: { className?: string }) {
  const theme = useThemeStore((s) => s.theme);
  const setTheme = useThemeStore((s) => s.setTheme);

  return (
    <div
      role="radiogroup"
      aria-label="Color theme"
      className={cn(
        "flex items-center gap-0.5 rounded-md border border-border bg-secondary/60 p-0.5",
        className
      )}
    >
      {OPTIONS.map(({ value, label, icon: Icon }) => {
        const active = theme === value;
        return (
          <button
            key={value}
            type="button"
            role="radio"
            aria-checked={active}
            title={label}
            onClick={() => setTheme(value)}
            className={cn(
              "rounded-[5px] p-1.5 transition-colors",
              active
                ? "bg-card text-foreground shadow-sm border border-border"
                : "text-muted-foreground hover:text-foreground border border-transparent"
            )}
          >
            <Icon className="h-3.5 w-3.5" />
          </button>
        );
      })}
    </div>
  );
}
