import type { Config } from "tailwindcss";
import tailwindcssAnimate from "tailwindcss-animate";

const config: Config = {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx,js,jsx}"],
  theme: {
    container: {
      center: true,
      padding: "1.5rem",
      screens: { "2xl": "1680px" },
    },
    extend: {
      // The HSL tokens carry `<alpha-value>` so an opacity step (`bg-secondary/40`, `border-primary/60`) has
      // something to fill in; without it Tailwind drops the rule and the element renders unstyled. Every token
      // the components name is declared here, light and dark values both live in index.css.
      colors: {
        border: "hsl(var(--border-hsl) / <alpha-value>)",
        input: "hsl(var(--input) / <alpha-value>)",
        ring: "hsl(var(--ring) / <alpha-value>)",
        background: "hsl(var(--background) / <alpha-value>)",
        foreground: "hsl(var(--foreground) / <alpha-value>)",
        card: {
          DEFAULT: "hsl(var(--card) / <alpha-value>)",
          foreground: "hsl(var(--card-foreground) / <alpha-value>)",
        },
        popover: {
          DEFAULT: "hsl(var(--popover) / <alpha-value>)",
          foreground: "hsl(var(--popover-foreground) / <alpha-value>)",
        },
        primary: {
          DEFAULT: "hsl(var(--primary) / <alpha-value>)",
          foreground: "hsl(var(--primary-foreground) / <alpha-value>)",
        },
        secondary: {
          DEFAULT: "hsl(var(--secondary) / <alpha-value>)",
          foreground: "hsl(var(--secondary-foreground) / <alpha-value>)",
        },
        muted: {
          DEFAULT: "hsl(var(--muted) / <alpha-value>)",
          foreground: "hsl(var(--muted-foreground) / <alpha-value>)",
        },
        accent: {
          DEFAULT: "hsl(var(--accent) / <alpha-value>)",
          foreground: "hsl(var(--accent-foreground) / <alpha-value>)",
        },
        destructive: {
          DEFAULT: "hsl(var(--destructive) / <alpha-value>)",
          foreground: "hsl(var(--destructive-foreground) / <alpha-value>)",
        },
        studio: {
          950: "var(--ground)",
          900: "var(--bg)",
          850: "var(--surface)",
          800: "var(--surface-2)",
          700: "var(--surface-3)",
        },
        canvas: {
          matte: "var(--canvas-matte)",
          border: "var(--canvas-border)",
        },
        telemetry: {
          emerald: "#10b981",
          cyan: "#06b6d4",
          amber: "#f59e0b",
          crimson: "#ef4444",
          violet: "#8b5cf6",
        },
      },
      fontFamily: {
        sans: ["Inter Variable", "Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono Variable", "JetBrains Mono", "Fira Code", "monospace"],
      },
      boxShadow: {
        "neon-emerald": "0 0 20px -5px rgba(16, 185, 129, 0.35)",
        "neon-cyan": "0 0 20px -5px rgba(6, 182, 212, 0.35)",
        "neon-crimson": "0 0 25px -5px rgba(239, 68, 68, 0.45)",
      },
      animation: {
        "pulse-subtle": "pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite",
        "glow-stream": "glowStream 2s ease-in-out infinite alternate",
      },
      keyframes: {
        glowStream: {
          "0%": { opacity: "0.6", transform: "scale(0.99)" },
          "100%": { opacity: "1.0", transform: "scale(1.01)" },
        },
      },
      // The CollapsibleSection contract (Design System Part II) uses
      // `duration-250` for its CSS-grid spring animation.
      transitionDuration: {
        "250": "250ms",
      },
    },
  },
  plugins: [tailwindcssAnimate],
};

export default config;
