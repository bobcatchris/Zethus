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
      colors: {
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        card: {
          DEFAULT: "hsl(var(--card))",
          foreground: "hsl(var(--card-foreground))",
        },
        studio: {
          950: "var(--studio-950)",
          900: "var(--studio-900)",
          850: "var(--studio-850)",
          800: "var(--studio-800)",
          700: "var(--studio-700)",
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
        sans: ["Geist Sans", "Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Fira Code", "monospace"],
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
