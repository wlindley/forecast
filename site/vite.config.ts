import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Relative `base: "./"` ensures asset and `data/*` URLs work identically under
// `https://wlindley.github.io/forecast/` and any future custom root domain.
export default defineConfig({
  base: "./",
  plugins: [react()],
  test: {
    environment: "node",
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
  },
});
