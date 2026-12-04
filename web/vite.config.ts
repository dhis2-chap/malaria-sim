import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API runs separately: uv run --group web uvicorn malaria_sim.server:app --port 8000
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": process.env.MALARIA_SIM_API ?? "http://127.0.0.1:8000" } },
});
