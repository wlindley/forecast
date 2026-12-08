/**
 * Thin browser mount entrypoint for the static GitHub Pages status SPA.
 */
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { createBrowserPorts } from "./boundaries/browser";
import { DataClient } from "./data/client";
import { createDefaultPageRegistry } from "./pages/registry";
import { RefreshController } from "./state/refreshController";
import { HashRouter } from "./state/router";
import "./styles.css";

const ports = createBrowserPorts();
const router = new HashRouter(ports.locationHash);
const controller = new RefreshController(new DataClient(ports.fetch), ports);
const registry = createDefaultPageRegistry();

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <App router={router} controller={controller} registry={registry} ports={ports} />
    </StrictMode>,
  );
}
