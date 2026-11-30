import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

const root = document.getElementById("root");
if (!root) throw new Error("missing #root element");

// #/design shows the design preview, in development only: in a production build
// import.meta.env.DEV is false, so this branch and the preview code are dropped.
if (import.meta.env.DEV && window.location.hash.startsWith("#/design")) {
  void import("./design/Preview").then(({ Preview }) => {
    createRoot(root).render(<StrictMode><Preview /></StrictMode>);
  });
} else {
  void Promise.all([import("./App"), import("./styles.css")]).then(([{ App }]) => {
    createRoot(root).render(<StrictMode><App /></StrictMode>);
  });
}
