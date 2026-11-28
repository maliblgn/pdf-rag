import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App.tsx";
import "./index.css";

// On the public site the first visit has no session cookie yet. Requests sent in parallel would
// each get a session of their own, and whichever reply came last would decide the cookie, so a
// quick first upload could end up in a session the page no longer uses. One request goes first.
function start() {
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

fetch("/api/oturum").catch(() => undefined).finally(start);
