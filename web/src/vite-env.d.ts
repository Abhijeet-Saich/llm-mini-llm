/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Where the API lives. "" (default) = same origin as the page. */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
