import { defineConfig } from "cf/config";

export default defineConfig({
  accountId: "ea576094dbf246b875ca8bf65e439b2e",
  worker: {
    name: "lishui-3d-atlas",
    compatibilityDate: "2026-12-15",
    assets: {
      htmlHandling: "auto-trailing-slash",
      notFoundHandling: "single-page-application",
    },
    domains: ["3d.mingqiguo.com"],
  },
});
