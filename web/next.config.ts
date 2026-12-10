import type { NextConfig } from "next";

// Fully static: every fatwa is prerendered, then Pagefind indexes out/ and nginx serves it.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
};

export default nextConfig;
