import type { MetadataRoute } from "next";
import { availableVolumes, entryHref, getEntries, volumeHref } from "@/lib/content";
import { abs } from "@/lib/site";

// Prerendered to out/sitemap.xml at build: every volume and every fatwa.
export const dynamic = "force-static";

export default function sitemap(): MetadataRoute.Sitemap {
  const built = new Date();
  const out: MetadataRoute.Sitemap = [{ url: abs("/"), lastModified: built, changeFrequency: "weekly", priority: 1 }];
  for (const v of availableVolumes()) {
    out.push({ url: abs(volumeHref(v) + "/"), lastModified: built, changeFrequency: "weekly", priority: 0.8 });
    for (const e of getEntries(v)) {
      out.push({ url: abs(entryHref(e) + "/"), lastModified: built, changeFrequency: "monthly", priority: e.hasChildren ? 0.5 : 0.7 });
    }
  }
  return out;
}
