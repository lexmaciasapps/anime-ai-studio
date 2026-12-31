/** One shared capabilities fetch per session (module-level promise cache). */

import { useEffect, useState } from "react";

import { getCapabilities } from "../api/client";
import type { Capabilities } from "../types/studio";

let cache: Promise<Capabilities> | null = null;

export function useCapabilities(): Capabilities | null {
  const [caps, setCaps] = useState<Capabilities | null>(null);
  useEffect(() => {
    if (!cache) cache = getCapabilities(false);
    cache.then(setCaps).catch(() => undefined);
  }, []);
  return caps;
}
