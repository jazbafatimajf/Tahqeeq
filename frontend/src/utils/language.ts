/** Detect whether text contains Urdu/Arabic script characters for automatic RTL formatting. */
export function hasUrduScript(text: string): boolean {
  return /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/.test(text);
}

/** Format source name nicely for subtle editorial metadata. */
export function formatSourceLabel(source: "openalex" | "arxiv" | "europe_pmc"): string {
  switch (source) {
    case "openalex":
      return "OpenAlex";
    case "arxiv":
      return "arXiv";
    case "europe_pmc":
      return "Europe PMC";
  }
}
