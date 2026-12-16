// Versioned documentation. The published site holds several builds side by side:
//
//   /obssplat/          latest release
//   /obssplat/v0.1/     one pinned copy per release line (patch releases overwrite it)
//   /obssplat/dev/      main branch
//   /obssplat/versions.json
//
// scripts/publish.mjs assembles that tree; the theme reads versions.json at run time, so
// copies built long ago still list the releases that came after them.

export const siteOrigin = 'https://docs.latrixlabs.com'
export const siteRoot = '/obssplat/'

/** Which copy a build is: 'latest', a release line such as '0.1', or 'dev'. */
export type BuildId = string

export interface DocsBuild {
  id: BuildId
  /** Package version the pages were built from, e.g. '0.1.0'. */
  release: string
}

export interface VersionManifest {
  /** Release line served at the site root. */
  latest: string
  /** Release lines, newest first. */
  versions: { id: string; release: string }[]
  /** Whether a main-branch build is published. */
  dev: boolean
}

export function buildPath(id: BuildId): string {
  if (id === 'latest') return siteRoot
  return id === 'dev' ? `${siteRoot}dev/` : `${siteRoot}v${id}/`
}
