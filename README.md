# Oh My Blender · Brand Visual Kit (`assets/brand-kit`)

![Oh My Blender Brand Visual Kit Overview](omb_brand_kit_overview.jpg)

Official brand visual assets for **[Pandluto/oh-my-blender](https://github.com/Pandluto/oh-my-blender)**, stored on a dedicated orphan branch so `main` stays lightweight.

## Contents

| Folder | Assets | Resolution / Format |
|---|---|---|
| `backgrounds/` | Hero backgrounds (`16:9` & right-aligned `4:3` crop) | `3840×2160`, `2880×2160`, `1920×1080`, `1440×1080` PNG |
| `covers/` | Dual-ratio C2 transparent cover templates (blank & titled, right showcase window `Alpha = 0`, exact left-aligned `16:9 → 4:3` crop) | `3840×2160`, `2880×2160`, `1920×1080`, `1440×1080` RGBA PNG |
| `compare/` | Dual-window comparison wall background & letterbox labels (`01 // ORIGINAL PV`, `02 // OH MY BLENDER`) | `3840×2160` & `1920×1080` PNG / RGBA PNG |
| `vectors/` | Curved-glyph transparent corner badges (`Oh_My_Blender_White`, `Oh_My_Blender_Dark`), square icons (`logo-light/dark`, `logo-1024-*`), GitHub README banners (`banner-light/dark`), and GitHub Social Preview (`1280×640`) | SVG + PNG |
| `scripts/` | Reusable Blender 5.3 + vector SVG generator scripts | Python / Node.js |

## Fetch Only This Branch

```sh
git clone --depth 1 --single-branch --no-tags -b assets/brand-kit https://github.com/Pandluto/oh-my-blender.git omb-brand-kit
```
