# VIctory xmem

[VIctory](https://github.com/Marvisak/VIctory) on Linux with an AMD card.
A patched RADV maps the title's memory straight into the GPU, the way the
console shares it, so nothing is copied back and forth every frame.

No game files in here. Bring your own dump.

## Status (2026-11-27)

About 44 fps at 1080p (Series X profile, ray tracing off) on the one machine
tested: Ryzen 9 5950X, 32 GB, RX 9070 XT, Arch, Wine 11.22.

## Run

```sh
./setup.sh
echo 'GAME=/path/to/your/dump' > run.conf
./run.sh shaders
./run.sh play
```

`setup.sh` fetches and builds Mesa, vkd3d-proton, a wineserver for your Wine,
the Windows SDK and VIctory itself. It names any tool it misses.
Saves, caches and logs stay in `local/`.

The first `play` prepares every pipeline from your dump before the game opens:
several minutes and about 6 GiB of cache. If you interrupt it, run `play` again
and it resumes.

Settings go after the mode, or in `run.conf`:

| Setting | Effect |
|---------|--------|
| `CONSOLE=series-s` | Series S profile |
| `VICTORY_OUTPUT=2560x1440` | Render size |
| `VICTORY_FULLSCREEN=1` | Borderless full screen |
| `VICTORY_FULLSCREEN_RES=2560x1440` | Its size, if not the screen's |
| `VICTORY_BVH_BUILDER=0` | No ray tracing |
| `VICTORY_BVH_HARDWARE=0` | Ray tracing without the card's own node test |
| `VICTORY_PAGES=0` | Title memory stays where it starts, RAM or card |
| `VICTORY_FSR_4K=performance` | FSR 4 to 4K, after `./setup.sh fsr4` |
| `VICTORY_UPSCALER=7 VICTORY_FFX_SCALE=0.75 VICTORY_FFX_HOST=1` | The title upscales with FidelityFX, served by the PC's FSR 4.1.2 (3.1 on cards without it), from 0.75 of the output, after `./setup.sh fsr4` |
| `VICTORY_FRAMEGEN=1 VICTORY_FRAMEGEN_DIRECT=1` | AMD frame generation, one made frame between two real ones, shown by a thread of ours. With the `VICTORY_UPSCALER=7` line above (made from its depth and motion vectors), after `./setup.sh fsr4`. Adds about half a frame of delay; after a frame over 2 s it pauses until frames come steadily again. Off by default |
| `VICTORY_SKIP_BINK=1` | Skip the title's movies that play once (logos, intro); `all` skips the looping menu backgrounds too (they stay dark). Off by default |
| `MUTE=1` | No sound |
| `CPUS=0-15` | Only these processors (a `taskset` list): the fast cores of a processor with two kinds |
| `VICTORY_TITLE_AFFINITY=keep` | The title's threads on the processors it asks for by number (`fast`: mapped onto the fastest first). Default: left to the scheduler |
| `VICTORY_DSTORAGE_CACHE_MB=2048` | Up to this many MiB of decoded asset reads kept and copied again when asked again (about 6,700 a second while the camera turns). Off by default (`0`) |
| `VICTORY_SWEEP_SETTLE=1` | The sweep of idle host objects first waits until the card has run everything sent, as before (the card runs empty every 1.5 s, a long frame each time). Off by default |
| `VICTORY_TEXTURE_KEEP_MS=15000` | A texture's card copy is let go for room only after this many ms unused, from 84 % of the card's budget (half of it from 92 %, 1.2 s from 96 %), and only down to 2 % under that line. `VICTORY_TEXTURE_KEEP=old`: the tiers before (from 80 %, after 4, 2 and 1.2 s) |

`./run.sh warm-all` makes the pipelines of everything the title ever created, not only
those earlier runs drew with: half an hour once, and no pipeline compiled in play.

### SteamOS

Build and run in a distrobox container (the system partition is read-only): an Arch one
named `victory` with the tools `setup.sh` names, `wine`, and `sdl2-compat` for pads.
`tools/steamos/play.sh` is the target of a Steam shortcut ("Add a Non-Steam Game").

## Patches

`patches/` holds what changes in Mesa, vkd3d-proton and Wine
(`<name>.<submodule>.patch`: in a submodule of it). Edit under
`deps/<name>`, rebuild with `./setup.sh <name>`, save with
`tools/patch.sh <name>`.

## Credits

[VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors,
through [avatarmanz](https://github.com/avatarmanz/VIctory-7900XTX),
[fxceless](https://github.com/fxceless/victory-fork),
[DexNom](https://github.com/DexNom/VIctory),
[Belobug](https://github.com/Belobug/VIctory-Belobug-AMD),
[FQY55kai](https://github.com/FQY55kai/ZJOU-VICTORY),
[myokex](https://github.com/myokex/victory-amd),
[triippywhale](https://github.com/triippywhale/VIctory-7900XTX),
[trustno1-coder](https://github.com/trustno1-coder/VIctory-NVIDIA),
[PastiiJay](https://github.com/PastiiJay/klbf-lab), Geckomacabre,
cxy0072019-sketch and [gassy](https://codeberg.org/erry/coasting/src/branch/sex) for being a larper

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
