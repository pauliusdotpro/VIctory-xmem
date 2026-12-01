#!/bin/bash
# SteamOS: starts the game from a Steam shortcut (a "non-Steam game" whose target is this
# file), with the build in a distrobox container (CONTAINER, default "victory").
# Arguments are run.sh's settings: play.sh CONSOLE=series-s
root=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)

# Steam's overlay is not loaded into the container's processes.
unset LD_PRELOAD
# Steam hides the controller from SDL and offers its own pad in its place, but what it sends
# that pad does not reach a process started inside the container: Wine saw a pad that never
# moved (XInput slot 0 connected, every axis 0). Without these Wine reads the controller itself.
unset SDL_GAMECONTROLLER_IGNORE_DEVICES SDL_GAMECONTROLLER_ALLOW_STEAM_VIRTUAL_GAMEPAD \
  SDL_JOYSTICK_HIDAPI_STEAMXBOX SteamVirtualGamepadInfo

# The processor at its fastest while the game runs (steamos-manager; SteamOS starts with
# "powersave"), and as it was afterwards.
manager=(busctl --user --timeout=2)
service=(com.steampowered.SteamOSManager1 /com/steampowered/SteamOSManager1 com.steampowered.SteamOSManager1.CpuScaling1 CpuScalingGovernor)
was=$("${manager[@]}" get-property "${service[@]}" 2>/dev/null | cut -d'"' -f2)
if [ -n "$was" ] && [ "$was" != performance ]; then
  "${manager[@]}" set-property "${service[@]}" s performance 2>/dev/null || was=
else
  was=
fi

# The card at its highest clocks while the game runs. Left to itself ("auto") the clock of an
# RX 9070 XT swung between 1,400 and 3,000 MHz at 100% load. Setting it needs root: an
# optional helper that sudo runs without a password (tools/steamos/gpu-level, installed as
# /etc/victory/gpu-level with a sudoers rule for it alone).
level=/etc/victory/gpu-level
if [ -x "$level" ] && sudo -n "$level" high 2>/dev/null; then :; else level=; fi

distrobox enter "${CONTAINER:-victory}" -- bash -lc 'cd "$1" && shift && exec ./run.sh play "$@"' _ "$root" "$@"
status=$?

if [ -n "$was" ]; then "${manager[@]}" set-property "${service[@]}" s "$was" 2>/dev/null; fi
if [ -n "$level" ]; then sudo -n "$level" auto 2>/dev/null; fi
exit $status
