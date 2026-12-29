#!/bin/bash

# Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
# at the Lawrence Livermore National Laboratory. All Rights reserved. See files
# LICENSE and NOTICE for details. LLNL-CODE-806117.
#
# This file is part of the MFEM library. For more information and source code
# availability visit https://mfem.org.
#
# MFEM is free software; you can redistribute it and/or modify it under the
# terms of the BSD-3 license. We welcome feedback and contributions, see file
# CONTRIBUTING.md for details.

# Play the sound of the Chladni miniapp in real time, record a video with
# sound, or both at once, see README.md. It runs ./chladni in its own
# directory, so build it there first with "make chladni". The environment
# variable CHLADNI_PLAYER replaces the platform's player command.

usage()
{
   cat << 'EOF'
Usage: ./chladni.sh play  [chladni options]   play the sound in real time
       ./chladni.sh video [chladni options]   write chladni.mp4 with sound
       ./chladni.sh play video [options]      both: play while recording
       ./chladni.sh help                      print this message

play:  pipes the sound into ffmpeg (macOS) or aplay (Linux). It loops until
       Ctrl-C or until the GLVis window is closed; add -no-loop for one pass.
video: creates the directory output/ and needs a GLVis server on this
       machine, which saves the images output/chladni-0001.png, ...; they
       are joined with the sound (output/chladni.raw) into
       output/chladni.mp4.
play video: plays the sound in real time while recording the same video.
The script runs ./chladni in its own directory, so relative -m mesh paths are
relative to that directory.

Sample runs (more in README.md):
   ./chladni.sh play -freq 150 -sweep 300 -t 10
   ./chladni.sh play -m ../../../data/disc-nurbs.mesh -r 4 -freq 379.8
   ./chladni.sh play -x '0 0' -grains 10000
   ./chladni.sh video -freq 400
   ./chladni.sh video -m ../../../data/disc-nurbs.mesh -r 4
   ./chladni.sh play video -freq 150 -sweep 300 -t 10
EOF
}

need() { command -v "$1" > /dev/null || { echo "Needs $1: $2" >&2; exit 1; }; }

cd "$(dirname "$0")" || exit 1
mode=$1
case "$1 $2" in "play video"|"video play") mode="play video"; shift ;; esac
case "$mode" in
   play|video|"play video") [ -x ./chladni ] ||
      { echo "No ./chladni in $PWD: run 'make chladni' first." >&2; exit 1; } ;;
   help) usage; exit 0 ;;
   *) usage >&2; exit 1 ;;
esac
shift
shopt -s nullglob
if [ "$mode" != video ]; then
   player=$CHLADNI_PLAYER
   if [ -z "$player" ]; then
      case "$(uname)" in
         Darwin) need ffmpeg "install it, e.g. with 'brew install ffmpeg'"
                 player="ffmpeg -loglevel error -f s16le -ar 44100 -ac 1"
                 player="$player -i - -f audiotoolbox -" ;;
         Linux)  need aplay "install the alsa-utils package"
                 player="aplay -q -t raw -f S16_LE -r 44100 -c 1" ;;
         *)      echo "No player known for $(uname)." >&2; exit 1 ;;
      esac
   fi
fi
# shellcheck disable=SC2086 # player is a command with arguments
if [ "$mode" = play ]; then
   ./chladni "$@" -play-sound | $player
   [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1 # the toy's exit status
else
   need ffmpeg "it joins the images and the sound"
   mkdir -p output || exit 1
   rm -f output/chladni-[0-9]*.png
   if [ "$mode" = video ]; then
      ./chladni "$@" -video > output/chladni.raw || exit 1
   else # the toy's exit status, not the player's
      ./chladni "$@" -play-sound -video | tee output/chladni.raw | $player
      [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
   fi
   # One image for every 1764 samples (2 bytes each), 25 per second.
   n=$(($(wc -c < output/chladni.raw) / 3528))
   if [ "$n" -eq 0 ]; then
      echo "No images: the run is shorter than one frame (0.04 s)." >&2
      exit 1
   fi
   # Wait until GLVis has saved all n images, or saved none for 10 seconds
   # (e.g. when its window was closed during the run).
   echo "Waiting for GLVis to save $n images ..."
   images() { local f=(output/chladni-[0-9]*.png); echo ${#f[@]}; }
   last=0; idle=0
   while [ "$(images)" -lt "$n" ] && [ $idle -lt 10 ]; do
      sleep 1
      if [ "$(images)" -eq $last ]; then
         idle=$((idle + 1))
      else
         idle=0; last=$(images)
      fi
   done
   if [ "$(images)" -eq 0 ]; then
      echo "No images: is a GLVis server with image support running on" \
           "this machine, with its window open?" >&2
      exit 1
   fi
   sleep 1 # let GLVis finish writing the last image
   [ "$(images)" -lt "$n" ] && echo "Only $(images) of $n images were saved," \
      "so the video is shorter than the sound." >&2
   ffmpeg -loglevel error -y -framerate 25 -i output/chladni-%04d.png \
          -f s16le -ar 44100 -ac 1 -i output/chladni.raw \
          -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -pix_fmt yuv420p \
          output/chladni.mp4 && echo "Wrote $PWD/output/chladni.mp4"
fi
